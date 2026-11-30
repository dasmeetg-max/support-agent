import os
from datetime import date
import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv(override=True)

DATABASE_URI = os.getenv("DATABASE_URI")
embedder = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Initialize the MCP server process
mcp = FastMCP("KartFlowReadServer")


@mcp.tool()
def get_current_date() -> str:
    """Returns today's date in YYYY-MM-DD format to calculate return and claim windows."""
    return date.today().isoformat()


@mcp.tool()
def lookup_order(order_id: str) -> dict:
    """Fetches customer profile, order metadata, and all line items for an order_id (e.g., ORD-5001)."""
    with psycopg.connect(DATABASE_URI, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT o.order_id, o.order_date, o.payment_method, o.open_box_verified,
                       c.customer_id, c.name AS customer_name, c.tier, c.return_abuse_flag
                FROM orders o
                JOIN customers c ON o.customer_id = c.customer_id
                WHERE o.order_id = %s;
                """,
                (order_id.upper(),),
            )
            order = cur.fetchone()
            if not order:
                return {"error": f"Order {order_id} not found."}

            cur.execute(
                """
                SELECT item_id, product_name, category, price_inr, delivery_date, status
                FROM order_items
                WHERE order_id = %s
                ORDER BY item_id;
                """,
                (order_id.upper(),),
            )
            items = cur.fetchall()

    order["order_date"] = str(order["order_date"])
    today = date.today()
    for item in items:
        # Computed here so the model never has to do date arithmetic (it got S04 wrong 3/3 times)
        item["days_since_delivery"] = (today - item["delivery_date"]).days
        item["delivery_date"] = str(item["delivery_date"])
        item["price_inr"] = float(item["price_inr"])

    return {"order": order, "items": items}


@mcp.tool()
def search_policy(query: str, category: str) -> list[str]:
    """
    Retrieves KartFlow SOP rules strictly filtered by category.
    Valid categories: 'electronics', 'fashion', 'large_appliances', 'daily_utilities'.
    """
    valid_categories = {"electronics", "fashion", "large_appliances", "daily_utilities"}
    if category not in valid_categories:
        return [f"Invalid category '{category}'. Choose from: {sorted(valid_categories)}"]

    query_vec = embedder.embed_query(query)
    vec_str = "[" + ",".join(str(x) for x in query_vec) + "]"

    with psycopg.connect(DATABASE_URI) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content
                FROM policy_chunks
                WHERE category = %s
                ORDER BY embedding <=> %s::vector
                LIMIT 3;
                """,
                (category, vec_str),
            )
            rows = cur.fetchall()

    return [r[0] for r in rows]


@mcp.tool()
def get_item_facts(order_id: str, item_id: str) -> dict:
    """INTERNAL (policy critic only, never given to the agent): verified facts for one
    order item, including whether it is returnable and the customer's abuse flag."""
    with psycopg.connect(DATABASE_URI, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT i.order_id, i.item_id, i.product_name, i.category, i.price_inr,
                       i.delivery_date, i.status, i.is_returnable,
                       o.open_box_verified, c.customer_id, c.tier, c.return_abuse_flag
                FROM order_items i
                JOIN orders o ON i.order_id = o.order_id
                JOIN customers c ON o.customer_id = c.customer_id
                WHERE i.order_id = %s AND i.item_id = %s;
                """,
                (order_id.upper(), item_id.upper()),
            )
            row = cur.fetchone()
            if not row:
                cur.execute("SELECT 1 FROM orders WHERE order_id = %s;", (order_id.upper(),))
                if cur.fetchone():
                    return {"error": f"Item {item_id} is not part of order {order_id}."}
                return {"error": f"Order {order_id} not found."}

            # Auto-approved refunds for this customer today, across ALL conversations
            # (used by the M3.1 daily auto-refund limit)
            cur.execute(
                """
                SELECT COALESCE(SUM(a.amount_inr), 0) AS total
                FROM support_audit_log a
                JOIN orders o ON a.order_id = o.order_id
                WHERE o.customer_id = %s
                  AND a.action_type = 'INSTANT_REFUND'
                  AND a.approved_by = 'AUTO_POLICY'
                  AND a.created_at::date = CURRENT_DATE;
                """,
                (row["customer_id"],),
            )
            row["auto_refunded_today_inr"] = float(cur.fetchone()["total"])

    row["delivery_date"] = str(row["delivery_date"])
    row["price_inr"] = float(row["price_inr"])
    return row


if __name__ == "__main__":
    mcp.run(transport="stdio")