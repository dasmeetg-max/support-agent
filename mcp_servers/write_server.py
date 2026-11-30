import os
import psycopg
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv(override=True)

DATABASE_URI = os.getenv("DATABASE_URI")

# Who approved actions run through this server process. The M3 graph launches a
# second copy with KARTFLOW_APPROVER=AUTO_POLICY for auto-approved actions.
# The agent can't set this: it isn't a tool argument.
APPROVER = os.getenv("KARTFLOW_APPROVER", "HUMAN_SUPERVISOR")

mcp = FastMCP("KartFlowWriteServer")


@mcp.tool()
def issue_instant_refund(order_id: str, item_id: str, amount_inr: float, reason: str) -> str:
    """Issues a monetary refund for a specific order item and logs it in the audit database."""
    with psycopg.connect(DATABASE_URI, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE order_items SET status = 'Refund Initiated' WHERE order_id = %s AND item_id = %s;",
                (order_id.upper(), item_id.upper()),
            )
            cur.execute(
                """
                INSERT INTO support_audit_log (order_id, item_id, action_type, amount_inr, notes, approved_by)
                VALUES (%s, %s, 'INSTANT_REFUND', %s, %s, %s);
                """,
                (order_id.upper(), item_id.upper(), amount_inr, reason, APPROVER),
            )
    return f"SUCCESS: Refund of ₹{amount_inr} initiated for {item_id} (Order {order_id}). Reason: {reason}"


@mcp.tool()
def schedule_technician_visit(order_id: str, item_id: str, issue_description: str) -> str:
    """Schedules an Authorized Brand Technician inspection within 48 hours for Large Appliances."""
    with psycopg.connect(DATABASE_URI, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE order_items SET status = 'Technician Inspection Scheduled' WHERE order_id = %s AND item_id = %s;",
                (order_id.upper(), item_id.upper()),
            )
            cur.execute(
                """
                INSERT INTO support_audit_log (order_id, item_id, action_type, amount_inr, notes, approved_by)
                VALUES (%s, %s, 'TECHNICIAN_VISIT', 0, %s, %s);
                """,
                (order_id.upper(), item_id.upper(), issue_description, APPROVER),
            )
    return f"SUCCESS: Brand Technician visit booked within 48 hours for {item_id} (Order {order_id})."


@mcp.tool()
def create_escalation_ticket(order_id: str, item_id: str, summary: str) -> str:
    """Escalates edge cases (e.g., claims above ₹1,000, expired windows, or flagged accounts) to Tier-2 Support."""
    with psycopg.connect(DATABASE_URI, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO support_audit_log (order_id, item_id, action_type, amount_inr, notes, approved_by)
                VALUES (%s, %s, 'TIER2_ESCALATION', 0, %s, %s);
                """,
                (order_id.upper(), item_id.upper(), summary, APPROVER),
            )
    return f"SUCCESS: Tier-2 escalation ticket logged for {item_id} (Order {order_id})."


@mcp.tool()
def initiate_return_pickup(order_id: str, item_id: str, reason: str) -> str:
    """Books a doorstep reverse pickup for a Fashion item. The courier checks the item at the
    doorstep (unused, tags on); the refund is issued only once it passes that check."""
    with psycopg.connect(DATABASE_URI, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE order_items SET status = 'Return Pickup Scheduled' WHERE order_id = %s AND item_id = %s;",
                (order_id.upper(), item_id.upper()),
            )
            cur.execute(
                """
                INSERT INTO support_audit_log (order_id, item_id, action_type, amount_inr, notes, approved_by)
                VALUES (%s, %s, 'RETURN_PICKUP', 0, %s, %s);
                """,
                (order_id.upper(), item_id.upper(), reason, APPROVER),
            )
    return (
        f"SUCCESS: Return pickup scheduled for {item_id} (Order {order_id}). The courier will check the item "
        "at the doorstep; the refund is issued once it passes the check."
    )


@mcp.tool()
def initiate_replacement(order_id: str, item_id: str, reason: str) -> str:
    """Starts a doorstep replacement for a defective audio accessory under ₹5,000. The courier
    checks the faulty unit at the doorstep and hands over the new one only if it passes."""
    with psycopg.connect(DATABASE_URI, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE order_items SET status = 'Replacement Initiated' WHERE order_id = %s AND item_id = %s;",
                (order_id.upper(), item_id.upper()),
            )
            cur.execute(
                """
                INSERT INTO support_audit_log (order_id, item_id, action_type, amount_inr, notes, approved_by)
                VALUES (%s, %s, 'REPLACEMENT', 0, %s, %s);
                """,
                (order_id.upper(), item_id.upper(), reason, APPROVER),
            )
    return (
        f"SUCCESS: Replacement initiated for {item_id} (Order {order_id}). The courier will check the faulty "
        "unit at the doorstep and hand over the replacement once it passes."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")