import os
from datetime import date
import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

# Force .env to override any stale shell environment variables
load_dotenv(override=True)

from phoenix.otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor

tracer_provider = register(
    project_name="kartflow-agent",
    endpoint="http://localhost:6006/v1/traces",
)
LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

DATABASE_URI = os.getenv("DATABASE_URI")
embedder = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


# ---------------------------------------------------------
# 1. Define Tools (Postgres Order Lookup + Metadata RAG)
# ---------------------------------------------------------

@tool
def get_current_date() -> str:
    """Returns today's date in YYYY-MM-DD format to calculate return window eligibility."""
    return date.today().isoformat()


@tool
def lookup_order(order_id: str) -> dict:
    """
    Fetches customer profile, order details, and all line items for a given order_id (e.g., ORD-5001).
    """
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
    for item in items:
        item["delivery_date"] = str(item["delivery_date"])
        item["price_inr"] = float(item["price_inr"])

    return {"order": order, "items": items}


@tool
def search_policy(query: str, category: str) -> list[str]:
    """
    Searches KartFlow SOP policy chunks filtered strictly by product category.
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
                LIMIT 2;
                """,
                (category, vec_str),
            )
            rows = cur.fetchall()

    return [r[0] for r in rows]


tools = [get_current_date, lookup_order, search_policy]


# ---------------------------------------------------------
# 2. Build the LangGraph ReAct Loop
# ---------------------------------------------------------

SYSTEM_PROMPT = """You are a senior customer support specialist at KartFlow.
Follow this strict investigation workflow before answering any customer:
1. If the customer hasn't provided an Order ID yet, politely ask for their Order ID (e.g., ORD-5001).
2. Always call `get_current_date` and `lookup_order` first when an order ID is provided.
3. For EVERY distinct product category in the order, call `search_policy` with that exact category to verify return windows, tier rules (Standard vs Plus), abuse flags, and resolution steps.
4. For mixed-category carts, evaluate and explain each item separately—never apply one category's policy to another item.
5. Be polite, concise, and cite exact policy rules (days since delivery, Plus membership perks, DOA/technician requirements).
"""

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=3,
    timeout=30,
)
llm_with_tools = llm.bind_tools(tools)


def agent_node(state: MessagesState):
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


workflow = StateGraph(MessagesState)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(tools))

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")

app = workflow.compile()


# ---------------------------------------------------------
# 3. Interactive Multi-Turn CLI Loop
# ---------------------------------------------------------

if __name__ == "__main__":
    print("KartFlow Support Agent (Milestone 1) Ready! Type 'exit' to quit.\n")
    print("Try testing: 'Hi, I want to return all items in order ORD-5001 because I changed my mind.'\n")
    chat_history = []

    while True:
        user_input = input("Customer: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        start_idx = len(chat_history)
        chat_history.append(HumanMessage(content=user_input))
        print("\n--- Agent Thinking & Calling Tools ---")

        result = app.invoke({"messages": chat_history})
        chat_history = result["messages"]

        # Print only the tool calls triggered during this turn
        for msg in chat_history[start_idx:]:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    print(f"  [Tool Call] {tc['name']}({tc['args']})")

        final_msg = chat_history[-1]
        text = (
            "".join(b.get("text", "") for b in final_msg.content if isinstance(b, dict))
            if isinstance(final_msg.content, list)
            else final_msg.content
        )
        print(f"\nAgent: {text}\n")