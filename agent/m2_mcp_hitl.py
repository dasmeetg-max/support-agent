import asyncio
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt, Command

load_dotenv(override=True)

DATABASE_URI = os.getenv("DATABASE_URI")
ROOT_DIR = Path(__file__).resolve().parent.parent

READ_TOOL_NAMES = {"get_current_date", "lookup_order", "search_policy"}
WRITE_TOOL_NAMES = {
    "issue_instant_refund",
    "schedule_technician_visit",
    "create_escalation_ticket",
}

SYSTEM_PROMPT = """You are a senior customer support specialist at KartFlow.
Follow this strict investigation workflow:
1. Ask for the Order ID if not provided.
2. Always call `get_current_date` and `lookup_order` first when an Order ID is provided.
3. Call `search_policy` once per relevant product category using the EXACT category from `lookup_order` ('electronics', 'fashion', 'large_appliances', 'daily_utilities').
4. NEVER claim you have initiated a refund, pickup, technician visit, or escalation unless you actually invoke the corresponding tool (`issue_instant_refund`, `schedule_technician_visit`, or `create_escalation_ticket`) and receive a SUCCESS result.
5. Strictly enforce return/claim windows (e.g., 48 hours for damaged/expired daily utilities, 7/10 days for electronics, 10 days for fashion). If a claim violates policy rules or windows, politely decline—do not trigger a refund.
"""


def make_mcp_client() -> MultiServerMCPClient:
    """Connects to both isolated MCP servers over stdio."""
    return MultiServerMCPClient(
        {
            "kartflow_read": {
                "transport": "stdio",
                "command": str(ROOT_DIR / ".venv/bin/python"),
                "args": [str(ROOT_DIR / "mcp_servers/read_server.py")],
            },
            "kartflow_write": {
                "transport": "stdio",
                "command": str(ROOT_DIR / ".venv/bin/python"),
                "args": [str(ROOT_DIR / "mcp_servers/write_server.py")],
            },
        }
    )


def build_app(all_tools, checkpointer):
    """Builds and compiles the M2 graph.

    Pulled out of main() so the eval runner can build the exact same graph
    without the interactive chat loop. Behaviour is unchanged from before.
    """
    # Allowlist: M2 only gets the tools it was built with. Newer tools (the critic's
    # get_item_facts, M3.2's pickup/replacement) stay hidden. Reads are listed
    # explicitly: a tool that is not a KNOWN read must never auto-run.
    all_tools = [t for t in all_tools if t.name in READ_TOOL_NAMES | WRITE_TOOL_NAMES]
    read_tools = [t for t in all_tools if t.name in READ_TOOL_NAMES]
    all_tools_by_name = {t.name: t for t in all_tools}

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=3, timeout=30)
    llm_with_tools = llm.bind_tools(all_tools)

    async def agent_node(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = await llm_with_tools.ainvoke(messages)
        return {"messages": [response]}

    # Conditional Traffic Cop: Read tools auto-run; Write tools pause at hitl_gate
    def route_after_agent(state: MessagesState) -> Literal["read_tools", "hitl_gate", "__end__"]:
        last_msg = state["messages"][-1]
        if not getattr(last_msg, "tool_calls", None):
            return END
        if any(tc["name"] in WRITE_TOOL_NAMES for tc in last_msg.tool_calls):
            return "hitl_gate"
        return "read_tools"

    async def hitl_gate_node(state: MessagesState):
        last_msg = state["messages"][-1]
        pending_writes = [tc for tc in last_msg.tool_calls if tc["name"] in WRITE_TOOL_NAMES]

        # Freeze execution and surface proposed write action(s) to the human supervisor
        decision = interrupt(
            {
                "warning": "HIGH-RISK WRITE ACTION REQUIRES SUPERVISOR APPROVAL",
                "proposed_actions": pending_writes,
            }
        )

        tool_messages = []
        if decision.get("approved"):
            for tc in last_msg.tool_calls:
                tool = all_tools_by_name.get(tc["name"])
                if tool:
                    result = await tool.ainvoke(tc["args"])
                    tool_messages.append(ToolMessage(tool_call_id=tc["id"], content=str(result)))
        else:
            reason = decision.get("reason", "Rejected by human supervisor.")
            for tc in last_msg.tool_calls:
                tool_messages.append(
                    ToolMessage(
                        tool_call_id=tc["id"],
                        content=f"ACTION REJECTED BY SUPERVISOR: {reason}. Inform the customer politely.",
                    )
                )

        return {"messages": tool_messages}

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("read_tools", ToolNode(read_tools))
    workflow.add_node("hitl_gate", hitl_gate_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", route_after_agent)
    workflow.add_edge("read_tools", "agent")
    workflow.add_edge("hitl_gate", "agent")

    return workflow.compile(checkpointer=checkpointer)


def message_text(msg) -> str:
    """Gemini sometimes returns content as a list of blocks; flatten it to plain text."""
    if isinstance(msg.content, list):
        return "".join(b.get("text", "") for b in msg.content if isinstance(b, dict))
    return msg.content or ""


async def main():
    # Enable Arize Phoenix tracing so every node + HITL pause appears at localhost:6006
    from phoenix.otel import register
    from openinference.instrumentation.langchain import LangChainInstrumentor

    tracer_provider = register(
        project_name="kartflow-agent",
        endpoint="http://localhost:6006/v1/traces",
    )
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

    mcp_client = make_mcp_client()
    all_tools = await mcp_client.get_tools()
    print(f"Loaded Read MCP Tools:  {[t.name for t in all_tools if t.name not in WRITE_TOOL_NAMES]}")
    print(f"Loaded Write MCP Tools: {[t.name for t in all_tools if t.name in WRITE_TOOL_NAMES]}\n")

    # Compile Graph with Durable PostgreSQL Checkpointing
    async with AsyncPostgresSaver.from_conn_string(DATABASE_URI) as checkpointer:
        await checkpointer.setup()  # Creates LangGraph checkpoint tables in Postgres automatically
        app = build_app(all_tools, checkpointer)

        # Notice: No manual chat_history list! Postgres stores all messages under thread_id.
        thread_id = input("Enter Ticket Thread ID (default 'ticket-001'): ").strip() or "ticket-001"
        config = {"configurable": {"thread_id": thread_id}}

        print(f"\nKartFlow Support Agent (Milestone 2: MCP + HITL) Ready on thread '{thread_id}'!")
        print("Try testing: 'My LG washing machine in ORD-5004 is not draining water, please help.'\n")

        while True:
            user_input = input("Customer: ").strip()
            if user_input.lower() in {"exit", "quit"}:
                break
            if not user_input:
                continue

            current_input = {"messages": [HumanMessage(content=user_input)]}
            print("\n================ BACKGROUND TRACE ================")

            while True:
                async for step in app.astream(current_input, config=config, stream_mode="updates"):
                    for node_name, state_update in step.items():
                        # interrupt() emits an '__interrupt__' update rather than a normal node dict
                        if node_name == "__interrupt__":
                            continue
                        for msg in state_update.get("messages", []):
                            if node_name == "agent" and getattr(msg, "tool_calls", None):
                                print("\n[Node: agent] Decided to call tools:")
                                for tc in msg.tool_calls:
                                    print(f"   -> {tc['name']}({tc['args']})")
                            elif node_name in {"read_tools", "hitl_gate"}:
                                preview = str(msg.content)
                                if len(preview) > 250:
                                    preview = preview[:250] + "... [truncated]"
                                print(f"\n[Node: {node_name}] Output:")
                                print(f"   <- {preview}")

                # Check if the graph is paused waiting at hitl_gate
                snapshot = await app.aget_state(config)
                if snapshot.next and "hitl_gate" in snapshot.next:
                    interrupt_payload = snapshot.tasks[0].interrupts[0].value
                    print("\n" + "=" * 60)
                    print("🛑 HITL APPROVAL REQUIRED:")
                    for act in interrupt_payload["proposed_actions"]:
                        print(f"   Tool: {act['name']} | Args: {act['args']}")
                    print("=" * 60)

                    choice = input("Supervisor — Approve this action? (y/n): ").strip().lower()
                    if choice == "y":
                        current_input = Command(resume={"approved": True})
                    else:
                        note = input("Rejection reason for agent: ").strip() or "Policy violation"
                        current_input = Command(resume={"approved": False, "reason": note})
                else:
                    print("==================================================\n")
                    final_msg = snapshot.values["messages"][-1]
                    print(f"Agent: {message_text(final_msg)}\n")
                    break


if __name__ == "__main__":
    asyncio.run(main())
