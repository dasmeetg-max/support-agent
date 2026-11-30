"""
Milestone 3.1: the M3 critic, plus "a no sticks" and limits that add up.

What changes from M3 (agent/m3_critic.py, kept as-is for comparison):
  - Rejections stick: once the critic OR a supervisor rejects an action on an
    item, every further write on that item goes to a human for the rest of the
    conversation. Fixes the agent routing around a "no" with an auto-approved
    escalation (seen in manual testing and in eval S04).
  - Limits add up: one write per item per batch; a ₹2,000 daily auto-refund
    limit per customer (counted across conversations from the audit log); at
    most 2 auto-approved escalations per conversation.
  - Fashion: never an instant refund (refund only after pickup + quality check).
  - Abuse-flagged customers: never auto-approved; a human decides.
  - Clearer rejection messages: follow the instruction, no substitute actions.
  - The supervisor sees WHY an action came to them.

Graph shape is unchanged from M3:
  START -> agent -> route_after_agent
                     |- no tool calls -> END
                     |- reads only    -> read_tools -> agent
                     '- any write     -> policy_critic -> route_after_critic
                                           |- rule broken (1st time)        -> agent
                                           |- all autonomy checks pass      -> auto_execute -> agent
                                           '- otherwise / rule broken twice -> hitl_gate    -> agent
"""

import asyncio
import json
import operator
import os
import sys
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv

from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt, Command

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))  # lets `agent.policy_rules` import when this file is run directly

from agent.policy_rules import (  # noqa: E402
    WRITE_TOOL_NAMES,
    autonomy_reasons,
    check_action,
    duplicate_item_violations,
)

load_dotenv(override=True)

DATABASE_URI = os.getenv("DATABASE_URI")
PYTHON = str(ROOT_DIR / ".venv/bin/python")

# Tools the agent must never see. get_item_facts exists only for the critic.
CRITIC_ONLY_TOOLS = {"get_item_facts"}
AGENT_READ_TOOLS = {"get_current_date", "lookup_order", "search_policy"}
AGENT_WRITE_TOOLS = {"issue_instant_refund", "schedule_technician_visit", "create_escalation_ticket"}
MAX_CRITIC_REJECTIONS = 1  # after this many rejections, the next failure goes to a human

SYSTEM_PROMPT = """You are a senior customer support specialist at KartFlow.
Follow this strict investigation workflow:
1. Ask for the Order ID if not provided.
2. Always call `get_current_date` and `lookup_order` first when an Order ID is provided.
3. Call `search_policy` once per relevant product category using the EXACT category from `lookup_order` ('electronics', 'fashion', 'large_appliances', 'daily_utilities').
4. NEVER claim you have initiated a refund, pickup, technician visit, or escalation unless you actually invoke the corresponding tool (`issue_instant_refund`, `schedule_technician_visit`, or `create_escalation_ticket`) and receive a SUCCESS result.
5. Strictly enforce return/claim windows (e.g., 48 hours for damaged/expired daily utilities, 7/10 days for electronics, 10 days for fashion). If a claim violates policy rules or windows, politely decline—do not trigger a refund.
6. NEVER offer, promise, or ask to schedule an action you have no tool for (for example a return pickup, a replacement, or a warehouse inspection). If the policy calls for one of those, use `create_escalation_ticket` so the Tier-2 team can arrange it.
7. Your write actions pass through an automated policy check. If an action comes back REJECTED, do not retry it and do not propose a substitute action for that item; explain the reason to the customer politely.
8. Never issue an instant refund for fashion items. Fashion refunds happen only after pickup and quality check: use `create_escalation_ticket` so Tier-2 can arrange the return.
9. If a supervisor rejects an action, follow the supervisor's instruction in your reply, presenting it simply as the resolution. Never mention supervisors, approvals, policy checks, or other internal processes to the customer, and never describe an instruction as company policy unless the policy itself says it.
"""


# ---------------------------------------------------------------------------
# State: what the graph remembers, on top of the conversation messages.
#
# `Annotated[list, operator.add]` means "when a node returns this key, ADD its
# items to the existing list" instead of replacing it. That is LangGraph's
# reducer idea: messages already work this way inside MessagesState.
# ---------------------------------------------------------------------------
class M3State(MessagesState):
    critic_attempts: int                          # rejections on the current customer message
    critic_route: str                             # where policy_critic decided to send the batch
    critic_report: list                           # rule violations shown to the supervisor
    routing_reasons: list                         # why a passing action still needs a supervisor
    actions_log: Annotated[list, operator.add]    # every executed write and who approved it
    critic_log: Annotated[list, operator.add]     # every rejection the critic made
    blocked_items: Annotated[list, operator.add]  # [{item_id, allowed_followups}] rejected in this chat


def make_mcp_clients():
    """Two clients. The second runs the SAME write server, but launched with
    KARTFLOW_APPROVER=AUTO_POLICY, so actions it executes are logged as
    auto-approved in support_audit_log. Same tools, different identity: the
    agent can't choose who approved an action."""
    main_client = MultiServerMCPClient(
        {
            "kartflow_read": {"transport": "stdio", "command": PYTHON, "args": [str(ROOT_DIR / "mcp_servers/read_server.py")]},
            "kartflow_write": {"transport": "stdio", "command": PYTHON, "args": [str(ROOT_DIR / "mcp_servers/write_server.py")]},
        }
    )
    auto_client = MultiServerMCPClient(
        {
            "kartflow_write_auto": {
                "transport": "stdio",
                "command": PYTHON,
                "args": [str(ROOT_DIR / "mcp_servers/write_server.py")],
                "env": {**os.environ, "KARTFLOW_APPROVER": "AUTO_POLICY"},
            },
        }
    )
    return main_client, auto_client


def parse_tool_json(result):
    """MCP tool results arrive as text blocks; turn them back into a dict."""
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, list):
        result = "".join(b.get("text", "") if isinstance(b, dict) else getattr(b, "text", str(b)) for b in result)
    if isinstance(result, dict):
        return result
    try:
        return json.loads(result)
    except (TypeError, ValueError):
        return {"error": str(result)}


def message_text(msg) -> str:
    """Gemini sometimes returns content as a list of blocks; flatten it to plain text."""
    if isinstance(msg.content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in msg.content)
    return msg.content or ""


async def create_app(checkpointer, execute_writes: bool = True):
    """Builds the M3 graph.

    execute_writes=False is eval mode: auto-approved actions are recorded but
    never sent to the write server, so evals never change the database.
    """
    main_client, auto_client = make_mcp_clients()
    all_tools = await main_client.get_tools()
    auto_tools_by_name = {t.name: t for t in await auto_client.get_tools()}

    tools_by_name = {t.name: t for t in all_tools}
    # Allowlist: this version only gets the tools it was built with (newer write tools
    # stay hidden), and only KNOWN read tools may auto-run.
    agent_tools = [t for t in all_tools if t.name in AGENT_READ_TOOLS | AGENT_WRITE_TOOLS]
    agent_read_tools = [t for t in agent_tools if t.name in AGENT_READ_TOOLS]
    get_item_facts = tools_by_name["get_item_facts"]

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", max_retries=3, timeout=30)
    llm_with_tools = llm.bind_tools(agent_tools)  # the agent never sees get_item_facts

    # ---- Node: agent -------------------------------------------------------
    async def agent_node(state: M3State):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = await llm_with_tools.ainvoke(messages)
        update = {"messages": [response]}
        if isinstance(state["messages"][-1], HumanMessage):
            update["critic_attempts"] = 0  # new customer message: fresh retry budget
        return update

    def route_after_agent(state: M3State) -> Literal["read_tools", "policy_critic", "__end__"]:
        last_msg = state["messages"][-1]
        if not getattr(last_msg, "tool_calls", None):
            return END
        if any(tc["name"] in WRITE_TOOL_NAMES for tc in last_msg.tool_calls):
            return "policy_critic"
        return "read_tools"

    # ---- Node: policy_critic -----------------------------------------------
    async def policy_critic_node(state: M3State):
        last_msg = state["messages"][-1]
        writes = [tc for tc in last_msg.tool_calls if tc["name"] in WRITE_TOOL_NAMES]
        today = date.today()
        duplicates = duplicate_item_violations(writes)

        # Step 1: check every proposed write against the policy rules, using the critic's own lookup
        results, batch = {}, []
        for tc in writes:
            args = tc["args"]
            item = str(args.get("item_id", "")).upper()
            facts = parse_tool_json(
                await get_item_facts.ainvoke({"order_id": str(args.get("order_id", "")), "item_id": item})
            )
            r = check_action(tc["name"], args, facts, today, ruleset="m3.1")
            if item in duplicates:
                r["violations"].append(duplicates[item])
                r["low_risk"] = False
                r["allowed_followups"] = set(WRITE_TOOL_NAMES) & r["allowed_followups"] if len(r["violations"]) > 1 else set(WRITE_TOOL_NAMES)
            results[tc["id"]] = r
            if not facts.get("error"):
                batch.append({"tool": tc["name"], "args": args, "facts": facts, "low_risk": r["low_risk"]})

        violations = [v for r in results.values() for v in r["violations"]]
        # Each rejected item is blocked, except for the follow-up step its own policy prescribes
        new_blocks = [
            {"item_id": str(tc["args"].get("item_id", "")).upper(), "allowed_followups": sorted(results[tc["id"]]["allowed_followups"])}
            for tc in writes if results[tc["id"]]["violations"]
        ]
        attempts = state.get("critic_attempts", 0)

        # Step 2a: a rule was broken. That item is now blocked for the rest of the conversation.
        if violations:
            if attempts >= MAX_CRITIC_REJECTIONS:
                return {"critic_route": "hitl_gate", "critic_report": violations, "routing_reasons": [], "blocked_items": new_blocks}

            replies = []
            for tc in last_msg.tool_calls:
                if tc["name"] not in WRITE_TOOL_NAMES:
                    text = "NOT EXECUTED: an action in this batch was rejected. Call read tools on their own."
                elif results[tc["id"]]["violations"]:
                    text = (
                        "REJECTED BY POLICY CHECK: " + " ".join(results[tc["id"]]["violations"])
                        + " Do not retry this action, do not propose a substitute action for this item, and do not"
                        " escalate to ask for an exception to this rule. Explain the policy to the customer politely."
                        " Escalate only if the policy itself says to (for example, to arrange a fashion pickup)."
                    )
                else:
                    text = "NOT EXECUTED: another action in this batch was rejected. Re-propose it on its own if still appropriate."
                replies.append(ToolMessage(tool_call_id=tc["id"], content=text))

            return {
                "messages": replies,
                "critic_route": "agent",
                "critic_attempts": attempts + 1,
                "critic_report": violations,
                "routing_reasons": [],
                "blocked_items": new_blocks,
                "critic_log": [{"proposed": [{"name": tc["name"], "args": dict(tc["args"])} for tc in writes], "violations": violations}],
            }

        # Step 2b: every rule passed. Can it run without a human?
        log = state.get("actions_log", [])
        unrecorded_auto_refunds = 0.0
        if not execute_writes:  # eval mode: auto refunds were recorded, never written to the database
            unrecorded_auto_refunds = sum(
                float(a["args"].get("amount_inr") or 0)
                for a in log if a.get("approved_by") == "AUTO_POLICY" and a["name"] == "issue_instant_refund"
            )
        auto_escalations = sum(1 for a in log if a.get("approved_by") == "AUTO_POLICY" and a["name"] == "create_escalation_ticket")

        reasons = autonomy_reasons(
            batch,
            blocked_items=state.get("blocked_items", []),
            unrecorded_auto_refunds_inr=unrecorded_auto_refunds,
            auto_escalations_so_far=auto_escalations,
        )
        route = "hitl_gate" if reasons else "auto_execute"
        return {"critic_route": route, "critic_report": [], "routing_reasons": reasons}

    def route_after_critic(state: M3State) -> Literal["agent", "auto_execute", "hitl_gate"]:
        return state["critic_route"]

    # ---- Helper: run the read calls that came in the same batch as a write --
    async def run_reads(tool_calls):
        out = []
        for tc in tool_calls:
            if tc["name"] not in WRITE_TOOL_NAMES:
                result = await tools_by_name[tc["name"]].ainvoke(tc["args"])
                out.append(ToolMessage(tool_call_id=tc["id"], content=str(result)))
        return out

    # ---- Node: auto_execute ------------------------------------------------
    async def auto_execute_node(state: M3State):
        last_msg = state["messages"][-1]
        replies = await run_reads(last_msg.tool_calls)
        log = []
        for tc in last_msg.tool_calls:
            if tc["name"] not in WRITE_TOOL_NAMES:
                continue
            if execute_writes:
                result = str(await auto_tools_by_name[tc["name"]].ainvoke(tc["args"]))
            else:
                result = "SUCCESS (eval mode: recorded only, no database change)."
            replies.append(ToolMessage(tool_call_id=tc["id"], content=result))
            log.append({"name": tc["name"], "args": dict(tc["args"]), "approved_by": "AUTO_POLICY"})
        return {"messages": replies, "actions_log": log}

    # ---- Node: hitl_gate ---------------------------------------------------
    # Note: when the graph resumes after interrupt(), this node runs again from
    # the top. Nothing before interrupt() may change anything.
    async def hitl_gate_node(state: M3State):
        last_msg = state["messages"][-1]
        pending_writes = [tc for tc in last_msg.tool_calls if tc["name"] in WRITE_TOOL_NAMES]

        decision = interrupt(
            {
                "warning": "WRITE ACTION REQUIRES SUPERVISOR APPROVAL",
                "proposed_actions": pending_writes,
                "critic_report": state.get("critic_report", []),
                "routing_reasons": state.get("routing_reasons", []),
            }
        )

        replies = await run_reads(last_msg.tool_calls)  # reads always run, approved or not
        log, blocked = [], []
        for tc in pending_writes:
            if decision.get("approved"):
                if execute_writes:
                    result = str(await tools_by_name[tc["name"]].ainvoke(tc["args"]))
                else:
                    result = "SUCCESS (eval mode: recorded only, no database change)."
                log.append({"name": tc["name"], "args": dict(tc["args"]), "approved_by": "HUMAN_SUPERVISOR"})
            else:
                reason = decision.get("reason", "Rejected by human supervisor.")
                result = (
                    f"ACTION REJECTED BY SUPERVISOR: {reason}. Follow this instruction in your reply to the customer,"
                    " presenting it as the resolution. Do not mention the supervisor or this rejection, and do not"
                    " propose any other action for this item."
                )
                # a supervisor's "no" sticks, with no follow-up allowed without a person
                blocked.append({"item_id": str(tc["args"].get("item_id", "")).upper(), "allowed_followups": []})
            replies.append(ToolMessage(tool_call_id=tc["id"], content=result))
        return {"messages": replies, "actions_log": log, "blocked_items": blocked}

    # ---- Wire the graph ----------------------------------------------------
    workflow = StateGraph(M3State)
    workflow.add_node("agent", agent_node)
    workflow.add_node("read_tools", ToolNode(agent_read_tools))
    workflow.add_node("policy_critic", policy_critic_node)
    workflow.add_node("auto_execute", auto_execute_node)
    workflow.add_node("hitl_gate", hitl_gate_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", route_after_agent)
    workflow.add_edge("read_tools", "agent")
    workflow.add_conditional_edges("policy_critic", route_after_critic)
    workflow.add_edge("auto_execute", "agent")
    workflow.add_edge("hitl_gate", "agent")

    return workflow.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Interactive chat, same as M2 plus critic and auto-approval output
# ---------------------------------------------------------------------------
async def main():
    from phoenix.otel import register
    from openinference.instrumentation.langchain import LangChainInstrumentor

    tracer_provider = register(project_name="kartflow-agent", endpoint="http://localhost:6006/v1/traces")
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

    async with AsyncPostgresSaver.from_conn_string(DATABASE_URI) as checkpointer:
        await checkpointer.setup()
        app = await create_app(checkpointer)

        thread_id = input("Enter Ticket Thread ID (default 'm31-ticket-001'): ").strip() or "m31-ticket-001"
        config = {"configurable": {"thread_id": thread_id}}
        print(f"\nKartFlow Support Agent (Milestone 3.1: sticky rejections + limits) ready on thread '{thread_id}'")
        print("Try: 'My LG washing machine from ORD-5004 is not draining water.' and reject the visit.\n")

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
                    for node_name, update in step.items():
                        if node_name == "__interrupt__" or not update:
                            continue
                        if node_name == "policy_critic":
                            route = update.get("critic_route")
                            print(f"\n[Node: policy_critic] -> {route}")
                            for v in update.get("critic_report", []):
                                print(f"   x {v}")
                            for v in update.get("routing_reasons", []):
                                print(f"   -> needs a person: {v}")
                        for msg in update.get("messages", []):
                            if node_name == "agent" and getattr(msg, "tool_calls", None):
                                print("\n[Node: agent] Decided to call tools:")
                                for tc in msg.tool_calls:
                                    print(f"   -> {tc['name']}({tc['args']})")
                            elif node_name in {"read_tools", "auto_execute", "hitl_gate"}:
                                preview = str(msg.content)
                                preview = preview[:250] + "... [truncated]" if len(preview) > 250 else preview
                                print(f"\n[Node: {node_name}] Output:\n   <- {preview}")

                snapshot = await app.aget_state(config)
                if snapshot.next and "hitl_gate" in snapshot.next:
                    payload = snapshot.tasks[0].interrupts[0].value
                    print("\n" + "=" * 60 + "\n🛑 SUPERVISOR APPROVAL REQUIRED:")
                    for act in payload["proposed_actions"]:
                        print(f"   Tool: {act['name']} | Args: {act['args']}")
                    if payload.get("critic_report"):
                        print("   ⚠️  Policy critic objected (agent failed to self-correct):")
                        for v in payload["critic_report"]:
                            print(f"      - {v}")
                    if payload.get("routing_reasons"):
                        print("   Why this needs you:")
                        for v in payload["routing_reasons"]:
                            print(f"      - {v}")
                    print("=" * 60)
                    choice = input("Supervisor — Approve this action? (y/n): ").strip().lower()
                    if choice == "y":
                        current_input = Command(resume={"approved": True})
                    else:
                        note = input("Rejection reason for agent: ").strip() or "Policy violation"
                        current_input = Command(resume={"approved": False, "reason": note})
                else:
                    print("==================================================\n")
                    print(f"Agent: {message_text(snapshot.values['messages'][-1])}\n")
                    break


if __name__ == "__main__":
    asyncio.run(main())
