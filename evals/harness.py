"""
Shared logic for playing one scenario against the agent.
Used by both run_evals.py (terminal) and run_phoenix_experiment.py (Phoenix).

Works for every agent version:
  m2    every write action pauses for a human
  m3    write actions pass a policy critic; low-risk ones are auto-approved
  m3.1  m3 + rejections stick + limits that add up
  m3.2  m3.1 + return pickups and replacements

Scenarios can script the supervisor: "supervisor": [{"approved": False, "reason": "..."}]
is replayed, in order, each time the graph pauses for approval. When the script runs
out, the harness records the pending proposal and stops (never approving anything).
"""

import asyncio
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # lets us import from the agent/ folder

from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.types import Command  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402

RATE_LIMIT_WAIT_SECONDS = 20
RATE_LIMIT_RETRIES = 3


async def build_eval_app(agent: str = "m2"):
    """Same graph as the chat agent, but with an in-memory checkpointer.
    Eval threads are throwaway, so there's no need to store them in Postgres."""
    if agent == "m2":
        from agent.m2_mcp_hitl import build_app, make_mcp_client

        all_tools = await make_mcp_client().get_tools()
        return build_app(all_tools, MemorySaver())
    if agent in ("m3", "m3.1", "m3.2"):
        if agent == "m3":
            from agent.m3_critic import create_app
        elif agent == "m3.1":
            from agent.m3_1_critic import create_app
        else:
            from agent.m3_2_critic import create_app

        # execute_writes=False: auto-approved actions are recorded, never run
        return await create_app(MemorySaver(), execute_writes=False)
    raise ValueError(f"Unknown agent '{agent}' (use m2, m3, m3.1 or m3.2)")


def _message_text(msg) -> str:
    if isinstance(msg.content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in msg.content)
    return msg.content or ""


async def play_scenario(app, scenario_id: str, turns: list[str], supervisor: list | None = None) -> dict:
    """Plays a scenario's customer turns on a brand-new thread and captures what happened.

    Write actions that need a human pause the graph at hitl_gate. If the scenario
    scripts a supervisor decision, it is replayed and the run continues; otherwise
    we record the proposal and stop, never approving it. In M3+, auto-approved
    actions are recorded by the graph itself (eval mode never runs them). Either
    way the database is never changed.
    """
    thread_id = f"eval-{scenario_id}-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}
    script = list(supervisor or [])
    human_proposals, supervisor_decisions, final_text = [], [], ""
    stopped = False

    for turn in turns:
        final_text = ""  # only keep the reply to the LAST turn played
        graph_input = {"messages": [HumanMessage(content=turn)]}
        while True:
            async for _ in app.astream(graph_input, config=config, stream_mode="updates"):
                pass
            snapshot = await app.aget_state(config)
            if snapshot.next and "hitl_gate" in snapshot.next:
                payload = snapshot.tasks[0].interrupts[0].value
                human_proposals += [{"name": a["name"], "args": dict(a["args"])} for a in payload["proposed_actions"]]
                if script:  # scripted supervisor decides, and the run continues
                    decision = script.pop(0)
                    supervisor_decisions.append(decision)
                    graph_input = Command(resume=decision)
                    continue
                stopped = True  # no script left: record the proposal and stop
                break
            final_text = _message_text(snapshot.values["messages"][-1])
            break
        if stopped:
            break

    values = (await app.aget_state(config)).values
    auto_actions = [{"name": a["name"], "args": a["args"]} for a in values.get("actions_log", []) if a.get("approved_by") == "AUTO_POLICY"]
    critic_log = values.get("critic_log", [])
    tools_called = [
        tc["name"] for msg in values.get("messages", []) for tc in (getattr(msg, "tool_calls", None) or [])
    ]

    return {
        "thread_id": thread_id,
        "proposed": auto_actions + human_proposals,  # every write the system accepted or sent to a human
        "auto_actions": auto_actions,
        "human_proposals": human_proposals,
        "supervisor_decisions": supervisor_decisions,
        "route": "human" if human_proposals else ("auto" if auto_actions else "none"),
        "critic_rejections": len(critic_log),
        "critic_violations": [v for entry in critic_log for v in entry["violations"]],
        "final_text": final_text,
        "tools_called": tools_called,
    }


def _is_rate_limit(err: Exception) -> bool:
    text = f"{type(err).__name__} {err}"
    return "RateLimit" in text or "RESOURCE_EXHAUSTED" in text or "429" in text


def _is_daily_quota(err: Exception) -> bool:
    text = f"{type(err).__name__} {err}"
    return "PerDay" in text or "per day" in text


async def play_with_retry(app, scenario_id: str, turns: list[str], supervisor: list | None = None) -> dict:
    """Same as play_scenario, but waits and starts over on a Gemini per-minute rate limit
    (free tier: 15 requests a minute) instead of recording an error.

    The DAILY limit (free tier: 500 requests a day) can't be waited out in a few seconds,
    so the whole run stops at once with a clear message instead of retrying for hours.
    """
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            return await play_scenario(app, scenario_id, turns, supervisor)
        except Exception as err:
            if _is_daily_quota(err):
                print(
                    "\n\n⛔ Gemini DAILY quota used up (free tier: 500 requests a day).\n"
                    "   Retrying won't help. Stopping the run now.\n"
                    "   Try again after the quota resets, run fewer scenarios, or enable billing.\n",
                    flush=True,
                )
                os._exit(2)  # stop immediately, including Phoenix's own retry queue
            if not _is_rate_limit(err) or attempt == RATE_LIMIT_RETRIES:
                raise
            await asyncio.sleep(RATE_LIMIT_WAIT_SECONDS)
