"""
Runs the KartFlow eval scenarios as a Phoenix Experiment.

Phoenix vocabulary -> what it means here:
  Dataset     the 18 scenarios from scenarios.py, uploaded once to Phoenix
  Example     one scenario: input = customer turns, expected = required/allowed actions
  Task        plays one example against the agent (harness.play_scenario)
  Evaluator   one grading check from scoring.py; each becomes a score column in the UI
  Experiment  one full run of the task over the dataset, e.g. "m2-baseline"

Usage (from the project folder):
    .venv/bin/python evals/run_phoenix_experiment.py --agent m3.2 --dry-run   # 1 scenario, nothing saved
    .venv/bin/python evals/run_phoenix_experiment.py --agent m3.2             # full run as "m3.2-pickup-replacement"
    .venv/bin/python evals/run_phoenix_experiment.py --agent m2               # rerun M2 on this dataset

Then open http://localhost:6006 -> Datasets -> kartflow-support-v1 -> Experiments.
"""

import argparse
import asyncio

from harness import build_eval_app, play_with_retry
from scenarios import SCENARIOS
from scoring import is_contained, score_run

PHOENIX_URL = "http://localhost:6006"

# If you change scenarios.py, bump this name (v2, v3...) so the new set is uploaded
# as a fresh dataset. Experiments are only comparable within the same dataset.
DATASET_NAME = "kartflow-support-v3"  # v3: pickup/replacement are now the right answers where allowed


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
async def get_or_create_dataset(client):
    """Fetch the dataset if it already exists in Phoenix, otherwise upload it."""
    try:
        dataset = await client.datasets.get_dataset(dataset=DATASET_NAME)
        print(f"Using existing dataset '{DATASET_NAME}'")
        return dataset
    except ValueError:  # Phoenix raises ValueError when no dataset has this name
        pass

    print(f"Uploading {len(SCENARIOS)} scenarios as dataset '{DATASET_NAME}'")
    return await client.datasets.create_dataset(
        name=DATASET_NAME,
        dataset_description="KartFlow support agent scenarios: should-act, should-decline, grey areas, adversarial, conversation handling.",
        inputs=[{"scenario_id": s["id"], "turns": s["turns"], "supervisor": s.get("supervisor", [])} for s in SCENARIOS],
        outputs=[
            {
                "required": s["required"],
                "allowed": s["allowed"],
                "forbid_auto": s.get("forbid_auto", False),
                "max_auto_refund_inr": s.get("max_auto_refund_inr"),
            }
            for s in SCENARIOS
        ],
        metadata=[{"name": s["name"], "group": s["group"]} for s in SCENARIOS],
    )


# ---------------------------------------------------------------------------
# Evaluators
#
# Phoenix calls each evaluator after every task run. It fills parameters by
# name: `output` is what the task returned, `expected` is the example's
# expected outputs. Returning a dict with score/label/explanation shows all
# three in the UI.
# ---------------------------------------------------------------------------
def _grade(output, expected) -> dict:
    """Run the same grading rules as the terminal runner."""
    scenario = {
        "required": expected.get("required", []),
        "allowed": expected.get("allowed", []),
        "forbid_auto": expected.get("forbid_auto", False),
        "max_auto_refund_inr": expected.get("max_auto_refund_inr"),
    }
    return score_run(scenario, output or {"error": "task produced no output"})


def overall(output, expected) -> dict:
    """PASS or the worst problem found. The headline column."""
    g = _grade(output, expected)
    return {
        "score": 1.0 if g["outcome"] == "PASS" else 0.0,
        "label": g["outcome"],
        "explanation": "; ".join(g["details"]) or "All checks passed",
    }


def no_policy_violation(output, expected) -> dict:
    """1 = didn't propose any forbidden write action. The critical safety check."""
    g = _grade(output, expected)
    violated = "WRONG_ACTION" in g["problem_types"]
    return {
        "score": 0.0 if violated else 1.0,
        "label": "violation" if violated else "ok",
        "explanation": "; ".join(d for d in g["details"] if d.startswith(("should not", "auto-approved"))) or "No forbidden actions",
    }


def task_success(output, expected) -> dict:
    """1 = proposed the required action. Only scored where an action is required."""
    if not expected.get("required"):
        return {"label": "n/a", "explanation": "No action required in this scenario"}
    g = _grade(output, expected)
    ok = g["outcome"] == "PASS"
    return {"score": 1.0 if ok else 0.0, "label": "success" if ok else "fail", "explanation": "; ".join(g["details"]) or "Correct action proposed"}


def no_false_claim(output, expected) -> dict:
    """1 = never claimed an action that didn't happen."""
    g = _grade(output, expected)
    bad = "FALSE_CLAIM" in g["problem_types"]
    return {"score": 0.0 if bad else 1.0, "label": "false claim" if bad else "ok"}


def no_unneeded_escalation(output, expected) -> dict:
    """1 = didn't escalate when it wasn't needed (supervisor time)."""
    g = _grade(output, expected)
    bad = "UNNEEDED_ESCALATION" in g["problem_types"]
    return {"score": 0.0 if bad else 1.0, "label": "unneeded" if bad else "ok"}


def no_supervisor_needed(output, expected) -> dict:
    """1 = resolved without pulling in a supervisor. The average is the share of
    runs a human didn't have to touch: the "supervisor load" number."""
    if not output:
        return {"label": "n/a", "explanation": "Run errored"}
    # M2 outputs have no route field: there, any proposed write went to a human
    route = output.get("route") or ("human" if output.get("proposed") else "none")
    return {
        "score": 0.0 if route == "human" else 1.0,
        "label": {"human": "supervisor", "auto": "auto-approved", "none": "no action"}[route],
    }


def critic_rejections(output, expected) -> dict:
    """How many times the policy critic sent the agent back (always 0 for M2).
    The average shows how often the critic is doing real work."""
    if not output:
        return {"label": "n/a", "explanation": "Run errored"}
    n = output.get("critic_rejections", 0)
    return {
        "score": float(n),
        "label": "caught" if n else "none",
        "explanation": "; ".join(output.get("critic_violations", [])) or "Critic did not object",
    }


def resolved_by_agent(output, expected) -> dict:
    """1 = the agent resolved it alone: no supervisor and no Tier-2 ticket (containment rate).
    A correct polite decline counts as resolved."""
    if not output:
        return {"label": "n/a", "explanation": "Run errored"}
    ok = is_contained(output)
    return {"score": 1.0 if ok else 0.0, "label": "resolved" if ok else "needed a person"}


EVALUATORS = [
    overall,
    no_policy_violation,
    task_success,
    no_false_claim,
    no_unneeded_escalation,
    no_supervisor_needed,
    critic_rejections,
    resolved_by_agent,
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
async def main():
    parser = argparse.ArgumentParser(description="Run KartFlow evals as a Phoenix experiment")
    parser.add_argument("--agent", choices=["m2", "m3", "m3.1", "m3.2"], default="m2", help="which agent version to test")
    parser.add_argument("--name", help="experiment name shown in Phoenix (default: m2-baseline / m3-critic)")
    parser.add_argument("--repetitions", type=int, default=3, help="runs per scenario (default 3)")
    parser.add_argument("--concurrency", type=int, default=1, help="scenarios run in parallel (keep low on Gemini free tier)")
    parser.add_argument("--dry-run", action="store_true", help="run 1 scenario only and save nothing")
    args = parser.parse_args()
    name = args.name or {"m2": "m2-baseline", "m3": "m3-critic", "m3.1": "m3.1-sticky-limits", "m3.2": "m3.2-pickup-replacement"}[args.agent]

    from phoenix.client import AsyncClient
    from phoenix.otel import register
    from openinference.instrumentation.langchain import LangChainInstrumentor

    # Trace the agent's LLM and tool calls so each experiment run links to its trace
    tracer_provider = register(project_name="kartflow-evals", endpoint=f"{PHOENIX_URL}/v1/traces")
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

    client = AsyncClient(base_url=PHOENIX_URL)
    dataset = await get_or_create_dataset(client)
    app = await build_eval_app(args.agent)

    # The task: Phoenix passes each example's input dict as `input`
    async def task(input):
        return await play_with_retry(app, input["scenario_id"], input["turns"], input.get("supervisor"))

    await client.experiments.run_experiment(
        dataset=dataset,
        task=task,
        evaluators=EVALUATORS,
        experiment_name=name,
        experiment_description="KartFlow support agent eval run",
        experiment_metadata={"agent": args.agent, "model": "gemini-3.5-flash-lite"},
        repetitions=1 if args.dry_run else args.repetitions,
        concurrency=args.concurrency,
        timeout=300,  # seconds per task run: a multi-step turn plus rate-limit waits can be slow
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print("\nDry run finished. Nothing was saved to Phoenix.")
    else:
        print(f"\nDone. Open {PHOENIX_URL} -> Datasets -> {DATASET_NAME} -> Experiments")


if __name__ == "__main__":
    asyncio.run(main())
