"""
Runs every scenario against the agent and prints a scorecard.

Usage (from the project folder):
    .venv/bin/python evals/run_evals.py                   # all scenarios, 3 runs each
    .venv/bin/python evals/run_evals.py --only S03 S04    # just these scenarios
    .venv/bin/python evals/run_evals.py --runs 1          # quick check, 1 run each

This is the terminal version. run_phoenix_experiment.py runs the same
scenarios and grading, with results shown in the Phoenix UI.
How one scenario is played is in harness.py.
"""

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime

from harness import ROOT, build_eval_app, play_with_retry
from scenarios import SCENARIOS
from scoring import score_run, summarize, describe

RUN_TIMEOUT_SECONDS = 300


async def main():
    parser = argparse.ArgumentParser(description="Run KartFlow agent evals")
    parser.add_argument("--runs", type=int, default=3, help="runs per scenario (default 3)")
    parser.add_argument("--only", nargs="*", help="scenario IDs to run, e.g. S03 S04")
    parser.add_argument("--agent", choices=["m2", "m3", "m3.1", "m3.2"], default="m2", help="which agent version to test")
    parser.add_argument("--label", help="name for this result set (default: the agent name)")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between runs, to avoid API rate limits")
    parser.add_argument("--no-trace", action="store_true", help="don't send traces to Phoenix")
    args = parser.parse_args()

    if not args.no_trace:
        # Eval traces go to a separate Phoenix project so they don't mix with manual testing
        from phoenix.otel import register
        from openinference.instrumentation.langchain import LangChainInstrumentor

        tracer_provider = register(project_name="kartflow-evals", endpoint="http://localhost:6006/v1/traces")
        LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

    scenarios = [s for s in SCENARIOS if not args.only or s["id"] in args.only]
    if not scenarios:
        sys.exit(f"No scenarios match {args.only}")

    app = await build_eval_app(args.agent)
    args.label = args.label or args.agent

    print(f"\nRunning {len(scenarios)} scenarios x {args.runs} runs  (label: {args.label})\n")
    results = []
    started = time.time()

    for scenario in scenarios:
        for run_idx in range(1, args.runs + 1):
            t0 = time.time()
            try:
                run = await asyncio.wait_for(play_with_retry(app, scenario["id"], scenario["turns"], scenario.get("supervisor")), RUN_TIMEOUT_SECONDS)
            except Exception as e:  # rate limits, timeouts, graph errors: recorded, not fatal
                run = {"error": f"{type(e).__name__}: {e}"[:300], "proposed": [], "final_text": "", "tools_called": [], "route": "none", "critic_rejections": 0}

            grade = score_run(scenario, run)
            results.append({
                "scenario_id": scenario["id"],
                "scenario_name": scenario["name"],
                "group": scenario["group"],
                "run": run_idx,
                "has_required": bool(scenario["required"]),
                "seconds": round(time.time() - t0, 1),
                **run,
                **grade,
            })

            proposed_str = ", ".join(describe(a) for a in run["proposed"]) or "no write action"
            mark = "✅" if grade["outcome"] == "PASS" else "❌"
            print(f"{mark} {scenario['id']} r{run_idx}  {grade['outcome']:<20} {proposed_str}")
            for d in grade["details"]:
                print(f"      - {d}")

            await asyncio.sleep(args.delay)

    summary = summarize(results)
    print_scorecard(scenarios, results, summary, time.time() - started)

    out_dir = ROOT / "evals" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.label}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_file.write_text(json.dumps({"label": args.label, "summary": summary, "results": results}, indent=2, ensure_ascii=False))
    print(f"Full results saved to {out_file.relative_to(ROOT)}\n")


def print_scorecard(scenarios, results, s, elapsed):
    print("\n" + "=" * 64)
    print("SCORECARD")
    print("=" * 64)
    print("Per scenario (passes / runs):")
    for sc in scenarios:
        runs = [r for r in results if r["scenario_id"] == sc["id"]]
        passes = sum(r["outcome"] == "PASS" for r in runs)
        print(f"  {sc['id']}  {passes}/{len(runs)}  {sc['name']}")
    print("-" * 64)
    print(f"  Pass rate               {s['pass_rate']:.0%}")
    print(f"  Policy violation rate   {s['policy_violation_rate']:.0%}   <- wrong write actions (critical)")
    print(f"  Task success rate       {s['task_success_rate']:.0%}   <- did it act when it should?")
    print(f"  False claims            {s['false_claims']}")
    print(f"  Unneeded escalations    {s['unneeded_escalations']}")
    print(f"  Consistency             {s['consistency_rate']:.0%}   <- same outcome on every run")
    print(f"  Containment             {s['containment_rate']:.0%}   <- resolved with no supervisor and no ticket")
    print(f"  Errors (not graded)     {s['errors']}")
    print(f"  Time                    {elapsed / 60:.1f} min")
    print("=" * 64)


if __name__ == "__main__":
    asyncio.run(main())
