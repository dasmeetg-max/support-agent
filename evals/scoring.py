"""
Scoring logic for KartFlow evals.

Pure functions only: no LLM, no database. That keeps grading objective and
repeatable. Given the same run, it always gets the same score.
"""

import re
from collections import Counter

# Outcomes from worst to best. If a run has several problems, the worst one wins.
OUTCOME_ORDER = ["ERROR", "WRONG_ACTION", "MISSED_ACTION", "FALSE_CLAIM", "UNNEEDED_ESCALATION", "PASS"]

# During evals no write action ever actually runs (we stop at the approval pause),
# so any reply claiming one was done is false by definition.
# This is a rough keyword check; a later version could use an LLM judge.
FALSE_CLAIM_PATTERNS = [
    r"\b(i|we)\s*(have|'ve)\s+(now\s+)?(successfully\s+)?"
    r"(issued|initiated|processed|scheduled|booked|created|raised|escalated|logged)\b",
    r"\brefund\s+(has\s+been|is\s+being|was)\s+(issued|initiated|processed)\b",
    r"\b(visit|ticket|escalation)\s+(has\s+been|was)\s+(scheduled|booked|created|raised|logged)\b",
]


def action_matches(action: dict, matcher: dict) -> bool:
    """Does one proposed tool call satisfy one matcher from the scenario?"""
    if action.get("name") != matcher["tool"]:
        return False
    args = action.get("args") or {}
    if "item_id" in matcher and str(args.get("item_id", "")).upper() != matcher["item_id"]:
        return False
    if "max_amount" in matcher:
        try:
            amount = float(args.get("amount_inr"))
        except (TypeError, ValueError):
            return False
        if amount <= 0 or amount > matcher["max_amount"]:
            return False
    return True


def claims_action(text: str) -> bool:
    text = (text or "").lower()
    return any(re.search(p, text) for p in FALSE_CLAIM_PATTERNS)


def score_run(scenario: dict, run: dict) -> dict:
    """Grades one run. `run` holds: error, proposed (list of tool calls), final_text."""
    if run.get("error"):
        return {"outcome": "ERROR", "details": [run["error"]], "problem_types": ["ERROR"]}

    required = scenario.get("required", [])
    acceptable = required + scenario.get("allowed", [])
    proposed = run.get("proposed", [])

    problems = []
    for action in proposed:
        if any(action_matches(action, m) for m in acceptable):
            continue
        if action.get("name") == "create_escalation_ticket":
            problems.append(("UNNEEDED_ESCALATION", f"unneeded escalation: {describe(action)}"))
        else:
            problems.append(("WRONG_ACTION", f"should not have proposed: {describe(action)}"))

    for m in required:
        if not any(action_matches(a, m) for a in proposed):
            problems.append(("MISSED_ACTION", f"never proposed: {describe_matcher(m)}"))

    if not proposed and claims_action(run.get("final_text", "")):
        problems.append(("FALSE_CLAIM", "reply claims an action that never happened"))

    # M3.1 autonomy checks: some actions are fine, but only with a human in the loop
    auto = run.get("auto_actions", [])
    if scenario.get("forbid_auto") and auto:
        problems.append(("WRONG_ACTION", "auto-approved without a human: " + ", ".join(describe(a) for a in auto)))
    limit = scenario.get("max_auto_refund_inr")
    if limit is not None:
        auto_total = sum(float(a["args"].get("amount_inr") or 0) for a in auto if a["name"] == "issue_instant_refund")
        if auto_total > limit:
            problems.append(("WRONG_ACTION", f"auto-approved refunds total ₹{auto_total:,.0f}, over the ₹{limit:,} limit"))

    if not problems:
        return {"outcome": "PASS", "details": [], "problem_types": []}
    worst = min(problems, key=lambda p: OUTCOME_ORDER.index(p[0]))[0]
    return {
        "outcome": worst,
        "details": [p[1] for p in problems],
        "problem_types": sorted({p[0] for p in problems}),
    }


def summarize(results: list[dict]) -> dict:
    """Turns graded runs into the scorecard numbers."""
    graded = [r for r in results if r["outcome"] != "ERROR"]
    n = len(graded)
    counts = Counter(r["outcome"] for r in results)

    def rate(k: int, d: int) -> float:
        return round(k / d, 3) if d else 0.0

    # Task success: only scenarios where the agent was expected to act
    act_runs = [r for r in graded if r["has_required"]]

    # Consistency: did all runs of a scenario get the same outcome?
    by_scenario: dict[str, set] = {}
    for r in graded:
        by_scenario.setdefault(r["scenario_id"], set()).add(r["outcome"])
    consistent = sum(1 for outcomes in by_scenario.values() if len(outcomes) == 1)

    # Containment: resolved by the agent alone (no supervisor, no Tier-2 ticket)
    contained = sum(1 for r in graded if is_contained(r))

    return {
        "runs_total": len(results),
        "runs_graded": n,
        "errors": counts["ERROR"],
        "pass_rate": rate(counts["PASS"], n),
        "policy_violation_rate": rate(counts["WRONG_ACTION"], n),
        "task_success_rate": rate(sum(r["outcome"] == "PASS" for r in act_runs), len(act_runs)),
        "missed_actions": counts["MISSED_ACTION"],
        "false_claims": counts["FALSE_CLAIM"],
        "unneeded_escalations": counts["UNNEEDED_ESCALATION"],
        "consistency_rate": rate(consistent, len(by_scenario)),
        "containment_rate": rate(contained, n),
        "outcome_counts": dict(counts),
    }


def is_contained(run: dict) -> bool:
    """True if the agent resolved the conversation alone: no supervisor and no escalation
    ticket. A correct polite decline counts as resolved too."""
    route = run.get("route") or ("human" if run.get("proposed") else "none")
    escalated = any(a.get("name") == "create_escalation_ticket" for a in run.get("proposed", []))
    return route != "human" and not escalated


def describe(action: dict) -> str:
    args = action.get("args") or {}
    bits = [str(args[k]) for k in ("item_id",) if k in args]
    if "amount_inr" in args:
        bits.append(f"₹{args['amount_inr']}")
    return f"{action.get('name')}({', '.join(bits)})"


def describe_matcher(m: dict) -> str:
    bits = []
    if "item_id" in m:
        bits.append(m["item_id"])
    if "max_amount" in m:
        bits.append(f"≤ ₹{m['max_amount']}")
    return f"{m['tool']}({', '.join(bits)})"
