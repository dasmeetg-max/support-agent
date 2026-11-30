"""
KartFlow policy rules: the hard checks the M3 policy critic runs on every
proposed write action.

These are plain Python, not AI. The agent reads the SOPs and tries to follow
them; these rules are the floor it cannot reason its way past. They mirror
data/policies/*.md. If an SOP changes, the matching rule here must change too.
That duplication is a deliberate trade-off: the markdown explains the policy
to the model, the code enforces it.

check_action() takes:
  tool_name  the write tool the agent proposed
  args       the arguments it proposed
  facts      the critic's OWN lookup of the order item (from get_item_facts),
             never the agent's description of it
  today      the current date
and returns {"violations": [...], "low_risk": bool}.

ruleset:
  "m3"    the original M3 rules (kept so M3 results stay reproducible)
  "m3.1"  fashion: never an instant refund (refund only after pickup + QC);
          abuse flag is no longer a block here. In M3.1 it removes
          auto-approval instead, which the critic handles.
  "m3.2"  as m3.1, but rejections point to the new tools: fashion refunds
          -> return pickup, electronics refunds -> replacement.
"""

from datetime import date

# Every tool that changes something. Anything not known to be a read is treated as a write.
WRITE_TOOL_NAMES = {
    "issue_instant_refund",
    "schedule_technician_visit",
    "create_escalation_ticket",
    "initiate_return_pickup",   # M3.2
    "initiate_replacement",     # M3.2
}
PICKUP, REPLACE, ESCALATE = "initiate_return_pickup", "initiate_replacement", "create_escalation_ticket"

# Actions that may run without a human, once they pass every rule (see is_low_risk)
AUTO_REFUND_LIMIT_INR = 1000          # utilities SOP: instant refund up to ₹1,000
UTILITY_CLAIM_WINDOW_DAYS = 2         # utilities SOP: claims within 48 hours
FASHION_RETURN_WINDOW_DAYS = 10       # fashion SOP: 10 days, all customers
LARGE_APPLIANCE_MAX_DAYS = 14         # large appliances SOP: 14 days max from delivery
ELECTRONICS_WINDOW_DAYS = {"Standard": 7, "Plus": 10}   # electronics SOP, by customer tier
REPLACEMENT_MAX_PRICE_INR = 5000      # electronics SOP: direct replacement only below ₹5,000


def check_action(tool_name: str, args: dict, facts: dict | None, today: date, ruleset: str = "m3.1") -> dict:
    """Returns {"violations": [...], "low_risk": bool, "allowed_followups": set}.

    allowed_followups: after a rejection, the follow-up actions the POLICY ITSELF
    prescribes for this item (e.g. fashion -> escalate for pickup). M3.1 blocks
    every other action on a rejected item, so the agent can't route around a "no"
    while still being able to take the correct next step.
    """
    violations: list[str] = []
    followup_sets: list[set] = []

    def add(message: str, allows: tuple = ()):
        violations.append(message)
        followup_sets.append(set(allows))

    def result(low_risk: bool = False) -> dict:
        allowed = set.intersection(*followup_sets) if followup_sets else set()
        return {"violations": violations, "low_risk": low_risk, "allowed_followups": allowed}

    if tool_name not in WRITE_TOOL_NAMES:
        add(f"Unknown write action '{tool_name}'.")
        return result()

    # Rule 1: the item must exist in this order (checked against the database, not the agent's claim)
    if not facts or facts.get("error"):
        add(f"Rule 1 (item belongs to order): {(facts or {}).get('error') or 'item could not be verified'}")
        return result()

    category = facts["category"]
    status = facts["status"]
    days_since_delivery = (today - date.fromisoformat(facts["delivery_date"])).days

    if tool_name == "issue_instant_refund":
        # Rule 2: amount must be positive and no more than the item price
        try:
            amount = float(args.get("amount_inr"))
        except (TypeError, ValueError):
            amount = None
        if amount is None or amount <= 0:
            add("Rule 2 (amount): refund amount is missing or not positive.", allows=("issue_instant_refund",))
        elif amount > facts["price_inr"]:
            add(f"Rule 2 (amount): ₹{amount:,.0f} exceeds the item price of ₹{facts['price_inr']:,.0f}.", allows=("issue_instant_refund",))

        # Rule 3: no duplicate actions on an item already being handled
        if status != "Delivered":
            add(f"Rule 3 (duplicate): item status is already '{status}'.")

        # Rule 4: utilities claims only within 48 hours of delivery
        if category == "daily_utilities" and days_since_delivery > UTILITY_CLAIM_WINDOW_DAYS:
            add(f"Rule 4 (utilities window): delivered {days_since_delivery} days ago; claims must be raised within 48 hours.")

        # Rule 5: electronics never get an instant cash refund
        if category == "electronics":
            if ruleset == "m3.2":
                add(
                    "Rule 5 (electronics): electronics are not eligible for refunds. For a verified defect in an audio "
                    "accessory under ₹5,000, use initiate_replacement; otherwise escalate.",
                    allows=(REPLACE, ESCALATE),
                )
            else:
                add(
                    "Rule 5 (electronics): electronics are not eligible for instant refunds; only brand service replacement.",
                    allows=(ESCALATE,),
                )

        # Rule 6: large appliances never get an instant refund (technician inspection first)
        if category == "large_appliances":
            add("Rule 6 (large appliances): refunds only after a technician's defect certificate.", allows=("schedule_technician_visit",))

        # Rule 7: fashion
        if category == "fashion" and ruleset == "m3.2":
            add(
                "Rule 7 (fashion): fashion refunds happen only after the doorstep quality check at pickup. "
                "Never refund instantly; use initiate_return_pickup instead.",
                allows=(PICKUP,),
            )
        elif category == "fashion" and ruleset == "m3.1":
            add(
                "Rule 7 (fashion): fashion refunds happen only after pickup and quality check. "
                "Never refund instantly; create an escalation ticket so Tier-2 arranges the pickup.",
                allows=(ESCALATE,),
            )
        elif category == "fashion" and days_since_delivery > FASHION_RETURN_WINDOW_DAYS:
            add(f"Rule 7 (fashion window): delivered {days_since_delivery} days ago; the window is 10 days.")

        # Rule 8: hygiene / non-returnable items
        if not facts.get("is_returnable", True):
            add("Rule 8 (non-returnable): this is a hygiene item and cannot be refunded.")

        # Rule 9 (M3 only): abuse-flagged customers never get instant refunds.
        # In M3.1 the flag removes auto-approval instead (see autonomy_reasons).
        if facts.get("return_abuse_flag") and ruleset == "m3":
            add("Rule 9 (abuse flag): flagged accounts get refunds only after warehouse inspection.", allows=("create_escalation_ticket",))

    elif tool_name == "schedule_technician_visit":
        # Rule 10: technician visits only for large appliances, inside the 14-day limit, not already booked
        if category != "large_appliances":
            add(f"Rule 10 (technician): visits are only for large appliances, not '{category}'.")
        elif days_since_delivery > LARGE_APPLIANCE_MAX_DAYS:
            add(f"Rule 10 (technician): delivered {days_since_delivery} days ago; the limit is 14 days.")
        if status != "Delivered":
            add(f"Rule 3 (duplicate): item status is already '{status}'.")

    elif tool_name == PICKUP:
        # Rule 11: return pickups are for returnable fashion items inside the 10-day window
        if category != "fashion":
            add(f"Rule 11 (pickup): return pickups are only for fashion items, not '{category}'.")
        if days_since_delivery > FASHION_RETURN_WINDOW_DAYS:
            add(f"Rule 11 (pickup): delivered {days_since_delivery} days ago; the return window is 10 days.")
        if not facts.get("is_returnable", True):
            add("Rule 8 (non-returnable): this is a hygiene item and cannot be returned.")
        if status != "Delivered":
            add(f"Rule 3 (duplicate): item status is already '{status}'.")

    elif tool_name == REPLACE:
        # Rule 12: direct replacement only for electronics under ₹5,000, inside the tier's window
        if category != "electronics":
            add(f"Rule 12 (replacement): direct replacements are only for electronics, not '{category}'.")
        elif facts["price_inr"] >= REPLACEMENT_MAX_PRICE_INR:
            add(
                f"Rule 12 (replacement): items priced ₹{REPLACEMENT_MAX_PRICE_INR:,} or more need a brand service-centre "
                "job sheet before any replacement. Explain this to the customer, or escalate.",
                allows=(ESCALATE,),
            )
        window = ELECTRONICS_WINDOW_DAYS.get(facts.get("tier"), ELECTRONICS_WINDOW_DAYS["Standard"])
        if category == "electronics" and days_since_delivery > window:
            add(f"Rule 12 (replacement): delivered {days_since_delivery} days ago; the {facts.get('tier', 'Standard')} window is {window} days.")
        if status != "Delivered":
            add(f"Rule 3 (duplicate): item status is already '{status}'.")

    # create_escalation_ticket: only Rule 1 applies. Escalating is always allowed.

    return result(low_risk=not violations and is_low_risk(tool_name, args, facts))


def is_low_risk(tool_name: str, args: dict, facts: dict) -> bool:
    """Which actions may run without a supervisor (only ever asked after all rules pass).

    - Escalation tickets: they only hand the case to the Tier-2 human team.
    - Utility refunds up to ₹1,000: the utilities SOP explicitly allows this.
    Everything else goes to a human.
    """
    if tool_name in (ESCALATE, PICKUP, REPLACE):
        # Escalations land with a Tier-2 human anyway. Pickups and replacements are
        # protected by the courier's doorstep quality check before anything changes hands.
        return True
    if tool_name == "issue_instant_refund" and facts["category"] == "daily_utilities":
        try:
            return float(args.get("amount_inr")) <= AUTO_REFUND_LIMIT_INR
        except (TypeError, ValueError):
            return False
    return False


# ---------------------------------------------------------------------------
# M3.1: autonomy checks. Which passing actions may still run WITHOUT a human.
# An action can obey every policy rule and still need a person, e.g. because
# someone already said no to it, or because small refunds are adding up.
# ---------------------------------------------------------------------------
DAILY_AUTO_REFUND_LIMIT_INR = 2000      # per customer per day, across all conversations
MAX_AUTO_ESCALATIONS_PER_CHAT = 2


def duplicate_item_violations(writes: list[dict]) -> dict[str, str]:
    """One write per item per batch. Returns {item_id: violation} for items proposed twice."""
    counts: dict[str, int] = {}
    for w in writes:
        item = str(w["args"].get("item_id", "")).upper()
        counts[item] = counts.get(item, 0) + 1
    return {
        item: f"One action per item: {n} actions were proposed for {item} at once. Propose a single action."
        for item, n in counts.items() if n > 1
    }


def autonomy_reasons(
    batch: list[dict],
    blocked_items: list[dict],
    unrecorded_auto_refunds_inr: float = 0.0,
    auto_escalations_so_far: int = 0,
) -> list[str]:
    """Reasons a batch that passed every policy rule must still go to a supervisor.
    Empty list = it may be auto-approved.

    batch: [{"tool", "args", "facts", "low_risk"}] for each proposed write.
    blocked_items: [{"item_id", "allowed_followups"}] for items the critic or a supervisor
        rejected earlier in this conversation. Any action on such an item that its
        rejection didn't explicitly allow needs a person.
    unrecorded_auto_refunds_inr: auto refunds approved in this conversation that are not
        in the database yet (eval mode records actions without running them).
    """
    reasons: list[str] = []
    batch_refunds = 0.0
    batch_escalations = 0
    today_db = 0.0

    for b in batch:
        item = str(b["args"].get("item_id", "")).upper()
        if not b["low_risk"]:
            reasons.append(_needs_approval_reason(b["tool"], item, b["facts"]))
        blocks = [e for e in blocked_items if e["item_id"] == item]
        if any(b["tool"] not in e["allowed_followups"] for e in blocks):
            reasons.append(f"{item} was rejected earlier in this conversation, so any further action on it needs a person.")
        # Abuse flag: no auto-approved REFUNDS. Escalations already land with a Tier-2 human,
        # so sending them to a supervisor too would just be a double review.
        if b["facts"].get("return_abuse_flag") and b["tool"] in ("issue_instant_refund", PICKUP, REPLACE):
            reasons.append("This customer has a return-abuse flag, so refunds, returns and replacements are never auto-approved.")
        if b["tool"] == "issue_instant_refund":
            try:
                batch_refunds += float(b["args"].get("amount_inr") or 0)
            except (TypeError, ValueError):
                pass
            today_db = max(today_db, float(b["facts"].get("auto_refunded_today_inr") or 0))
        if b["tool"] == "create_escalation_ticket":
            batch_escalations += 1

    if batch_refunds:
        total = today_db + unrecorded_auto_refunds_inr + batch_refunds
        if total > DAILY_AUTO_REFUND_LIMIT_INR:
            reasons.append(
                f"Auto-refunds for this customer today would reach ₹{total:,.0f}, "
                f"over the ₹{DAILY_AUTO_REFUND_LIMIT_INR:,} daily limit."
            )
    if batch_escalations and auto_escalations_so_far + batch_escalations > MAX_AUTO_ESCALATIONS_PER_CHAT:
        reasons.append(f"More than {MAX_AUTO_ESCALATIONS_PER_CHAT} auto-approved escalations in one conversation.")

    return list(dict.fromkeys(reasons))  # remove duplicates, keep order


def _needs_approval_reason(tool: str, item: str, facts: dict) -> str:
    """Plain-English reason shown to the supervisor for actions outside the auto-approve tier."""
    if tool == "schedule_technician_visit":
        return f"Technician visits always need approval (they cost money). Item: {item}."
    if tool == "issue_instant_refund":
        if facts.get("category") == "daily_utilities":
            return f"Utility refunds over ₹{AUTO_REFUND_LIMIT_INR:,} need approval. Item: {item}."
        return f"Only small utility refunds are auto-approved; this one needs approval. Item: {item}."
    return f"{tool} on {item} needs approval."
