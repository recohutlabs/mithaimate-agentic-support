from __future__ import annotations

from typing import Any, Mapping

from support_bot.schemas.decision import ConfidenceScore


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _entity_score(required_fields: list[str], facts: Mapping[str, Any]) -> tuple[float, list[str]]:
    if not required_fields:
        return 1.0, []
    present = [field for field in required_fields if facts.get(field) not in (None, "", [], {})]
    missing = sorted(set(required_fields) - set(present))
    return len(present) / len(required_fields), missing


def _tool_score(facts: Mapping[str, Any]) -> tuple[float, list[str]]:
    reasons: list[str] = []
    if facts.get("tool_errors"):
        return 0.2, ["One or more factual tools returned an error."]

    issue_type = facts.get("issue_type")
    if issue_type == "ticket_status":
        status = facts.get("ticket_lookup_status")
        if status == "found":
            return 1.0, reasons
        if status == "not_found":
            return 0.6, ["Ticket lookup completed but no matching ticket was found."]
        return 0.3, ["Ticket facts are unavailable."]

    order_id = facts.get("order_id")
    if order_id:
        status = facts.get("order_lookup_status")
        if status == "found":
            return 1.0, reasons
        if status == "not_found":
            return 0.45, ["The supplied order ID was not found."]
        return 0.35, ["Order facts were not verified."]

    return 0.75, ["No order lookup was required for this issue."]


def _policy_score(
    analysis: Mapping[str, Any],
    resolution: Mapping[str, Any],
) -> tuple[float, list[str]]:
    reasons: list[str] = []
    if not resolution:
        return 0.0, ["No policy rule was resolved."]
    if analysis.get("issue_type") == "unknown":
        return 0.55, ["The issue type is unknown and uses a fallback policy."]
    if analysis.get("policy_id") not in (None, "", resolution.get("policy_id")):
        return 0.45, ["The agent policy ID conflicts with the resolved policy."]
    if analysis.get("policy_version") and str(analysis.get("policy_version")) != str(
        resolution.get("policy_version")
    ):
        return 0.55, ["The agent used a different policy version than the current policy store."]
    return 1.0, reasons


def _consistency_score(
    analysis: Mapping[str, Any],
    facts: Mapping[str, Any],
) -> tuple[float, list[str]]:
    reasons: list[str] = []
    score = 1.0

    analyzed_order = analysis.get("order_id")
    factual_order = facts.get("order_data", {}).get("order_id")
    if analyzed_order and factual_order and str(analyzed_order).upper() != str(factual_order).upper():
        score = min(score, 0.2)
        reasons.append("The analyzed order ID conflicts with tool facts.")

    analyzed_ticket = analysis.get("ticket_id")
    factual_ticket = facts.get("ticket", {}).get("ticket_id")
    if analyzed_ticket and factual_ticket and str(analyzed_ticket).upper() != str(factual_ticket).upper():
        score = min(score, 0.2)
        reasons.append("The analyzed ticket ID conflicts with tool facts.")

    retrieved_policy = facts.get("retrieved_policy_id")
    if retrieved_policy and retrieved_policy != analysis.get("issue_type"):
        score = min(score, 0.5)
        reasons.append("The retrieved policy differs from the analyzed issue type.")

    return score, reasons


def calculate_confidence(
    analysis: Mapping[str, Any],
    facts: Mapping[str, Any],
    policy_resolution: Mapping[str, Any],
) -> ConfidenceScore:
    """
    Combine the agent self-score with objective signals.

    The final score is deliberately conservative. It cannot exceed the weakest
    important evidence dimension by more than 0.20.
    """
    reasons: list[str] = []
    intent = _clamp(float(analysis.get("agent_confidence", 0.0)))

    required = list(policy_resolution.get("required_fields", []))
    entity, missing = _entity_score(required, facts)
    if missing:
        reasons.append(f"Missing required fields: {', '.join(missing)}.")

    tool, tool_reasons = _tool_score({**facts, "issue_type": analysis.get("issue_type")})
    reasons.extend(tool_reasons)

    policy, policy_reasons = _policy_score(analysis, policy_resolution)
    reasons.extend(policy_reasons)

    consistency, consistency_reasons = _consistency_score(analysis, facts)
    reasons.extend(consistency_reasons)

    weighted = (
        0.30 * intent
        + 0.20 * entity
        + 0.20 * tool
        + 0.20 * policy
        + 0.10 * consistency
    )
    weakest = min(intent, entity, tool, policy, consistency)
    overall = min(weighted, weakest + 0.20)

    if facts.get("tool_errors"):
        overall = min(overall, 0.50)
    if analysis.get("issue_type") == "unknown":
        overall = min(overall, 0.65)

    return ConfidenceScore(
        intent=round(intent, 4),
        entity=round(entity, 4),
        tool_evidence=round(tool, 4),
        policy_match=round(policy, 4),
        consistency=round(consistency, 4),
        overall=round(_clamp(overall), 4),
        reasons=reasons,
    )
