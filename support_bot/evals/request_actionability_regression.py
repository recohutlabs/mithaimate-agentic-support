"""Regression for fact-only messages that must clarify instead of hitting HITL."""

from __future__ import annotations

from support_bot.policy.service import get_policy_service
from support_bot.safety.criticality_gate import evaluate_agent_proposal
from support_bot.schemas.decision import ConfidenceScore


def run() -> None:
    service = get_policy_service()
    facts = {
        "order_id": "MM1025",
        "order_lookup_status": "found",
        "order_status": "Delivered",
    }
    # Simulate an over-eager model that guessed a supported issue even though the
    # customer only stated a fact. The actionability field forces clarification.
    analysis = {
        "issue_type": "late_delivery",
        "proposed_action": "share_delivery_status_and_eta",
        "request_is_actionable": False,
        "clarification_question_if_not_actionable": (
            "What issue did you face with the delivered order?"
        ),
        "missing_fields": [],
        "criticality": "low",
    }
    resolution = service.resolve_rule("late_delivery", facts)
    score = ConfidenceScore(
        intent=0.98,
        entity=1.0,
        tool_evidence=1.0,
        policy_match=1.0,
        consistency=1.0,
        overall=0.98,
        reasons=[],
    )
    decision = evaluate_agent_proposal(analysis, facts, resolution, score, service)
    assert decision.route == "clarify"
    assert "what issue" in str(decision.clarification_question).lower()
    assert (
        decision.hitl_required is True
    )  # policy fallback may be HITL, but clarification wins first

    multi_issue_analysis = {
        "issue_type": "refund_request",
        "secondary_issue_types": ["late_delivery"],
        "proposed_action": "share_confirmed_refund_status",
        "request_is_actionable": True,
        "requires_issue_selection": True,
        "issue_selection_question": (
            "You mentioned both delivery and refund. Which issue should I handle first?"
        ),
        "missing_fields": [],
        "criticality": "medium",
    }
    multi_issue_resolution = service.resolve_rule(
        "refund_request",
        {
            "order_id": "MM1026",
            "order_lookup_status": "found",
            "order_status": "Cancelled",
            "refund_status": "pending",
        },
    )
    multi_issue_decision = evaluate_agent_proposal(
        multi_issue_analysis,
        {
            "order_id": "MM1026",
            "order_lookup_status": "found",
            "order_status": "Cancelled",
            "refund_status": "pending",
        },
        multi_issue_resolution,
        score,
        service,
    )
    assert multi_issue_decision.route == "clarify"
    assert "which issue" in str(multi_issue_decision.clarification_question).lower()

    print("Request-actionability and multi-intent regressions passed.")


if __name__ == "__main__":
    run()
