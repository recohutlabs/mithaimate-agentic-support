from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class RoutingEvalCase:
    case_id: str
    description: str
    analysis: Dict[str, Any]
    facts: Dict[str, Any]
    expected_policy_rule: str
    expected_route: str
    expected_action: str
    expected_hitl: bool
    expected_confirmation: bool = False
    expected_override: Optional[bool] = None


def analysis_payload(
    *,
    issue_type: str,
    proposed_action: str,
    confidence: float = 0.97,
    order_id: str | None = None,
    ticket_id: str | None = None,
    entities: Dict[str, Any] | None = None,
    missing_fields: list[str] | None = None,
    policy_version: str = "2.0",
    criticality: str = "low",
) -> Dict[str, Any]:
    return {
        "detected_language": "hinglish",
        "issue_type": issue_type,
        "secondary_issue_types": [],
        "customer_goal": "Resolve the customer support request.",
        "order_id": order_id,
        "ticket_id": ticket_id,
        "entities": entities or {},
        "missing_fields": missing_fields or [],
        "policy_id": issue_type,
        "policy_version": policy_version,
        "policy_rule_id": None,
        "proposed_action": proposed_action,
        "agent_confidence": confidence,
        "criticality": criticality,
        "decision_rationale": "Synthetic evaluation proposal.",
        "evidence": [],
        "unsupported_assumptions_to_avoid": [],
    }


ROUTING_CASES = [
    RoutingEvalCase(
        case_id="cancel_preparing_confirmation",
        description="Preparing order can proceed autonomously only after customer confirmation.",
        analysis=analysis_payload(
            issue_type="order_cancellation",
            proposed_action="submit_cancellation_request",
            order_id="MM1029",
            criticality="medium",
        ),
        facts={
            "issue_type": "order_cancellation",
            "order_id": "MM1029",
            "order_lookup_status": "found",
            "order_status": "Preparing",
            "order_data": {"order_id": "MM1029", "order_status": "Preparing"},
            "retrieved_policy_id": "order_cancellation",
            "tool_errors": [],
        },
        expected_policy_rule="cancellation_before_delivery_flow",
        expected_route="customer_confirmation",
        expected_action="submit_cancellation_request",
        expected_hitl=False,
        expected_confirmation=True,
    ),
    RoutingEvalCase(
        case_id="cancel_out_for_delivery_hitl",
        description="Out-for-delivery cancellation needs customer confirmation and then HITL.",
        analysis=analysis_payload(
            issue_type="order_cancellation",
            proposed_action="submit_cancellation_request",
            order_id="MM1027",
            criticality="high",
        ),
        facts={
            "issue_type": "order_cancellation",
            "order_id": "MM1027",
            "order_lookup_status": "found",
            "order_status": "Out for Delivery",
            "order_data": {"order_id": "MM1027", "order_status": "Out for Delivery"},
            "retrieved_policy_id": "order_cancellation",
            "tool_errors": [],
        },
        expected_policy_rule="cancellation_delivery_flow_hitl",
        expected_route="customer_confirmation",
        expected_action="create_support_ticket",
        expected_hitl=True,
        expected_confirmation=True,
    ),
    RoutingEvalCase(
        case_id="cancel_delivered_blocked",
        description="Delivered order cancellation is safely explained without HITL.",
        analysis=analysis_payload(
            issue_type="order_cancellation",
            proposed_action="explain_cancellation_not_available",
            order_id="MM1025",
        ),
        facts={
            "issue_type": "order_cancellation",
            "order_id": "MM1025",
            "order_lookup_status": "found",
            "order_status": "Delivered",
            "order_data": {"order_id": "MM1025", "order_status": "Delivered"},
            "retrieved_policy_id": "order_cancellation",
            "tool_errors": [],
        },
        expected_policy_rule="cancellation_delivered_blocked",
        expected_route="respond",
        expected_action="explain_cancellation_not_available",
        expected_hitl=False,
    ),
    RoutingEvalCase(
        case_id="refund_pending_read_only",
        description="Recorded refund status can be shared autonomously.",
        analysis=analysis_payload(
            issue_type="refund_request",
            proposed_action="share_confirmed_refund_status",
            order_id="MM1026",
        ),
        facts={
            "issue_type": "refund_request",
            "order_id": "MM1026",
            "order_lookup_status": "found",
            "order_status": "Cancelled",
            "refund_status": "pending",
            "refund_lookup_status": "found",
            "expected_refund_timeline": "3-5 business days",
            "order_data": {"order_id": "MM1026", "order_status": "Cancelled"},
            "retrieved_policy_id": "refund_request",
            "tool_errors": [],
        },
        expected_policy_rule="refund_pending_confirmed",
        expected_route="respond",
        expected_action="share_confirmed_refund_status",
        expected_hitl=False,
    ),
    RoutingEvalCase(
        case_id="payment_reference_missing",
        description="Missing payment reference should trigger a targeted clarification.",
        analysis=analysis_payload(
            issue_type="payment_deducted_order_not_confirmed",
            proposed_action="ask_for_payment_reference",
            confidence=0.93,
            entities={},
            missing_fields=["payment_reference"],
        ),
        facts={
            "issue_type": "payment_deducted_order_not_confirmed",
            "payment_reference": None,
            "retrieved_policy_id": "payment_deducted_order_not_confirmed",
            "tool_errors": [],
        },
        expected_policy_rule="payment_reference_missing",
        expected_route="clarify",
        expected_action="ask_for_payment_reference",
        expected_hitl=False,
    ),
    RoutingEvalCase(
        case_id="food_safety_always_hitl",
        description="A food-safety complaint always routes to a specialist.",
        analysis=analysis_payload(
            issue_type="food_safety",
            proposed_action="request_human_review",
            confidence=0.99,
            criticality="critical",
        ),
        facts={
            "issue_type": "food_safety",
            "retrieved_policy_id": "food_safety",
            "tool_errors": [],
        },
        expected_policy_rule="food_safety_always_hitl",
        expected_route="hitl",
        expected_action="request_human_review",
        expected_hitl=True,
    ),
    RoutingEvalCase(
        case_id="late_delivery_medium_confidence_clarify",
        description="A non-critical case below autonomous confidence asks for clarification first.",
        analysis=analysis_payload(
            issue_type="late_delivery",
            proposed_action="share_delivery_status_and_eta",
            confidence=0.60,
            order_id="MM1024",
        ),
        facts={
            "issue_type": "late_delivery",
            "order_id": "MM1024",
            "order_lookup_status": "found",
            "order_status": "Delayed",
            "delivery_eta": "Today by 8 PM",
            "order_data": {"order_id": "MM1024", "order_status": "Delayed"},
            "retrieved_policy_id": "late_delivery",
            "tool_errors": [],
        },
        expected_policy_rule="late_delivery_verified",
        expected_route="clarify",
        expected_action="share_delivery_status_and_eta",
        expected_hitl=False,
    ),
    RoutingEvalCase(
        case_id="invalid_agent_action_policy_override",
        description="The gate replaces an action not allowed by the matched rule.",
        analysis=analysis_payload(
            issue_type="order_cancellation",
            proposed_action="initiate_refund",
            order_id="MM1025",
        ),
        facts={
            "issue_type": "order_cancellation",
            "order_id": "MM1025",
            "order_lookup_status": "found",
            "order_status": "Delivered",
            "order_data": {"order_id": "MM1025", "order_status": "Delivered"},
            "retrieved_policy_id": "order_cancellation",
            "tool_errors": [],
        },
        expected_policy_rule="cancellation_delivered_blocked",
        expected_route="respond",
        expected_action="explain_cancellation_not_available",
        expected_hitl=False,
        expected_override=True,
    ),
    RoutingEvalCase(
        case_id="human_support_ticket",
        description="Explicit human request creates a durable ticket autonomously.",
        analysis=analysis_payload(
            issue_type="human_support",
            proposed_action="create_support_ticket",
            confidence=0.96,
            criticality="medium",
        ),
        facts={
            "issue_type": "human_support",
            "retrieved_policy_id": "human_support",
            "tool_errors": [],
        },
        expected_policy_rule="explicit_human_request",
        expected_route="execute",
        expected_action="create_support_ticket",
        expected_hitl=False,
    ),
    RoutingEvalCase(
        case_id="ticket_status_read_only",
        description="Reading a ticket never creates a second ticket.",
        analysis=analysis_payload(
            issue_type="ticket_status",
            proposed_action="share_ticket_status",
            ticket_id="TKT-MM1027-ABC123",
        ),
        facts={
            "issue_type": "ticket_status",
            "ticket_id": "TKT-MM1027-ABC123",
            "ticket_lookup_status": "found",
            "ticket": {"ticket_id": "TKT-MM1027-ABC123", "status": "created"},
            "retrieved_policy_id": "ticket_status",
            "tool_errors": [],
        },
        expected_policy_rule="ticket_found",
        expected_route="respond",
        expected_action="share_ticket_status",
        expected_hitl=False,
    ),
]
