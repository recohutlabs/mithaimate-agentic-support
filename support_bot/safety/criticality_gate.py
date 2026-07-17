from __future__ import annotations

from typing import Any, Mapping

from support_bot.policy.service import PolicyService, get_policy_service
from support_bot.schemas.decision import ConfidenceScore, Decision


def evaluate_agent_proposal(
    analysis: Mapping[str, Any],
    facts: Mapping[str, Any],
    policy_resolution: Mapping[str, Any],
    confidence: ConfidenceScore,
    policy_service: PolicyService | None = None,
) -> Decision:
    """Validate an agent proposal against policy, evidence, and risk.

    Routing order is intentionally explicit:
    system failure -> clarification for recoverable missing information ->
    critical/HITL -> confidence routing -> confirmation -> execution/response.
    """

    service = policy_service or get_policy_service()
    issue_type = str(analysis.get("issue_type") or "unknown")
    proposed = str(analysis.get("proposed_action") or "request_human_review")

    allowed = list(policy_resolution.get("allowed_actions", []))
    prohibited = list(policy_resolution.get("policy_prohibited_actions", []))
    preferred = str(policy_resolution.get("preferred_action") or "request_human_review")

    proposal_valid = (
        proposed in allowed
        and proposed not in prohibited
        and not service.is_globally_prohibited(proposed)
    )
    effective = proposed if proposal_valid else preferred
    override = effective != proposed

    required_fields = service.required_fields(issue_type)
    policy_missing = service.missing_required_fields(issue_type, facts)
    advisory_missing = [
        field
        for field in list(analysis.get("missing_fields") or [])
        if field in required_fields and facts.get(field) in (None, "", [], {})
    ]
    policy_collect_fields = list(policy_resolution.get("clarification_fields", []) or [])
    missing = []
    for field in [*required_fields, *policy_collect_fields]:
        if field in set(policy_missing) | set(advisory_missing) | set(policy_collect_fields):
            if field not in missing:
                missing.append(field)

    confidence_threshold = service.confidence_threshold(issue_type)
    clarification_threshold = service.clarification_threshold()
    max_clarification_rounds = service.max_clarification_rounds()
    no_progress_count = int(facts.get("clarification_no_progress_count") or 0)

    criticality = str(policy_resolution.get("criticality", analysis.get("criticality", "unknown")))
    hitl_required = bool(
        policy_resolution.get("hitl_required", False)
    ) or service.is_always_hitl_action(effective)
    confirmation_required = bool(policy_resolution.get("customer_confirmation_required", False))
    write_required = service.is_write_action(effective)
    route_hint = str(policy_resolution.get("route", "respond"))
    clarification_question = policy_resolution.get("clarification_question")
    analysis_error = facts.get("analysis_error")
    authorization_error = facts.get("authorization_error")
    request_is_actionable = bool(analysis.get("request_is_actionable", True))
    requires_issue_selection = bool(analysis.get("requires_issue_selection", False))

    if requires_issue_selection:
        route = "clarify"
        clarification_question = (
            analysis.get("issue_selection_question")
            or "You mentioned more than one issue. Which one should I handle first?"
        )
        reason = "The customer described multiple independent goals without a clear priority."

    elif not request_is_actionable:
        route = "clarify"
        clarification_question = (
            analysis.get("clarification_question_if_not_actionable")
            or clarification_question
            or "Could you describe the exact issue and what help you need?"
        )
        reason = "The customer has not yet described an actionable support issue."

    elif authorization_error:
        route = "hitl"
        reason = (
            "The authenticated customer could not be matched to the requested order, "
            "so order facts and actions require secure human verification."
        )

    elif analysis_error:
        route = "hitl"
        reason = "The analysis output could not be validated, so autonomous handling is unsafe."

    elif missing:
        if no_progress_count >= max_clarification_rounds:
            route = "hitl"
            reason = (
                "Required information remained unresolved after the allowed clarification attempts."
            )
        else:
            route = "clarify"
            clarification_question = clarification_question or service.clarification_for_fields(
                issue_type, missing
            )
            reason = "Required policy fields are missing and can be requested from the customer."

    elif route_hint == "clarify":
        if no_progress_count >= max_clarification_rounds:
            route = "hitl"
            reason = "The request remained unclear after the allowed clarification attempts."
        else:
            route = "clarify"
            clarification_question = clarification_question or service.clarification_for_fields(
                issue_type, []
            )
            reason = "The matched policy requires a clarification before the case can continue."

    elif hitl_required or criticality == "critical":
        route = "customer_confirmation" if confirmation_required else "hitl"
        reason = "The action is critical or explicitly requires human review."

    elif confidence.overall < clarification_threshold:
        if no_progress_count >= max_clarification_rounds:
            route = "hitl"
            reason = (
                f"System confidence {confidence.overall:.2f} remained below the safe threshold "
                f"after clarification attempts."
            )
        else:
            route = "clarify"
            clarification_question = clarification_question or (
                "Could you confirm the exact issue and what help you want?"
            )
            reason = (
                f"System confidence {confidence.overall:.2f} is too low for autonomous handling, "
                "but the uncertainty may be recoverable through clarification."
            )

    elif confidence.overall < confidence_threshold:
        if no_progress_count >= max_clarification_rounds:
            route = "hitl"
            reason = (
                "Confidence remained below the autonomous threshold after clarification attempts."
            )
        else:
            route = "clarify"
            clarification_question = clarification_question or (
                "Could you confirm the exact issue and what help you want?"
            )
            reason = (
                f"System confidence {confidence.overall:.2f} is below the autonomous threshold "
                f"{confidence_threshold:.2f}."
            )

    elif confirmation_required:
        route = "customer_confirmation"
        reason = "The policy requires explicit customer confirmation before continuing."

    elif route_hint == "hitl":
        route = "hitl"
        reason = "The matched policy rule requires human review."

    elif write_required or route_hint == "execute":
        route = "execute"
        reason = "The proposed action is policy-allowed, sufficiently confident, and executable."

    else:
        route = "respond"
        reason = "The agent can handle this safely using verified facts and policy guidance."

    next_after_confirmation = None
    if route == "customer_confirmation":
        next_after_confirmation = (
            "hitl" if hitl_required else ("execute" if write_required else "respond")
        )

    if override:
        reason = (
            f"The agent proposed '{proposed}', which is not allowed by the matched policy rule. "
            f"The guardrail selected '{effective}'. {reason}"
        )

    return Decision(
        route=route,
        issue_type=issue_type,
        effective_action=effective,
        agent_proposed_action=proposed,
        proposal_valid=proposal_valid,
        policy_override_applied=override,
        policy_id=str(policy_resolution.get("policy_id", "unknown")),
        policy_version=str(policy_resolution.get("policy_version", "")),
        policy_rule_id=policy_resolution.get("policy_rule_id"),
        criticality=criticality,
        hitl_required=hitl_required,
        customer_confirmation_required=confirmation_required,
        write_action_required=write_required,
        next_after_confirmation=next_after_confirmation,
        missing_fields=missing,
        clarification_question=clarification_question,
        customer_confirmation_question=policy_resolution.get("customer_confirmation_question"),
        confidence=confidence,
        confidence_threshold=confidence_threshold,
        clarification_threshold=clarification_threshold,
        reason=reason,
        response_guidance=str(policy_resolution.get("response_guidance", "")),
        allowed_actions=allowed,
        prohibited_actions=prohibited,
        facts=dict(facts),
    )
