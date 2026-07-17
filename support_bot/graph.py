from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Dict, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing import Any, Dict, Literal

from support_bot.agents.analysis_agent import (
    build_analysis_prompt,
    call_analysis_agent,
    parse_analysis_message,
)
from support_bot.agents.response_agent import generate_customer_response
from support_bot.hitl.review_models import HumanReviewResponse
from support_bot.hitl.review_service import HumanReviewService
from support_bot.memory.checkpoints import get_checkpointer
from support_bot.memory.conversation_store import ConversationStore
from support_bot.observability import observe
from support_bot.persistence.audit_repository import AuditRepository
from support_bot.policy.service import get_policy_service
from support_bot.safety.confidence import calculate_confidence
from support_bot.safety.criticality_gate import evaluate_agent_proposal
from support_bot.schemas.action import ActionRequest, ActionResult
from support_bot.schemas.decision import ConfidenceScore
from support_bot.state import SupportState
from support_bot.tools.read_tools import (
    build_facts_from_tool_trace,
    execute_read_tool,
)
from support_bot.tools.write_tools import execute_write_action
from support_bot.schemas.action import ActionResult

_policy_service = get_policy_service()
_review_service = HumanReviewService()
_conversation_store = ConversationStore()
_audit = AuditRepository()


def _reset_cycle() -> Dict[str, Any]:
    return {
        "agent_messages": [],
        "tool_trace": [],
        "analysis": {},
        "analysis_parse_error": None,
        "facts": {},
        "policy_resolution": {},
        "confidence": {},
        "decision": {},
        "action_result": {},
        "clarification_question": None,
        "customer_confirmation_status": None,
        "human_review_id": None,
        "human_review_status": None,
        "human_feedback": None,
        "final_response": "",
        "error": None,
    }


def _prepare_agent_messages(
    conversation_history: list[Dict[str, str]],
    current_user_message: str,
) -> list[Dict[str, Any]]:
    """Build analysis messages with the current message as the primary request.

    Previous conversation is supplied only as background. This prevents the
    agent from silently reusing an old order ID for an unrelated new issue.
    """
    prior_history = list(conversation_history)
    if prior_history and prior_history[-1].get("role") == "user":
        if prior_history[-1].get("content", "").strip() == current_user_message.strip():
            prior_history = prior_history[:-1]

    history_text = "\n".join(
        f"{item.get('role', 'user').upper()}: {item.get('content', '')}"
        for item in prior_history[-12:]
    )

    return [
        {"role": "system", "content": build_analysis_prompt()},
        {
            "role": "user",
            "content": (
                "Analyze the CURRENT customer message as the primary request.\n\n"
                "Context rules:\n"
                "- Use previous conversation only as supporting context.\n"
                "- Do not silently reuse an older order ID for a new issue.\n"
                "- Reuse a previous order ID only when the customer clearly says "
                "same order, previous order, usi order, or confirms a pending "
                "previous-order question.\n"
                "- If the current message needs an order ID but does not provide or "
                "clearly reference one, return order_id as null and include order_id "
                "in missing_fields.\n"
                "- If the current message is a reply to an active clarification or "
                "confirmation, interpret it only within that pending flow.\n\n"
                f"Previous conversation:\n{history_text or '(none)'}\n\n"
                f"CURRENT customer message:\n{current_user_message}"
            ),
        },
    ]


@observe(name="prepare_analysis")
def prepare_analysis_node(state: SupportState) -> SupportState:
    history = state.get("conversation_history", [])
    current_user_message = state.get("current_user_message", "")
    return {
        **_reset_cycle(),
        "agent_messages": _prepare_agent_messages(
            history,
            current_user_message,
        ),
    }


@observe(name="analysis_agent_node")
def analysis_agent_node(state: SupportState) -> SupportState:
    try:
        message = call_analysis_agent(state.get("agent_messages", []))
        return {
            "agent_messages": state.get("agent_messages", []) + [message],
            "tool_trace": state.get("tool_trace", []),
        }
    except Exception as exc:
        fallback = {
            "role": "assistant",
            "content": json.dumps(
                {
                    "detected_language": "unknown",
                    "issue_type": "unknown",
                    "secondary_issue_types": [],
                    "customer_goal": "Model call failed.",
                    "order_id": None,
                    "ticket_id": None,
                    "entities": {},
                    "missing_fields": [],
                    "policy_id": "unknown",
                    "policy_version": "",
                    "policy_rule_id": None,
                    "proposed_action": "request_human_review",
                    "agent_confidence": 0.0,
                    "criticality": "high",
                    "decision_rationale": f"Analysis model failed: {type(exc).__name__}.",
                    "evidence": [],
                    "unsupported_assumptions_to_avoid": [
                        "Do not infer unsupported facts."
                    ],
                }
            ),
        }
        return {
            "agent_messages": state.get("agent_messages", []) + [fallback],
            "tool_trace": state.get("tool_trace", []),
            "error": f"{type(exc).__name__}: {exc}",
        }


def route_after_analysis(state: SupportState) -> Literal["read_tools", "parse_analysis"]:
    messages = state.get("agent_messages", [])
    if messages and messages[-1].get("tool_calls"):
        return "read_tools"
    return "parse_analysis"


@observe(name="read_tools_node")
def read_tools_node(state: SupportState) -> SupportState:
    last = state.get("agent_messages", [])[-1]
    calls = last.get("tool_calls", [])
    new_messages: list[Dict[str, Any]] = []
    trace = list(state.get("tool_trace", []))

    for call in calls:
        name = call["function"]["name"]
        raw_arguments = call["function"].get("arguments", "{}")
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError:
            arguments = {}
        result = execute_read_tool(name, arguments)
        trace.append({"tool_name": name, "arguments": arguments, "result": result})
        new_messages.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False, default=str),
            }
        )

    return {
        "agent_messages": state.get("agent_messages", []) + new_messages,
        "tool_trace": trace,
    }


@observe(name="parse_analysis_node")
def parse_analysis_node(state: SupportState) -> SupportState:
    last = state.get("agent_messages", [])[-1] if state.get("agent_messages") else {}
    parsed = parse_analysis_message(last)
    analysis = parsed.analysis.model_dump()
    return {
        "analysis": analysis,
        "analysis_parse_error": parsed.parse_error,
    }


@observe(name="resolve_policy_node")
def resolve_policy_node(state: SupportState) -> SupportState:
    analysis = state.get("analysis", {})
    facts = build_facts_from_tool_trace(
        state.get("tool_trace", []),
        analysis,
        customer_id=state.get("customer_id"),
    )
    facts["issue_type"] = analysis.get("issue_type", "unknown")

    try:
        resolution = _policy_service.resolve_rule(
            analysis.get("issue_type", "unknown"),
            facts,
        )
    except Exception as exc:
        resolution = _policy_service.resolve_rule("unknown", facts)
        return {
            "facts": facts,
            "policy_resolution": resolution,
            "error": f"Policy resolution failed: {type(exc).__name__}: {exc}",
        }
    return {"facts": facts, "policy_resolution": resolution}


@observe(name="confidence_node")
def confidence_node(state: SupportState) -> SupportState:
    score = calculate_confidence(
        state.get("analysis", {}),
        state.get("facts", {}),
        state.get("policy_resolution", {}),
    )
    return {"confidence": score.model_dump()}


@observe(name="criticality_gate_node")
def criticality_gate_node(state: SupportState) -> SupportState:
    decision = evaluate_agent_proposal(
        state.get("analysis", {}),
        state.get("facts", {}),
        state.get("policy_resolution", {}),
        confidence=ConfidenceScore.model_validate(state.get("confidence", {})),
    )
    return {
        "decision": decision.model_dump(),
        "clarification_question": decision.clarification_question,
    }


def route_after_gate(
    state: SupportState,
) -> Literal[
    "clarification",
    "customer_confirmation",
    "human_review",
    "execute_action",
    "response_agent",
]:
    route = state.get("decision", {}).get("route", "hitl")
    mapping = {
        "clarify": "clarification",
        "customer_confirmation": "customer_confirmation",
        "hitl": "human_review",
        "execute": "execute_action",
        "respond": "response_agent",
    }
    return mapping.get(route, "human_review")  # type: ignore[return-value]


def clarification_node(state: SupportState) -> Command:
    question = (
        state.get("clarification_question")
        or state.get("decision", {}).get("clarification_question")
        or "Could you share the missing information?"
    )

    answer = interrupt(
        {
            "type": "clarification",
            "question": question,
            "missing_fields": state.get("decision", {}).get(
                "missing_fields",
                [],
            ),
            "context_candidate_field": state.get(
                "pending_context_candidate_field"
            ),
            "suggested_order_id": state.get("suggested_order_id"),
            "suggested_ticket_id": state.get("suggested_ticket_id"),
        }
    )

    # Resume input can be either plain text or a control payload.
    if isinstance(answer, dict):
        control_intent = str(
            answer.get("control_intent") or ""
        ).strip()

        answer_text = str(
            answer.get("text") or ""
        ).strip()

        attachments = list(
            answer.get("attachments") or []
        )
    else:
        control_intent = ""
        answer_text = str(answer).strip()
        attachments = []

    history = list(state.get("conversation_history", []))
    history.extend(
        [
            {"role": "assistant", "content": question},
            {"role": "user", "content": answer_text},
        ]
    )

    # User explicitly abandons the current case.
    if control_intent == "cancel_current_case":
        result = ActionResult(
            status="cancelled",
            action_name=str(
                state.get("decision", {}).get("effective_action")
                or "support_case"
            ),
            message=(
                "The customer asked to close the current support case."
            ),
            data={},
            error=None,
        )

        return Command(
            update={
                "conversation_history": history,
                "current_user_message": answer_text,
                "current_user_attachments": [],
                "case_status": "cancelled",
                "action_result": result.model_dump(),

                "pending_missing_fields": [],
                "pending_context_candidate_field": None,
                "suggested_order_id": None,
                "suggested_ticket_id": None,
                "clarification_question": None,
            },
            goto="response_agent",
        )

    # Normal clarification answer.
    return Command(
        update={
            "conversation_history": history,
            "current_user_message": answer_text,
            "current_user_attachments": attachments,
            **_reset_cycle(),
        },
        goto="prepare_analysis",
    )

def _normalize_confirmation(value: Any) -> str:
    if isinstance(value, bool):
        return "confirmed" if value else "declined"

    if isinstance(value, dict):
        value = (
            value.get("answer")
            or value.get("response")
            or value.get("value")
            or ""
        )

    text = str(value or "").strip().lower()
    yes = {
        "yes", "y", "yeah", "yep", "ok", "okay", "haan", "ha", "han",
        "haa", "proceed", "confirm", "kar do", "kardo", "go ahead", "sure",
    }
    no = {
        "no", "n", "nope", "nahi", "nahin", "cancel", "stop",
        "mat karo", "rehne do", "not now",
    }
    if text in yes:
        return "confirmed"
    if text in no:
        return "declined"
    return "invalid"


def _customer_action_label(action: str) -> str:
    labels = {
        "submit_cancellation_request": "raise a cancellation request",
        "create_support_ticket": "raise a specialist support review request",
        "log_delivery_issue": "log this delivery issue for support review",
        "initiate_refund": "send this refund request for review",
        "approve_replacement": "send this replacement request for review",
        "request_human_review": "send this case to a support specialist",
    }
    return labels.get(action, "proceed with this support request")


def _confirmation_question(decision: Dict[str, Any]) -> str:
    action = str(decision.get("effective_action") or "")
    issue_type = str(decision.get("issue_type") or "")
    hitl_required = bool(decision.get("hitl_required"))

    if issue_type == "order_cancellation" and hitl_required:
        return (
            "Aapka order delivery/fulfilment flow mein aa chuka hai, "
            "isliye cancellation direct confirm nahi kar sakte. "
            "Kya main is request ko specialist support review ke liye raise "
            "kar doon? Reply yes/haan or no/nahi."
        )

    return (
        f"Kya main {_customer_action_label(action)}? "
        "Reply yes/haan or no/nahi."
    )


def customer_confirmation_node(state: SupportState) -> Command:
    decision = state.get("decision", {})

    # Always assign the question before interrupt(). LangGraph re-executes the
    # node when resuming, so conditional assignment can cause NameError.
    question = _confirmation_question(decision)

    answer = interrupt(
        {
            "type": "customer_confirmation",
            "question": question,
            "action": decision.get("effective_action"),
            "issue_type": decision.get("issue_type"),
            "order_id": state.get("facts", {}).get("order_id"),
        }
    )

    status = _normalize_confirmation(answer)
    answer_text = (
        str(
            answer.get("answer")
            or answer.get("response")
            or answer.get("value")
            or ""
        ).strip()
        if isinstance(answer, dict)
        else str(answer or "").strip()
    )

    history = list(state.get("conversation_history", []))
    history.extend(
        [
            {"role": "assistant", "content": question},
            {"role": "user", "content": answer_text},
        ]
    )

    if status == "invalid":
        return Command(
            update={
                "customer_confirmation_status": "invalid",
                "conversation_history": history,
            },
            goto="customer_confirmation",
        )

    if status == "declined":
        result = ActionResult(
            status="cancelled",
            action_name=str(decision.get("effective_action") or "unknown"),
            message="The customer declined the proposed action.",
        )
        return Command(
            update={
                "customer_confirmation_status": "declined",
                "conversation_history": history,
                "action_result": result.model_dump(),
            },
            goto="response_agent",
        )

    next_node = {
        "hitl": "human_review",
        "execute": "execute_action",
        "respond": "response_agent",
    }.get(decision.get("next_after_confirmation"), "response_agent")

    return Command(
        update={
            "customer_confirmation_status": "confirmed",
            "conversation_history": history,
        },
        goto=next_node,
    )


def human_review_node(state: SupportState) -> Command:
    decision = state.get("decision", {})
    review = _review_service.create_or_get(
        thread_id=state.get("thread_id", "unknown-thread"),
        case_id=state.get("case_id", "unknown-case"),
        conversation_id=state.get("conversation_id"),
        customer_id=state.get("customer_id"),
        order_id=state.get("facts", {}).get("order_id"),
        issue_type=decision.get("issue_type", "unknown"),
        proposed_action=decision.get("effective_action", "request_human_review"),
        policy_id=decision.get("policy_id", "unknown"),
        policy_version=decision.get("policy_version", ""),
        confidence=float(decision.get("confidence", {}).get("overall", 0.0)),
        criticality=decision.get("criticality", "unknown"),
        reason=decision.get("reason", ""),
        facts=state.get("facts", {}),
    )

    raw_response = interrupt(
        {
            "type": "human_review",
            "review_id": review.review_id,
            "issue_type": review.issue_type,
            "proposed_action": review.proposed_action,
            "order_id": review.order_id,
            "criticality": review.criticality,
            "confidence": review.confidence,
            "reason": review.reason,
            "facts": review.facts,
            "allowed_decisions": ["approve", "reject", "request_info", "edit"],
        }
    )

    try:
        response = HumanReviewResponse.model_validate(raw_response)
    except Exception:
        response = HumanReviewResponse(
            decision="reject",
            note="Invalid human review payload; rejected safely.",
        )
    _review_service.apply_response(review.review_id, response)

    if response.decision == "approve":
        if decision.get("write_action_required"):
            goto = "execute_action"
            action_result: Dict[str, Any] = {}
        else:
            goto = "response_agent"
            action_result = ActionResult(
                status="succeeded",
                action_name=decision.get("effective_action", "human_review"),
                message="Human reviewer approved the proposed resolution.",
                data={"review_id": review.review_id},
            ).model_dump()
        return Command(
            update={
                "human_review_id": review.review_id,
                "human_review_status": "approved",
                "human_feedback": response.note,
                "action_result": action_result,
            },
            goto=goto,
        )

    if response.decision == "reject":
        return Command(
            update={
                "human_review_id": review.review_id,
                "human_review_status": "rejected",
                "human_feedback": response.note,
                "action_result": ActionResult(
                    status="rejected",
                    action_name=decision.get("effective_action", "human_review"),
                    message="Human reviewer rejected the proposed action.",
                    data={"review_id": review.review_id},
                ).model_dump(),
            },
            goto="response_agent",
        )

    if response.decision == "request_info":
        question = response.question_for_customer or response.note or (
            "Please provide the additional information requested by our support reviewer."
        )
        return Command(
            update={
                "human_review_id": review.review_id,
                "human_review_status": "needs_customer_info",
                "human_feedback": response.note,
                "clarification_question": question,
            },
            goto="clarification",
        )

    edited_action = response.edited_action or ""
    resolution = state.get("policy_resolution", {})
    if not _policy_service.action_allowed(edited_action, resolution):
        return Command(
            update={
                "human_review_id": review.review_id,
                "human_review_status": "rejected",
                "human_feedback": "Edited action is outside the matched policy.",
                "action_result": ActionResult(
                    status="rejected",
                    action_name=edited_action or "unknown",
                    message="The edited action was not allowed by policy.",
                    data={"review_id": review.review_id},
                ).model_dump(),
            },
            goto="response_agent",
        )

    amended = dict(decision)
    amended["effective_action"] = edited_action
    amended["write_action_required"] = _policy_service.is_write_action(edited_action)
    amended["route"] = "execute" if amended["write_action_required"] else "respond"
    return Command(
        update={
            "human_review_id": review.review_id,
            "human_review_status": "edited",
            "human_feedback": response.note,
            "decision": amended,
        },
        goto="execute_action" if amended["write_action_required"] else "response_agent",
    )


def _idempotency_key(state: SupportState, action_name: str) -> str:
    raw = "|".join(
        [
            state.get("thread_id", ""),
            state.get("case_id", ""),
            action_name,
            str(state.get("facts", {}).get("order_id") or ""),
            str(state.get("decision", {}).get("policy_version") or ""),
            str(state.get("decision", {}).get("policy_rule_id") or ""),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@observe(name="execute_action_node")
def execute_action_node(state: SupportState) -> SupportState:
    decision = state.get("decision", {})
    action_name = str(decision.get("effective_action"))
    resolution = state.get("policy_resolution", {})
    facts = state.get("facts", {})

    request = ActionRequest(
        action_name=action_name,
        idempotency_key=_idempotency_key(state, action_name),
        thread_id=state.get("thread_id", "unknown-thread"),
        conversation_id=state.get("conversation_id", "unknown-conversation"),
        customer_id=state.get("customer_id") or facts.get("customer_id"),
        order_id=facts.get("order_id"),
        issue_type=decision.get("issue_type", "unknown"),
        policy_id=decision.get("policy_id", "unknown"),
        policy_version=decision.get("policy_version", ""),
        policy_rule_id=decision.get("policy_rule_id"),
        parameters={
            "summary": (
                f"Customer support action '{action_name}' for issue "
                f"'{decision.get('issue_type')}'."
            ),
            "priority": "high" if decision.get("criticality") in {"high", "critical"} else "medium",
            "assigned_queue": "human_review" if state.get("human_review_id") else "general_support",
        },
        preconditions=resolution.get("preconditions", {}),
        human_review_id=state.get("human_review_id"),
    )

    result = execute_write_action(request)
    _audit.log(
        "write_action_executed",
        {"request": request.model_dump(), "result": result.model_dump()},
        thread_id=state.get("thread_id"),
        conversation_id=state.get("conversation_id"),
        customer_id=state.get("customer_id"),
        order_id=facts.get("order_id"),
        policy_id=decision.get("policy_id"),
        policy_version=decision.get("policy_version"),
    )
    return {"action_result": result.model_dump()}


@observe(name="response_agent_node")
def response_agent_node(state: SupportState) -> SupportState:
    response = generate_customer_response(
        state.get("conversation_history", []),
        state.get("analysis", {}),
        state.get("decision", {}),
        state.get("action_result", {}),
    )
    return {"final_response": response}


@observe(name="persist_node")
def persist_node(state: SupportState) -> SupportState:
    conversation_id = state.get("conversation_id", "unknown-conversation")
    response = state.get("final_response", "")
    if response:
        _conversation_store.append_message(conversation_id, "assistant", response)

    analysis = state.get("analysis", {})
    facts = state.get("facts", {})
    _conversation_store.update_context(
        conversation_id,
        customer_id=state.get("customer_id") or facts.get("customer_id"),
        active_order_id=facts.get("order_id"),
        active_ticket_id=facts.get("ticket_id"),
        active_issue_type=analysis.get("issue_type"),
    )
    _audit.log(
        "support_case_completed",
        {
            "analysis": analysis,
            "decision": state.get("decision", {}),
            "action_result": state.get("action_result", {}),
            "final_response": response,
        },
        thread_id=state.get("thread_id"),
        conversation_id=conversation_id,
        customer_id=state.get("customer_id"),
        order_id=facts.get("order_id"),
        policy_id=state.get("decision", {}).get("policy_id"),
        policy_version=state.get("decision", {}).get("policy_version"),
    )
    return {}


def build_graph():
    builder = StateGraph(SupportState)

    builder.add_node("prepare_analysis", prepare_analysis_node)
    builder.add_node("analysis_agent", analysis_agent_node)
    builder.add_node("read_tools", read_tools_node)
    builder.add_node("parse_analysis", parse_analysis_node)
    builder.add_node("resolve_policy", resolve_policy_node)
    builder.add_node("confidence", confidence_node)
    builder.add_node("criticality_gate", criticality_gate_node)
    builder.add_node("clarification", clarification_node)
    builder.add_node("customer_confirmation", customer_confirmation_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("execute_action", execute_action_node)
    builder.add_node("response_agent", response_agent_node)
    builder.add_node("persist", persist_node)

    builder.add_edge(START, "prepare_analysis")
    builder.add_edge("prepare_analysis", "analysis_agent")
    builder.add_conditional_edges(
        "analysis_agent",
        route_after_analysis,
        {"read_tools": "read_tools", "parse_analysis": "parse_analysis"},
    )
    builder.add_edge("read_tools", "analysis_agent")
    builder.add_edge("parse_analysis", "resolve_policy")
    builder.add_edge("resolve_policy", "confidence")
    builder.add_edge("confidence", "criticality_gate")
    builder.add_conditional_edges(
        "criticality_gate",
        route_after_gate,
        {
            "clarification": "clarification",
            "customer_confirmation": "customer_confirmation",
            "human_review": "human_review",
            "execute_action": "execute_action",
            "response_agent": "response_agent",
        },
    )
    builder.add_edge("execute_action", "response_agent")
    builder.add_edge("response_agent", "persist")
    builder.add_edge("persist", END)

    return builder.compile(checkpointer=get_checkpointer())


_GRAPH = None


def get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


def new_case_state(
    *,
    thread_id: str,
    conversation_id: str,
    customer_id: str | None,
    conversation_history: list[Dict[str, str]],
    current_user_message: str,
    current_user_attachments: list[Dict[str, Any]] | None = None,
    suggested_order_id: str | None = None,
    suggested_ticket_id: str | None = None,
) -> SupportState:
    return {
        "thread_id": thread_id,
        "conversation_id": conversation_id,
        "case_id": str(uuid.uuid4()),
        "customer_id": customer_id or "",
        "conversation_history": conversation_history,
        "current_user_message": current_user_message,
        "current_user_attachments": list(current_user_attachments or []),

        "case_context": {},
        "case_status": "active",

        "suggested_order_id": suggested_order_id,
        "suggested_ticket_id": suggested_ticket_id,
        "pending_context_candidate_field": None,
        "context_candidate_field": None,
        "pending_missing_fields": [],

        "clarification_round": 0,
        "clarification_no_progress_count": 0,

        "pending_interrupt": None,
        "awaiting_customer_confirmation": False,

        **_reset_cycle(),
    }