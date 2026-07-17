from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping

from support_bot.agents.model_client import get_model_client
from support_bot.config import get_settings
from support_bot.observability import observe

RESPONSE_PROMPT = """
You are the customer-facing Response Agent for MithaiMate.

You receive a validated outcome and a minimal set of customer-safe verified
facts. You do not make business decisions. Express only the supplied outcome.

Rules:
- Match the customer's language style: Hindi, English, Hinglish, or mixed.
- Be concise, empathetic, and clear.
- Use only verified_facts and completed_action_result.
- Never mention internal policy names/versions, confidence, tools, agents,
  guardrails, LangGraph, HITL, JSON, traces, or internal IDs other than a
  customer-facing order/ticket/review reference.
- Never treat order_value as a refund amount.
- Never add a monetary amount unless verified_facts explicitly contains
  refund_amount.
- Never claim cancellation, refund, replacement, compensation, or ticket
  creation unless completed_action_result confirms success.
- Do not predict dependent future actions. A future cancellation does not prove
  a refund will start; evidence collection does not prove replacement approval.
- Output the customer-facing response only.
""".strip()

_INTERNAL_MARKERS = (
    "langgraph",
    "hitl",
    "confidence score",
    "policy_id",
    "policy version",
    "tool trace",
    "analysis agent",
    "response agent",
    "criticality gate",
    "wrong item policy",
    "damaged product policy",
    "refund request policy",
    "order cancellation policy",
    "as per our policy",
)
_CURRENCY_PATTERN = re.compile(r"(?:₹|\$|€|£|\b(?:inr|rs\.?))\s*\d", re.IGNORECASE)


def _is_hinglish(language: str) -> bool:
    return language in {"hindi", "hinglish", "mixed"}


def _safe_facts(decision: Mapping[str, Any]) -> Dict[str, Any]:
    facts = dict(decision.get("facts") or {})
    order = dict(facts.get("order_data") or {})
    ticket = dict(facts.get("ticket") or {})
    result: Dict[str, Any] = {
        "order_id": facts.get("order_id") or order.get("order_id"),
        "customer_name": order.get("customer_name"),
        "product": order.get("product"),
        "quantity": order.get("quantity"),
        "order_status": facts.get("order_status") or order.get("order_status"),
        "delivery_eta": facts.get("delivery_eta") or order.get("delivery_eta"),
        "delivery_partner": order.get("delivery_partner"),
        "payment_status": facts.get("payment_status") or order.get("payment_status"),
        "refund_status": facts.get("refund_status"),
        "expected_refund_timeline": facts.get("expected_refund_timeline"),
        "ticket": {
            key: ticket.get(key)
            for key in (
                "ticket_id",
                "status",
                "issue_type",
                "expected_response_time",
                "next_step",
            )
            if ticket.get(key) not in (None, "")
        },
    }
    # Remove empty values and intentionally exclude order_value/raw tool data.
    return {key: value for key, value in result.items() if value not in (None, "", {}, [])}


def _deterministic_fallback(
    decision: Mapping[str, Any],
    action_result: Mapping[str, Any],
    *,
    detected_language: str = "unknown",
) -> str:
    action = str(decision.get("effective_action") or "")
    facts = _safe_facts(decision)
    status = str(action_result.get("status") or "")
    data = action_result.get("data", {}) or {}
    hinglish = _is_hinglish(detected_language)

    if status == "failed":
        return (
            "Sorry, request complete nahi ho paayi aur koi action apply nahi hua. "
            "Please dobara try karein ya support review request raise karein."
            if hinglish
            else "Sorry, the request could not be completed and no action was applied. Please try again or request support review."
        )

    if status in {"succeeded", "already_executed"}:
        if action in {"create_support_ticket", "log_delivery_issue", "approve_replacement"}:
            ticket = data.get("ticket") if isinstance(data, dict) else None
            ticket = ticket or (data if isinstance(data, dict) and data.get("ticket_id") else {})
            ticket_id = ticket.get("ticket_id") if isinstance(ticket, dict) else None
            eta = ticket.get("expected_response_time") if isinstance(ticket, dict) else None
            if hinglish:
                return (
                    "Aapki support request create kar di gayi hai."
                    + (f"\n\nTicket ID: `{ticket_id}`" if ticket_id else "")
                    + (f"\nExpected response: {eta}" if eta else "")
                    + "\n\nSupport team verified details ke basis par next update degi. "
                    "Abhi cancellation, refund, ya replacement ka final outcome confirm nahi hua hai."
                )
            return (
                "Your support request has been created."
                + (f"\n\nTicket ID: `{ticket_id}`" if ticket_id else "")
                + (f"\nExpected response: {eta}" if eta else "")
                + "\n\nThe support team will share the next update after verification. "
                "No cancellation, refund, or replacement outcome is confirmed yet."
            )

        if action == "submit_cancellation_request":
            return (
                "Aapki cancellation request submit kar di gayi hai. Order ko cancelled tabhi maana jayega jab updated status system mein confirm ho."
                if hinglish
                else "Your cancellation request has been submitted. The order is not considered cancelled until the updated status is confirmed in the system."
            )

        if action == "initiate_refund":
            timeline = data.get("timeline") or facts.get("expected_refund_timeline")
            base = (
                "Refund initiation system mein record ho gayi hai."
                if hinglish
                else "Refund initiation has been recorded in the system."
            )
            return base + (f" Expected timeline: {timeline}." if timeline else "")

        return str(action_result.get("message") or "Your request has been completed.")

    if status == "rejected":
        return (
            "Specialist review ke baad requested action approve nahi hui. Koi business-changing action apply nahi hua."
            if hinglish
            else "The requested action was not approved after specialist review. No business-changing action was applied."
        )

    if status == "cancelled":
        return (
            "Theek hai, current request close kar di gayi hai. Koi action nahi liya gaya."
            if hinglish
            else "Okay, the current request has been closed. No action was taken."
        )

    if action == "explain_cancellation_not_available":
        return (
            "Order already delivered hai, isliye cancellation available nahi hai."
            if hinglish
            else "The order is already delivered, so cancellation is not available."
        )

    if action == "explain_order_already_cancelled":
        return (
            "Verified order status ke mutabik order already cancelled hai. Refund status chahiye ho toh order ID ke saath pooch sakte hain."
            if hinglish
            else "The verified order status shows that the order is already cancelled. You can ask for its refund status separately."
        )

    if action == "share_delivery_status_and_eta":
        status_text = facts.get("order_status") or "unavailable"
        eta = facts.get("delivery_eta")
        partner = facts.get("delivery_partner")
        if hinglish:
            return (
                f"Order `{facts.get('order_id', '')}` ka verified status **{status_text}** hai."
                + (f" Expected delivery: {eta}." if eta else "")
                + (f" Delivery partner: {partner}." if partner else "")
            )
        return (
            f"The verified status of order `{facts.get('order_id', '')}` is **{status_text}**."
            + (f" Expected delivery: {eta}." if eta else "")
            + (f" Delivery partner: {partner}." if partner else "")
        )

    if action == "share_confirmed_refund_status":
        refund_status = facts.get("refund_status") or "unavailable"
        timeline = facts.get("expected_refund_timeline")
        if hinglish:
            return (
                f"Order `{facts.get('order_id', '')}` ka verified refund status **{refund_status}** hai."
                + (f" Expected timeline: {timeline}." if timeline else "")
            )
        return (
            f"The verified refund status for order `{facts.get('order_id', '')}` is **{refund_status}**."
            + (f" Expected timeline: {timeline}." if timeline else "")
        )

    if action == "share_ticket_status":
        ticket = facts.get("ticket") or {}
        if not ticket:
            return "I could not find that ticket. Please recheck the ticket ID."
        return f"Ticket `{ticket.get('ticket_id')}` is currently **{ticket.get('status')}**." + (
            f" Expected response: {ticket.get('expected_response_time')}."
            if ticket.get("expected_response_time")
            else ""
        )

    if action == "explain_refund_verification_needed":
        return (
            "Available records mein confirmed refund status nahi mila. Payment/refund verification ke liye specialist review chahiye."
            if hinglish
            else "No confirmed refund status is available in the current records. Specialist payment/refund verification is required."
        )

    if decision.get("route") == "hitl":
        return (
            "Yeh request specialist review ke liye bheji gayi hai."
            if hinglish
            else "This request has been sent for specialist review."
        )

    return str(decision.get("response_guidance") or "Your request has been reviewed.")


def _response_is_safe(
    text: str,
    *,
    safe_facts: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> bool:
    lowered = (text or "").lower()
    if any(marker in lowered for marker in _INTERNAL_MARKERS):
        return False
    if "refund_amount" not in safe_facts and _CURRENCY_PATTERN.search(text or ""):
        return False

    action = str(decision.get("effective_action") or "")
    if any(
        phrase in lowered
        for phrase in (
            "refund will be initiated",
            "refund process will start",
            "refund process bhi start",
            "refund automatically",
        )
    ) and action not in {"share_confirmed_refund_status", "initiate_refund"}:
        return False
    if any(
        phrase in lowered
        for phrase in (
            "order cancelled successfully",
            "order has been cancelled",
            "cancel ho gaya",
            "cancellation approved",
        )
    ) and action not in {"explain_order_already_cancelled"}:
        return False
    if (
        any(
            phrase in lowered
            for phrase in (
                "replacement will be",
                "replacement offer karenge",
                "replacement approved",
            )
        )
        and action != "approve_replacement"
    ):
        return False
    return True


@observe(name="response_agent")
def generate_customer_response(
    conversation_history: List[Dict[str, str]],
    analysis: Mapping[str, Any],
    decision: Mapping[str, Any],
    action_result: Mapping[str, Any],
) -> str:
    settings = get_settings()
    detected_language = str(analysis.get("detected_language", "unknown"))

    # State-changing and reviewer outcomes always use deterministic templates.
    if action_result.get("status") in {
        "succeeded",
        "already_executed",
        "rejected",
        "cancelled",
        "failed",
    }:
        return _deterministic_fallback(
            decision,
            action_result,
            detected_language=detected_language,
        )

    safe_facts = _safe_facts(decision)
    payload = {
        "recent_customer_context": conversation_history[-6:],
        "detected_language": detected_language,
        "approved_outcome": {
            "route": decision.get("route"),
            "effective_action": decision.get("effective_action"),
            "response_guidance": decision.get("response_guidance"),
        },
        "verified_facts": safe_facts,
        "completed_action_result": {},
    }
    fallback = _deterministic_fallback(
        decision,
        action_result,
        detected_language=detected_language,
    )
    try:
        response = get_model_client().chat.completions.create(
            model=settings.model,
            messages=[
                {"role": "system", "content": RESPONSE_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                },
            ],
            temperature=0.15,
            max_tokens=550,
            reasoning_effort="none",
            name="response_agent",
            metadata={"app": settings.app_name, "node": "response_agent"},
        )
        text = response.choices[0].message.content or ""
        return (
            text
            if text
            and _response_is_safe(
                text,
                safe_facts=safe_facts,
                decision=decision,
            )
            else fallback
        )
    except Exception:
        return fallback
