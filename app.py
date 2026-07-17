from __future__ import annotations

import asyncio
import uuid
from typing import Any, Dict, Optional, Tuple

import chainlit as cl
from langgraph.types import Command

from support_bot.agents.dialogue_control import classify_dialogue_control
from support_bot.agents.dialogue_router import (
    meta_clarification_for_pending,
    structurally_answers_pending,
)
from support_bot.config import get_settings
from support_bot.graph import get_graph, new_case_state
from support_bot.hitl.review_service import HumanReviewService
from support_bot.memory.conversation_store import ConversationStore
from support_bot.memory.context_resolver import extract_order_ids
from support_bot.observability import flush_langfuse, trace_attributes

settings = get_settings()
graph = get_graph()
conversation_store = ConversationStore()
review_service = HumanReviewService()

WELCOME = """
# MithaiMate Agentic Support 👋

I can help with delivery, cancellation, refund status, damaged/wrong/missing
items, payment issues, ticket status, and human escalation.

Normal high-confidence cases are handled autonomously. Critical or uncertain
cases are paused for specialist review.
""".strip()


@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Out-for-delivery cancellation",
            message="Bhai mera order MM1027 cancel kar do. Ab mujhe order nahi chahiye.",
        ),
        cl.Starter(
            label="Preparing-order cancellation",
            message="Mera order MM1029 cancel karna hai.",
        ),
        cl.Starter(
            label="Refund status",
            message="Mera order MM1026 cancel ho gaya tha. Refund kab milega?",
        ),
        cl.Starter(
            label="Missing item",
            message="Mere order MM1025 mein item missing hai.",
        ),
    ]


def _session_user_id() -> Optional[str]:
    user = cl.user_session.get("user")
    return getattr(user, "identifier", None) if user else None


def _is_authorized_reviewer() -> bool:
    if not settings.enable_in_chat_review_commands:
        return False
    user_id = _session_user_id()
    return bool(user_id and user_id in set(settings.reviewer_ids))


def _attachment_descriptors(message: cl.Message) -> list[Dict[str, Any]]:
    """Return factual metadata for files/images uploaded with the message."""
    result: list[Dict[str, Any]] = []

    for element in list(getattr(message, "elements", None) or []):
        path = getattr(element, "path", None)
        url = getattr(element, "url", None)
        mime = (
            getattr(element, "mime", None)
            or getattr(element, "mime_type", None)
            or getattr(element, "content_type", None)
        )
        element_type = type(element).__name__

        # Some Chainlit image/file elements do not expose `mime`.
        # Preserve enough structural metadata for the graph to recognize
        # that a real attachment was uploaded.
        if not mime and element_type.lower() == "image":
            mime = "image/unknown"

        result.append(
            {
                "name": getattr(element, "name", None),
                "mime": mime,
                "size": getattr(element, "size", None),
                "type": element_type,
                "path": str(path) if path else None,
                "url": str(url) if url else None,
            }
        )

    return result


def _interrupt_value(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    return value if isinstance(value, dict) else {"type": "unknown", "value": value}


async def _checkpoint_interrupt(thread_id: str) -> Optional[Dict[str, Any]]:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}

    def load() -> Optional[Dict[str, Any]]:
        snapshot = graph.get_state(config)
        for task in getattr(snapshot, "tasks", ()) or ():
            for item in getattr(task, "interrupts", ()) or ():
                value = getattr(item, "value", item)
                if isinstance(value, dict):
                    return value
        return None

    return await asyncio.to_thread(load)


def _new_case_thread_id(conversation_id: str) -> str:
    return f"{conversation_id}-case-{uuid.uuid4().hex[:10]}"


def _open_review_threads() -> Dict[str, str]:
    return dict(cl.user_session.get("open_review_threads") or {})


def _set_open_review(review_id: str, thread_id: str) -> None:
    reviews = _open_review_threads()
    reviews[review_id] = thread_id
    cl.user_session.set("open_review_threads", reviews)


def _remove_open_review(review_id: str) -> None:
    reviews = _open_review_threads()
    reviews.pop(review_id, None)
    cl.user_session.set("open_review_threads", reviews)


def _parse_review_command(text: str) -> Optional[Tuple[Optional[str], Dict[str, Any]]]:
    stripped = text.strip()
    if not stripped.lower().startswith("/review"):
        return None
    parts = stripped.split()
    if len(parts) < 2:
        return None

    review_id: Optional[str] = None
    index = 1
    if parts[index].upper().startswith("REV-"):
        review_id = parts[index].upper()
        index += 1
    if len(parts) <= index:
        return None

    decision = parts[index].lower()
    rest = " ".join(parts[index + 1 :]).strip()
    if decision == "approve":
        payload = {"decision": "approve", "reviewer_id": _session_user_id(), "note": rest}
    elif decision == "reject":
        payload = {"decision": "reject", "reviewer_id": _session_user_id(), "note": rest}
    elif decision in {"request_info", "info"}:
        payload = {
            "decision": "request_info",
            "reviewer_id": _session_user_id(),
            "question_for_customer": rest or "Please share the missing details.",
        }
    elif decision == "edit":
        payload = {
            "decision": "edit",
            "reviewer_id": _session_user_id(),
            "edited_action": rest,
            "note": "Action edited by an authorized reviewer.",
        }
    else:
        return None
    return review_id, payload


async def _invoke_graph(
    input_value: Dict[str, Any] | Command,
    *,
    thread_id: str,
) -> Dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}

    def run() -> Dict[str, Any]:
        with trace_attributes(
            session_id=thread_id,
            user_id=_session_user_id(),
            metadata={"app": settings.app_name},
        ):
            return graph.invoke(input_value, config=config)

    try:
        return await asyncio.to_thread(run)
    finally:
        flush_langfuse()


async def _render_result(result: Dict[str, Any], *, thread_id: str) -> None:
    payload = _interrupt_value(result)
    conversation_id = cl.user_session.get("conversation_id")

    if payload:
        kind = payload.get("type")
        question = payload.get("question")

        if kind in {"clarification", "customer_confirmation"}:
            pending = {"thread_id": thread_id, "payload": payload}
            cl.user_session.set("pending_case_interrupt", pending)
            conversation_store.set_active_case(
                conversation_id,
                thread_id=thread_id,
                pending_type=str(kind),
                pending_payload=payload,
            )
            content = str(question or "Please provide the requested information.")
            conversation_store.append_message(
                conversation_id,
                "assistant",
                content,
                {"interrupt_type": kind, "thread_id": thread_id},
            )
            await cl.Message(content=content).send()
            return

        if kind == "human_review":
            review_id = str(payload.get("review_id") or "")
            if review_id:
                _set_open_review(review_id, thread_id)
            current_context = conversation_store.get_context(conversation_id)
            if current_context.get("active_case_thread_id") == thread_id:
                cl.user_session.set("pending_case_interrupt", None)
                conversation_store.clear_active_case(conversation_id)

            message = (
                "Aapki request specialist review ke liye bhej di gayi hai.\n\n"
                f"**Review reference:** `{review_id}`\n\n"
                "Verified outcome review complete hone ke baad share kiya jayega."
            )
            if (
                settings.demo_reviewer_mode
                and settings.show_reviewer_commands_in_chat
                and _is_authorized_reviewer()
            ):
                message += (
                    "\n\n**Internal reviewer commands**\n"
                    f"- `/review {review_id} approve optional note`\n"
                    f"- `/review {review_id} reject reason`\n"
                    f"- `/review {review_id} request_info question`\n"
                    f"- `/review {review_id} edit allowed_action_name`"
                )
            conversation_store.append_message(
                conversation_id,
                "assistant",
                message,
                {"interrupt_type": "human_review", "review_id": review_id, "thread_id": thread_id},
            )
            await cl.Message(content=message).send()
            return

        pending = {"thread_id": thread_id, "payload": payload}
        cl.user_session.set("pending_case_interrupt", pending)
        conversation_store.set_active_case(
            conversation_id,
            thread_id=thread_id,
            pending_type=str(kind or "unknown"),
            pending_payload=payload,
        )
        await cl.Message(content="The support workflow is waiting for additional input.").send()
        return

    pending = cl.user_session.get("pending_case_interrupt")
    if pending and pending.get("thread_id") == thread_id:
        cl.user_session.set("pending_case_interrupt", None)
    if cl.user_session.get("active_case_thread_id") == thread_id:
        cl.user_session.set("active_case_thread_id", None)

    current_context = conversation_store.get_context(conversation_id)
    if current_context.get("active_case_thread_id") == thread_id:
        conversation_store.clear_active_case(conversation_id)

    final_response = result.get("final_response")
    if final_response:
        await cl.Message(content=final_response).send()

    if settings.demo_mode and result.get("decision"):
        decision = result["decision"]
        action_result = result.get("action_result") or {}
        score = decision.get("confidence", {}).get("overall")
        action_status = action_result.get("status")
        action_name = action_result.get("action_name") or decision.get("effective_action")

        if action_status in {"succeeded", "failed", "cancelled", "blocked", "rejected"}:
            content = (
                f"**Demo outcome:** `{action_status}` · "
                f"action `{action_name}` · "
                f"initial route `{decision.get('route')}` · "
                f"confidence `{score}` · rule `{decision.get('policy_rule_id')}`"
            )
        else:
            content = (
                f"**Demo decision:** `{decision.get('route')}` · "
                f"action `{decision.get('effective_action')}` · "
                f"confidence `{score}` · rule `{decision.get('policy_rule_id')}`"
            )
        await cl.Message(content=content).send()


async def _resume_case(thread_id: str, resume_value: Any) -> None:
    status = cl.Message(content="⏳ Resuming the support workflow...")
    await status.send()
    try:
        result = await _invoke_graph(Command(resume=resume_value), thread_id=thread_id)
        status.content = "✅ Workflow resumed."
        await status.update()
        await _render_result(result, thread_id=thread_id)
    except Exception as exc:
        status.content = "⚠️ The workflow could not resume."
        await status.update()
        await cl.Message(content=f"`{type(exc).__name__}: {exc}`").send()


async def _start_new_case(user_text: str, attachments: list[Dict[str, Any]]) -> None:
    conversation_id = cl.user_session.get("conversation_id")
    prior_context = conversation_store.get_context(conversation_id)
    thread_id = _new_case_thread_id(conversation_id)
    cl.user_session.set("active_case_thread_id", thread_id)
    conversation_store.set_active_case(conversation_id, thread_id=thread_id)

    conversation_store.append_message(
        conversation_id,
        "user",
        user_text or "[attachment uploaded]",
        {"attachments": attachments},
    )
    history = conversation_store.get_messages(conversation_id)
    initial_state = new_case_state(
        thread_id=thread_id,
        conversation_id=conversation_id,
        customer_id=_session_user_id(),
        conversation_history=history,
        current_user_message=user_text,
        current_user_attachments=attachments,
        suggested_order_id=prior_context.get("active_order_id"),
        suggested_ticket_id=prior_context.get("active_ticket_id"),
    )

    status = cl.Message(content="🔎 Analyzing the complaint, policy, and verified facts...")
    await status.send()
    try:
        result = await _invoke_graph(initial_state, thread_id=thread_id)
        status.content = "✅ Analysis complete."
        await status.update()
        await _render_result(result, thread_id=thread_id)
    except Exception as exc:
        conversation_store.clear_active_case(conversation_id)
        status.content = "⚠️ I could not complete the support workflow."
        await status.update()
        await cl.Message(content=f"`{type(exc).__name__}: {exc}`").send()


@cl.on_chat_start
async def on_chat_start() -> None:
    session_id = cl.user_session.get("id") or str(uuid.uuid4())
    conversation_id = f"mithaimate-{session_id}"
    cl.user_session.set("conversation_id", conversation_id)
    cl.user_session.set("active_case_thread_id", None)
    cl.user_session.set("pending_case_interrupt", None)
    cl.user_session.set("open_review_threads", {})
    cl.user_session.set("suspended_case_interrupts", [])
    conversation_store.ensure_conversation(conversation_id, _session_user_id())
    await cl.Message(content=WELCOME).send()


@cl.on_chat_resume
async def on_chat_resume(thread: Any) -> None:
    resumed_id = thread.get("id") if isinstance(thread, dict) else getattr(thread, "id", None)
    conversation_id = (
        cl.user_session.get("conversation_id") or f"mithaimate-{resumed_id or uuid.uuid4()}"
    )
    cl.user_session.set("conversation_id", conversation_id)
    conversation_store.ensure_conversation(conversation_id, _session_user_id())

    context = conversation_store.get_context(conversation_id)
    active_thread = context.get("active_case_thread_id")
    pending = None
    if active_thread:
        pending_payload = context.get("pending_interrupt") or await _checkpoint_interrupt(
            active_thread
        )
        if pending_payload:
            pending = {"thread_id": active_thread, "payload": pending_payload}
    cl.user_session.set("pending_case_interrupt", pending)
    cl.user_session.set("active_case_thread_id", active_thread)

    open_reviews = {
        review.review_id: review.thread_id
        for review in review_service.list_for_conversation(conversation_id, status="pending")
    }
    cl.user_session.set("open_review_threads", open_reviews)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    user_text = (message.content or "").strip()
    attachments = _attachment_descriptors(message)
    if not user_text and not attachments:
        await cl.Message(
            content="Please type your support request or upload the requested file."
        ).send()
        return

    parsed_review = _parse_review_command(user_text)
    if parsed_review:
        if not _is_authorized_reviewer():
            await cl.Message(
                content="This reviewer command is not available in the customer chat."
            ).send()
            return
        requested_review_id, review_payload = parsed_review
        open_reviews = _open_review_threads()
        review_id = requested_review_id
        if not review_id and len(open_reviews) == 1:
            review_id = next(iter(open_reviews))
        if not review_id:
            await cl.Message(content="Please include the review ID.").send()
            return
        thread_id = open_reviews.get(review_id)
        if not thread_id:
            review = review_service.get(review_id)
            thread_id = review.thread_id if review else None
        if not thread_id:
            await cl.Message(content=f"Review `{review_id}` was not found.").send()
            return
        await _resume_case(thread_id, review_payload)
        review = review_service.get(review_id)
        if review and review.status != "pending":
            _remove_open_review(review_id)
        return

    pending = cl.user_session.get("pending_case_interrupt")
    if pending:
        thread_id = str(pending.get("thread_id") or "")
        payload = pending.get("payload") or {}
        kind = str(payload.get("type") or "")

        # Reject stale or malformed pending state instead of resuming a closed case.
        if not thread_id or not kind:
            cl.user_session.set("pending_case_interrupt", None)
            cl.user_session.set("active_case_thread_id", None)
            conversation_store.clear_active_case(cl.user_session.get("conversation_id"))
            pending = None

    if pending:
        thread_id = str(pending.get("thread_id") or "")
        payload = pending.get("payload") or {}
        kind = str(payload.get("type") or "")
        history = conversation_store.get_messages(cl.user_session.get("conversation_id"), limit=8)

        explicit_order_ids = extract_order_ids(user_text)
        explicit_context_override = bool(
            kind == "clarification"
            and payload.get("context_candidate_field") == "order_id"
            and explicit_order_ids
        )

        if explicit_context_override:
            conversation_store.append_message(
                cl.user_session.get("conversation_id"),
                "user",
                user_text or "[attachment uploaded]",
                {
                    "resume_for": kind,
                    "thread_id": thread_id,
                    "attachments": attachments,
                    "explicit_identifier_override": True,
                },
            )
            await _resume_case(
                thread_id,
                {
                    "control_intent": "answer_pending_question",
                    "text": user_text,
                    "attachments": attachments,
                    "control_confidence": 1.0,
                    "explicit_order_id": explicit_order_ids[0],
                },
            )
            return

        # A real uploaded file/image directly answers evidence-collection
        # clarifications. Do not send an attachment-only reply through the
        # dialogue-control LLM, because an empty text value can be classified
        # as unknown and the graph may ask for the same photo again.
        pending_fields = set(payload.get("missing_fields") or [])
        evidence_fields = {
            "damage_evidence",
            "wrong_item_evidence",
            "product_photo",
            "package_photo",
            "received_item_photo",
        }
        attachment_answers_pending = bool(attachments) and bool(
            pending_fields.intersection(evidence_fields)
        )

        if kind == "clarification" and attachment_answers_pending:
            conversation_store.append_message(
                cl.user_session.get("conversation_id"),
                "user",
                user_text or "[attachment uploaded]",
                {
                    "resume_for": kind,
                    "thread_id": thread_id,
                    "attachments": attachments,
                    "attachment_evidence_answer": True,
                },
            )
            await _resume_case(
                thread_id,
                {
                    "control_intent": "answer_pending_question",
                    "text": user_text or "attachment uploaded",
                    "attachments": attachments,
                    "control_confidence": 1.0,
                },
            )
            return

        control = await asyncio.to_thread(
            classify_dialogue_control,
            user_text,
            pending_type=kind,
            pending_question=str(payload.get("question") or ""),
            recent_history=history,
        )

        # Semantic control is required before applying free text to state. When
        # the classifier is uncertain, accept only strongly typed slot values;
        # otherwise ask a meta-clarification instead of corrupting the case.
        if control.intent == "unknown" or control.confidence < settings.dialogue_control_threshold:
            if kind == "clarification" and structurally_answers_pending(
                user_text,
                pending_fields=list(payload.get("missing_fields") or []),
                attachments=attachments,
            ):
                control = control.model_copy(
                    update={
                        "intent": "answer_pending_question",
                        "confidence": 1.0,
                        "reason": "The response structurally matches the pending field schema.",
                    }
                )
            else:
                await cl.Message(
                    content=meta_clarification_for_pending(
                        kind,
                        str(payload.get("question") or "the pending question"),
                    )
                ).send()
                return

        if (
            kind == "clarification"
            and control.intent == "confirm_yes"
            and not payload.get("context_candidate_field")
        ):
            await cl.Message(
                content=meta_clarification_for_pending(
                    kind,
                    str(payload.get("question") or "the pending question"),
                )
            ).send()
            return
        if (
            kind == "clarification"
            and control.intent
            not in {
                "answer_pending_question",
                "confirm_no",
                "cancel_current_case",
                "start_new_case",
                "switch_topic",
            }
            and not (control.intent == "confirm_yes" and payload.get("context_candidate_field"))
        ):
            await cl.Message(
                content=meta_clarification_for_pending(
                    kind,
                    str(payload.get("question") or "the pending question"),
                )
            ).send()
            return
        if kind == "customer_confirmation" and control.intent not in {
            "confirm_yes",
            "confirm_no",
            "cancel_current_case",
            "start_new_case",
            "switch_topic",
        }:
            await cl.Message(
                content=meta_clarification_for_pending(
                    kind,
                    str(payload.get("question") or "the pending confirmation"),
                )
            ).send()
            return

        if control.intent in {"start_new_case", "switch_topic"}:
            suspended = list(cl.user_session.get("suspended_case_interrupts") or [])
            suspended.append(pending)
            cl.user_session.set("suspended_case_interrupts", suspended)
            cl.user_session.set("pending_case_interrupt", None)
            conversation_store.clear_active_case(cl.user_session.get("conversation_id"))
            await _start_new_case(user_text, attachments)
            return

        conversation_store.append_message(
            cl.user_session.get("conversation_id"),
            "user",
            user_text or "[attachment uploaded]",
            {"resume_for": kind, "thread_id": thread_id, "attachments": attachments},
        )
        resume_value = {
            "control_intent": control.intent,
            "text": user_text,
            "attachments": attachments,
            "control_confidence": control.confidence,
        }
        await _resume_case(thread_id, resume_value)
        return

    await _start_new_case(user_text, attachments)