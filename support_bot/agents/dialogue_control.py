from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from support_bot.agents.model_client import get_model_client
from support_bot.config import get_settings
from support_bot.observability import observe
from support_bot.schemas.dialogue import DialogueControlDecision

_CONTROL_PROMPT = """
You are a dialogue-control classifier for a customer-support application.
Classify only what the current message does to the conversation flow. Do not
solve the support issue and do not infer business policy.

Allowed intents:
- answer_pending_question: answers the clarification currently being asked.
- confirm_yes: clearly accepts/proceeds with a pending confirmation.
- confirm_no: clearly declines a pending confirmation.
- cancel_current_case: asks to stop, abandon, drop, or forget the active case.
- start_new_case: starts an independent support request when no active case is being answered.
- switch_topic: introduces a different support issue while another case is awaiting an answer.
- continue_current_case: continues the same case without directly answering a specific slot.
- unknown: intent cannot be determined confidently.

Use semantic meaning across languages such as English, Hindi, and Hinglish. Do
not depend on exact keywords. Consider the pending interrupt type and question.
Return only valid JSON with: intent, confidence, reason, normalized_text.
""".strip()


def _fallback(pending_type: str | None, text: str) -> DialogueControlDecision:
    """Fail closed when semantic dialogue control is unavailable.

    Passing an unknown message directly into a pending slot can corrupt case
    state (for example, storing "leave it" as an item name). The caller must
    either validate the answer structurally or ask a short meta-clarification.
    """

    return DialogueControlDecision(
        intent="unknown",
        confidence=0.0,
        reason=(
            "Dialogue-control model was unavailable or returned invalid output; "
            "the message must not be applied to workflow state automatically."
        ),
        normalized_text=text.strip(),
    )


def _parse(content: str) -> DialogueControlDecision:
    cleaned = (content or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "", 1).replace("```", "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("No JSON object in dialogue-control output.")
    return DialogueControlDecision.model_validate(json.loads(cleaned[start : end + 1]))

def _detect_explicit_control_command(
    text: str,
) -> DialogueControlDecision | None:
    normalized = " ".join((text or "").strip().lower().split())

    stop_commands = {
        "stop",
        "stop it",
        "leave it",
        "leave this",
        "forget it",
        "drop it",
        "never mind",
        "nevermind",
        "cancel this",
        "cancel this request",
        "close this",
        "close the case",
        "rehne do",
        "rehne dijiye",
        "chhodo",
        "chhod do",
        "chod do",
        "bas rehne do",
    }

    if normalized in stop_commands:
        return DialogueControlDecision(
            intent="cancel_current_case",
            confidence=1.0,
            reason="Customer explicitly asked to stop the active support case.",
            normalized_text=normalized,
        )

    return None

@observe(name="dialogue_control")
@observe(name="dialogue_control")
def classify_dialogue_control(
    text: str,
    *,
    pending_type: str | None = None,
    pending_question: str | None = None,
    recent_history: Sequence[Mapping[str, Any]] | None = None,
) -> DialogueControlDecision:
    explicit_command = _detect_explicit_control_command(text)

    if explicit_command is not None:
        return explicit_command

    settings = get_settings()
    payload = {
        "current_message": text,
        "pending_interrupt_type": pending_type,
        "pending_question": pending_question,
        "recent_conversation": list(recent_history or [])[-6:],
    }
    try:
        response = get_model_client().chat.completions.create(
            model=settings.model,
            messages=[
                {"role": "system", "content": _CONTROL_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False, default=str),
                },
            ],
            temperature=0.0,
            max_tokens=220,
            reasoning_effort="none",
            name="dialogue_control",
            metadata={"app": settings.app_name, "node": "dialogue_control"},
        )
        return _parse(response.choices[0].message.content or "")
    except Exception:
        return _fallback(pending_type, text)
