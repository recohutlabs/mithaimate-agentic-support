"""Dialogue-control and pending-slot safety regressions."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

os.environ["LANGFUSE_ENABLED"] = "false"
os.environ.setdefault("ZAI_API_KEY", "test-key")

import support_bot.agents.dialogue_control as control_module  # noqa: E402
from support_bot.agents.dialogue_router import (  # noqa: E402
    structurally_answers_pending,
)


class _FakeCompletions:
    def create(self, **kwargs):
        payload = json.loads(kwargs["messages"][-1]["content"])
        text = str(payload.get("current_message") or "").lower()
        pending = payload.get("pending_interrupt_type")
        if text in {"rehne do", "leave it", "forget it"}:
            intent = "cancel_current_case"
        elif text in {"yes", "haan"} and pending in {"customer_confirmation", "clarification"}:
            intent = "confirm_yes"
        elif text in {"no", "nahi"} and pending:
            intent = "confirm_no"
        elif "refund" in text and pending:
            intent = "switch_topic"
        elif pending:
            intent = "answer_pending_question"
        else:
            intent = "start_new_case"
        content = json.dumps(
            {
                "intent": intent,
                "confidence": 0.97,
                "reason": "Scripted semantic classifier result.",
                "normalized_text": text,
            }
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


class _FakeClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=_FakeCompletions())


def run() -> None:
    original = control_module.get_model_client
    control_module.get_model_client = lambda: _FakeClient()
    try:
        for text in ("rehne do", "leave it", "forget it"):
            result = control_module.classify_dialogue_control(
                text,
                pending_type="clarification",
                pending_question="Please upload a photo.",
            )
            assert result.intent == "cancel_current_case"

        assert control_module.classify_dialogue_control(
            "haan", pending_type="customer_confirmation", pending_question="Proceed?"
        ).intent == "confirm_yes"
        assert control_module.classify_dialogue_control(
            "nahi", pending_type="customer_confirmation", pending_question="Proceed?"
        ).intent == "confirm_no"
        assert control_module.classify_dialogue_control(
            "Refund ka issue hai", pending_type="clarification", pending_question="Upload photo"
        ).intent == "switch_topic"
        assert control_module.classify_dialogue_control(
            "Kaju Katli", pending_type="clarification", pending_question="Which item?"
        ).intent == "answer_pending_question"
    finally:
        control_module.get_model_client = original

    # Strongly typed fallback validation; natural-language cancellation must not
    # be stored as a slot when the semantic classifier is unavailable.
    assert structurally_answers_pending(
        "MM1025", pending_fields=["order_id"], attachments=[]
    )
    assert structurally_answers_pending(
        "1 kg", pending_fields=["received_quantity"], attachments=[]
    )
    assert structurally_answers_pending(
        "attached",
        pending_fields=["damage_evidence"],
        attachments=[{"name": "damage.jpg", "mime": "image/jpeg"}],
    )
    assert not structurally_answers_pending(
        "leave it", pending_fields=["missing_item_name"], attachments=[]
    )
    assert not structurally_answers_pending(
        "photo sent", pending_fields=["damage_evidence"], attachments=[]
    )

    # Invalid/unavailable classifier fails closed.
    control_module.get_model_client = lambda: (_ for _ in ()).throw(RuntimeError("offline"))
    try:
        result = control_module.classify_dialogue_control(
            "leave it", pending_type="clarification", pending_question="Which item?"
        )
        assert result.intent == "unknown" and result.confidence == 0.0
    finally:
        control_module.get_model_client = original

    print("Dialogue-control and pending-slot safety regressions passed.")


if __name__ == "__main__":
    run()
