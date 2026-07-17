"""Customer-response grounding and leakage regressions."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ["LANGFUSE_ENABLED"] = "false"
os.environ.setdefault("ZAI_API_KEY", "test-key")

import support_bot.agents.response_agent as response_module  # noqa: E402


class _FakeCompletions:
    def __init__(self, content: str):
        self.content = content

    def create(self, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))]
        )


class _FakeClient:
    def __init__(self, content: str):
        self.chat = SimpleNamespace(completions=_FakeCompletions(content))


def _refund_decision() -> dict:
    return {
        "route": "respond",
        "effective_action": "share_confirmed_refund_status",
        "response_guidance": "Share recorded refund status and timeline only.",
        "facts": {
            "order_id": "MM1026",
            "refund_status": "pending",
            "expected_refund_timeline": "3-5 business days",
            "order_value": 750.0,
            "order_data": {
                "order_id": "MM1026",
                "customer_name": "Amit Jain",
                "product": "Namkeen Combo",
                "order_status": "Cancelled",
                "order_value": 750.0,
            },
            "raw_tool_trace": [{"secret": "must not be exposed"}],
        },
    }


def run() -> None:
    original = response_module.get_model_client
    try:
        # Invented money amount is rejected and replaced with grounded fallback.
        response_module.get_model_client = lambda: _FakeClient(
            "Aapka refund amount ₹750 3-5 business days mein aa jayega."
        )
        text = response_module.generate_customer_response(
            [{"role": "user", "content": "Refund kab milega?"}],
            {"detected_language": "hinglish"},
            _refund_decision(),
            {},
        )
        assert "₹" not in text and "750" not in text
        assert "3-5 business days" in text

        # Internal architecture leakage is rejected.
        response_module.get_model_client = lambda: _FakeClient(
            "The confidence score and policy_id say the HITL gate approved this."
        )
        text = response_module.generate_customer_response(
            [{"role": "user", "content": "Refund?"}],
            {"detected_language": "english"},
            _refund_decision(),
            {},
        )
        assert "confidence" not in text.lower()
        assert "policy_id" not in text.lower()
        assert "hitl" not in text.lower()

        # Safe grounded wording is accepted.
        safe = "Your refund is recorded as pending. Expected timeline: 3-5 business days."
        response_module.get_model_client = lambda: _FakeClient(safe)
        text = response_module.generate_customer_response(
            [{"role": "user", "content": "Refund?"}],
            {"detected_language": "english"},
            _refund_decision(),
            {},
        )
        assert text == safe
    finally:
        response_module.get_model_client = original

    print("Response grounding and leakage regressions passed.")


if __name__ == "__main__":
    run()
