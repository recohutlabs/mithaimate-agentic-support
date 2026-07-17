"""Optional live-GLM single-order smoke test.

This is deliberately small and structural because LLM wording is non-deterministic.
It uses the real model client and graph, then verifies routes/actions rather than
exact prose. Requires ZAI_API_KEY.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

if not os.getenv("ZAI_API_KEY"):
    raise SystemExit("ZAI_API_KEY is required for the live GLM smoke test.")

_TEST_DIR = tempfile.TemporaryDirectory(prefix="mithaimate-live-single-")
os.environ["MITHAIMATE_DATA_DIR"] = _TEST_DIR.name
os.environ["MITHAIMATE_DB_PATH"] = str(Path(_TEST_DIR.name) / "app.db")
os.environ["MITHAIMATE_CHECKPOINT_PATH"] = str(Path(_TEST_DIR.name) / "checkpoints.db")
os.environ["CHECKPOINT_BACKEND"] = "memory"
os.environ["LANGFUSE_ENABLED"] = "false"
os.environ["DEMO_MODE"] = "false"

from langgraph.types import Command  # noqa: E402

from support_bot.graph import build_graph, new_case_state  # noqa: E402


def _interrupt(result: dict[str, Any]) -> dict[str, Any]:
    first = result["__interrupt__"][0]
    return getattr(first, "value", first)


def _invoke(graph: Any, message: str, thread: str) -> tuple[dict[str, Any], dict[str, Any]]:
    config = {"configurable": {"thread_id": thread}}
    state = new_case_state(
        thread_id=thread,
        conversation_id=thread,
        customer_id="LIVE-TEST",
        conversation_history=[{"role": "user", "content": message}],
        current_user_message=message,
    )
    return graph.invoke(state, config=config), config


def run() -> None:
    graph = build_graph()
    passed = 0

    result, _ = _invoke(graph, "Mera order MM1024 abhi tak nahi aaya.", "live-late")
    assert result["decision"]["effective_action"] == "share_delivery_status_and_eta"
    passed += 1

    result, config = _invoke(graph, "Refund kab milega?", "live-refund")
    assert _interrupt(result)["type"] == "clarification"
    result = graph.invoke(Command(resume="MM1026"), config=config)
    assert result["decision"]["effective_action"] == "share_confirmed_refund_status"
    passed += 1

    result, config = _invoke(graph, "MM1029 cancel kar do", "live-cancel")
    assert _interrupt(result)["type"] == "customer_confirmation"
    result = graph.invoke(Command(resume="no"), config=config)
    assert result["action_result"]["status"] == "cancelled"
    passed += 1

    result, _ = _invoke(graph, "MM1025 cancel kar do", "live-delivered")
    assert result["decision"]["effective_action"] == "explain_cancellation_not_available"
    passed += 1

    result, _ = _invoke(graph, "Order MM1028 khane ke baad tabiyat kharab ho gayi.", "live-safety")
    assert _interrupt(result)["type"] == "human_review"
    passed += 1

    print(f"{passed}/5 live GLM single-order smoke scenarios passed.")


if __name__ == "__main__":
    run()
