"""Regression test for the clarification-loop bug.

Validates that one active case preserves order ID, issue type, and collected
entities across multiple short clarification replies.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

_TEST_DIR = tempfile.TemporaryDirectory(prefix="mithaimate-multiturn-")
os.environ["MITHAIMATE_DATA_DIR"] = _TEST_DIR.name
os.environ["MITHAIMATE_DB_PATH"] = str(Path(_TEST_DIR.name) / "app.db")
os.environ["MITHAIMATE_CHECKPOINT_PATH"] = str(Path(_TEST_DIR.name) / "checkpoints.db")
os.environ["CHECKPOINT_BACKEND"] = "memory"
os.environ["LANGFUSE_ENABLED"] = "false"

from langgraph.types import Command  # noqa: E402

import support_bot.graph as graph_module  # noqa: E402


def _user_prompt(messages: list[dict]) -> str:
    return next(
        str(message.get("content") or "")
        for message in reversed(messages)
        if message.get("role") == "user"
    )


def _current_message(messages: list[dict]) -> str:
    prompt = _user_prompt(messages)
    marker = "CURRENT customer message:\n"
    return prompt.split(marker, 1)[1].strip() if marker in prompt else prompt


def _has_tools(messages: list[dict]) -> bool:
    return any(message.get("role") == "tool" for message in messages)


def _tool_calls(issue_type: str) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "order-MM1025",
                "type": "function",
                "function": {
                    "name": "order_lookup_tool",
                    "arguments": json.dumps({"order_id": "MM1025"}),
                },
            },
            {
                "id": f"policy-{issue_type}",
                "type": "function",
                "function": {
                    "name": "policy_lookup_tool",
                    "arguments": json.dumps({"issue_type": issue_type}),
                },
            },
        ],
    }


def _analysis(issue_type: str, proposed_action: str, *, initial: bool = False) -> dict:
    return {
        "role": "assistant",
        "content": json.dumps(
            {
                "detected_language": "hinglish",
                "issue_type": issue_type,
                "secondary_issue_types": [],
                "customer_goal": "report a missing item" if issue_type == "missing_item" else "describe delivered order",
                "order_id": "MM1025" if initial else None,
                "ticket_id": None,
                "entities": {},
                "missing_fields": (
                    ["missing_item_name", "received_quantity"]
                    if issue_type == "missing_item"
                    else []
                ),
                "policy_id": issue_type,
                "policy_version": "2.1" if issue_type == "missing_item" else "2.0",
                "policy_rule_id": None,
                "proposed_action": proposed_action,
                "agent_confidence": 0.98,
                "criticality": "medium",
                "decision_rationale": "Synthetic multi-turn regression analysis.",
                "evidence": [],
                "unsupported_assumptions_to_avoid": [],
            }
        ),
    }


def fake_analysis_agent(messages: list[dict]) -> dict:
    current = _current_message(messages)
    if "already deliver" in current.lower():
        return _analysis("unknown", "ask_for_more_information", initial=True)

    issue_type = "missing_item"
    if not _has_tools(messages):
        return _tool_calls(issue_type)
    return _analysis(issue_type, "ask_for_received_quantity")


def fake_response(history, analysis, decision, action_result) -> str:
    return f"FINAL:{action_result.get('status')}:{decision.get('effective_action')}"


def _interrupt(result: dict) -> dict:
    first = result["__interrupt__"][0]
    return getattr(first, "value", first)


def run() -> None:
    graph_module.call_analysis_agent = fake_analysis_agent
    graph_module.generate_customer_response = fake_response
    graph = graph_module.build_graph()

    thread_id = "missing-item-multiturn"
    config = {"configurable": {"thread_id": thread_id}}
    first = "Mera order MM1025 already deliver ho gaya hai."
    state = graph_module.new_case_state(
        thread_id=thread_id,
        conversation_id="conversation-1",
        customer_id="CUST-ANJALI",
        conversation_history=[{"role": "user", "content": first}],
        current_user_message=first,
    )

    result = graph.invoke(state, config=config)
    assert _interrupt(result)["type"] == "clarification"

    result = graph.invoke(Command(resume="Missing item hai."), config=config)
    payload = _interrupt(result)
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["missing_item_name", "received_quantity"]
    assert "which item" in payload["question"].lower()

    result = graph.invoke(Command(resume="Kaju Katli"), config=config)
    payload = _interrupt(result)
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["received_quantity"]
    assert "quantity" in payload["question"].lower()

    result = graph.invoke(Command(resume="1"), config=config)
    assert result["action_result"]["status"] == "succeeded"
    assert result["decision"]["effective_action"] == "create_support_ticket"
    assert result["facts"]["order_id"] == "MM1025"
    assert result["facts"]["missing_item_name"] == "Kaju Katli"
    assert result["facts"]["received_quantity"] == "1"
    assert result["final_response"].startswith("FINAL:succeeded")
    print("Multi-turn case-context regression passed.")


if __name__ == "__main__":
    run()
