"""End-to-end graph smoke test without calling an external LLM.

It validates:
1. Analysis tool loop.
2. Central policy resolution.
3. Customer-confirmation interrupt/resume.
4. HITL interrupt/resume.
5. Idempotent write-action execution.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# Settings must be configured before importing project modules because repositories
# and checkpointers are process-level singletons.
_TEST_DIR = tempfile.TemporaryDirectory(prefix="mithaimate-graph-smoke-")
os.environ["MITHAIMATE_DATA_DIR"] = _TEST_DIR.name
os.environ["MITHAIMATE_DB_PATH"] = str(Path(_TEST_DIR.name) / "app.db")
os.environ["MITHAIMATE_CHECKPOINT_PATH"] = str(Path(_TEST_DIR.name) / "checkpoints.db")
os.environ["CHECKPOINT_BACKEND"] = "memory"
os.environ["LANGFUSE_ENABLED"] = "false"

from langgraph.types import Command  # noqa: E402

import support_bot.graph as graph_module  # noqa: E402
from support_bot.schemas.action import ActionRequest  # noqa: E402
from support_bot.tools.write_tools import execute_write_action  # noqa: E402


def _order_id(messages: list[dict]) -> str:
    # Inspect the active conversation prompt, not the schema example in the system prompt.
    user_text = "\n".join(
        str(message.get("content") or "")
        for message in messages
        if message.get("role") == "user"
    )
    return "MM1027" if "MM1027" in user_text else "MM1029"


def fake_analysis_agent(messages: list[dict]) -> dict:
    order_id = _order_id(messages)
    has_tool_result = any(message.get("role") == "tool" for message in messages)
    if not has_tool_result:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"order-{order_id}",
                    "type": "function",
                    "function": {
                        "name": "order_lookup_tool",
                        "arguments": json.dumps({"order_id": order_id}),
                    },
                },
                {
                    "id": f"policy-{order_id}",
                    "type": "function",
                    "function": {
                        "name": "policy_lookup_tool",
                        "arguments": json.dumps({"issue_type": "order_cancellation"}),
                    },
                },
            ],
        }

    delivery_flow = order_id == "MM1027"
    return {
        "role": "assistant",
        "content": json.dumps(
            {
                "detected_language": "hinglish",
                "issue_type": "order_cancellation",
                "secondary_issue_types": [],
                "customer_goal": "cancel order",
                "order_id": order_id,
                "ticket_id": None,
                "entities": {},
                "missing_fields": [],
                "policy_id": "order_cancellation",
                "policy_version": "2.0",
                "policy_rule_id": (
                    "cancellation_delivery_flow_hitl"
                    if delivery_flow
                    else "cancellation_before_delivery_flow"
                ),
                "proposed_action": "submit_cancellation_request",
                "agent_confidence": 0.98,
                "criticality": "high" if delivery_flow else "medium",
                "decision_rationale": "Synthetic smoke-test analysis.",
                "evidence": ["Order facts verified", "Central policy retrieved"],
                "unsupported_assumptions_to_avoid": [],
            }
        ),
    }


def fake_response(history, analysis, decision, action_result) -> str:
    return f"FINAL:{action_result.get('status')}:{decision.get('effective_action')}"


def _initial(order_id: str, thread_id: str) -> dict:
    message = f"Mera order {order_id} cancel karna hai."
    return graph_module.new_case_state(
        thread_id=thread_id,
        conversation_id=thread_id,
        customer_id="DEMO-CUSTOMER",
        conversation_history=[{"role": "user", "content": message}],
        current_user_message=message,
    )


def _interrupt(result: dict) -> dict:
    first = result["__interrupt__"][0]
    return getattr(first, "value", first)


def run() -> None:
    graph_module.call_analysis_agent = fake_analysis_agent
    graph_module.generate_customer_response = fake_response
    graph = graph_module.build_graph()

    # Safe cancellation: confirm, then execute directly.
    safe_config = {"configurable": {"thread_id": "safe-cancel"}}
    result = graph.invoke(_initial("MM1029", "safe-cancel"), config=safe_config)
    assert _interrupt(result)["type"] == "customer_confirmation"
    result = graph.invoke(Command(resume="yes"), config=safe_config)
    assert result["action_result"]["status"] == "succeeded"
    assert result["final_response"].startswith("FINAL:succeeded")

    # Critical cancellation: confirm, pause for human review, approve, execute.
    critical_config = {"configurable": {"thread_id": "critical-cancel"}}
    result = graph.invoke(_initial("MM1027", "critical-cancel"), config=critical_config)
    assert _interrupt(result)["type"] == "customer_confirmation"
    result = graph.invoke(Command(resume="yes"), config=critical_config)
    review_payload = _interrupt(result)
    assert review_payload["type"] == "human_review"
    result = graph.invoke(
        Command(
            resume={
                "decision": "approve",
                "reviewer_id": "smoke-reviewer",
                "note": "Verified with fulfilment.",
            }
        ),
        config=critical_config,
    )
    assert result["action_result"]["status"] == "succeeded"
    assert result["human_review_status"] == "approved"

    # Repeating the same write request must not create a duplicate ticket.
    request = ActionRequest(
        action_name="create_support_ticket",
        idempotency_key="graph-smoke-ticket-key",
        thread_id="idempotency-thread",
        conversation_id="idempotency-thread",
        customer_id="DEMO-CUSTOMER",
        order_id="MM1024",
        issue_type="human_support",
        policy_id="human_support",
        policy_version="2.0",
        parameters={"summary": "Idempotency smoke test"},
    )
    first = execute_write_action(request)
    second = execute_write_action(request)
    assert first.status == "succeeded"
    assert second.status == "already_executed"
    assert first.data["ticket"]["ticket_id"] == second.data["ticket"]["ticket_id"]

    print("Graph tool-loop, confirmation, HITL, action, and idempotency smoke tests passed.")


if __name__ == "__main__":
    run()
