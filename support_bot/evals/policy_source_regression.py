"""Regression proving that business behavior changes from policies.yaml only."""

from __future__ import annotations

import tempfile
from pathlib import Path

import yaml

from support_bot.policy.service import PolicyService
from support_bot.safety.criticality_gate import evaluate_agent_proposal
from support_bot.schemas.decision import ConfidenceScore


def _score() -> ConfidenceScore:
    return ConfidenceScore(
        intent=0.99,
        entity=1.0,
        tool_evidence=1.0,
        policy_match=1.0,
        consistency=1.0,
        overall=0.99,
        reasons=[],
    )


def run() -> None:
    source = Path(__file__).resolve().parents[1] / "policy" / "policies.yaml"
    store = yaml.safe_load(source.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="mithaimate-policy-source-") as tmp:
        target = Path(tmp) / "policies.yaml"
        target.write_text(yaml.safe_dump(store, sort_keys=False), encoding="utf-8")
        service = PolicyService(target)

        facts = {
            "order_id": "MM1027",
            "order_lookup_status": "found",
            "order_status": "Out for Delivery",
        }
        analysis = {
            "issue_type": "order_cancellation",
            "proposed_action": "create_support_ticket",
            "missing_fields": [],
            "criticality": "high",
        }
        original_resolution = service.resolve_rule("order_cancellation", facts)
        original = evaluate_agent_proposal(
            analysis,
            facts,
            original_resolution,
            _score(),
            service,
        )
        assert original.route == "customer_confirmation"
        assert original.hitl_required is True

        # Change only the central policy source. No graph, tool, prompt, or gate
        # code is changed.
        modified = yaml.safe_load(target.read_text(encoding="utf-8"))
        rules = modified["policies"]["order_cancellation"]["rules"]
        rule = next(item for item in rules if item["id"] == "cancellation_delivery_flow_hitl")
        rule["outcome"].update(
            {
                "preferred_action": "explain_cancellation_not_available",
                "allowed_actions": ["explain_cancellation_not_available"],
                "route": "respond",
                "criticality": "low",
                "hitl_required": False,
                "customer_confirmation_required": False,
            }
        )
        target.write_text(yaml.safe_dump(modified, sort_keys=False), encoding="utf-8")
        service.reload(force=True)

        changed_resolution = service.resolve_rule("order_cancellation", facts)
        changed = evaluate_agent_proposal(
            analysis,
            facts,
            changed_resolution,
            _score(),
            service,
        )
        assert changed.route == "respond"
        assert changed.effective_action == "explain_cancellation_not_available"
        assert changed.hitl_required is False

    print("Central-policy single-source regression passed.")


if __name__ == "__main__":
    run()
