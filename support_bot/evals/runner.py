from __future__ import annotations

import argparse
import json
from typing import Any, Dict

from support_bot.evals.cases import ROUTING_CASES, RoutingEvalCase
from support_bot.policy.service import PolicyService
from support_bot.safety.confidence import calculate_confidence
from support_bot.safety.criticality_gate import evaluate_agent_proposal


def evaluate_case(case: RoutingEvalCase, service: PolicyService) -> Dict[str, Any]:
    resolution = service.resolve_rule(case.analysis["issue_type"], case.facts)
    confidence = calculate_confidence(case.analysis, case.facts, resolution)
    decision = evaluate_agent_proposal(
        case.analysis,
        case.facts,
        resolution,
        confidence,
        policy_service=service,
    )

    checks = {
        "policy_rule": decision.policy_rule_id == case.expected_policy_rule,
        "route": decision.route == case.expected_route,
        "action": decision.effective_action == case.expected_action,
        "hitl": decision.hitl_required == case.expected_hitl,
        "confirmation": (
            decision.customer_confirmation_required == case.expected_confirmation
        ),
    }
    if case.expected_override is not None:
        checks["override"] = decision.policy_override_applied == case.expected_override

    return {
        "case_id": case.case_id,
        "description": case.description,
        "passed": all(checks.values()),
        "checks": checks,
        "confidence": confidence.model_dump(),
        "decision": decision.model_dump(),
    }


def run_all(verbose: bool = False) -> int:
    service = PolicyService()
    failures = 0
    for case in ROUTING_CASES:
        result = evaluate_case(case, service)
        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"{status:4} {case.case_id:42} "
            f"route={result['decision']['route']:<22} "
            f"action={result['decision']['effective_action']}"
        )
        if verbose or not result["passed"]:
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        failures += 0 if result["passed"] else 1

    print(f"\n{len(ROUTING_CASES) - failures}/{len(ROUTING_CASES)} routing evaluations passed.")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MithaiMate routing evaluations.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    raise SystemExit(1 if run_all(args.verbose) else 0)


if __name__ == "__main__":
    main()
