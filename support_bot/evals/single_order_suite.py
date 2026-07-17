"""One-command single-order regression suite.

This suite intentionally focuses on one active order per case. It runs the
existing deterministic routing, graph, dialogue, context, response-safety,
and policy-source regressions in isolated subprocesses and writes one JSON
summary report.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class SuiteResult:
    name: str
    module: str
    passed: bool
    return_code: int
    stdout: str
    stderr: str


SUITES: tuple[tuple[str, str], ...] = (
    ("routing_matrix", "support_bot.evals.runner"),
    ("graph_smoke", "support_bot.evals.graph_smoke"),
    ("full_system_single_order", "support_bot.evals.full_system_regression"),
    ("multiturn_context", "support_bot.evals.multiturn_context_smoke"),
    ("dialogue_control", "support_bot.evals.dialogue_control_regression"),
    ("identifier_grounding", "support_bot.evals.identifier_grounding_regression"),
    ("request_actionability", "support_bot.evals.request_actionability_regression"),
    ("response_safety", "support_bot.evals.response_safety_regression"),
    ("policy_single_source", "support_bot.evals.policy_source_regression"),
    ("chainlit_boundary", "support_bot.evals.app_flow_regression"),
)


def _run_module(name: str, module: str, root: Path) -> SuiteResult:
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(root))
    env.setdefault("LANGFUSE_ENABLED", "false")
    env.setdefault("CHECKPOINT_BACKEND", "memory")
    completed = subprocess.run(
        [sys.executable, "-m", module],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    return SuiteResult(
        name=name,
        module=module,
        passed=completed.returncode == 0,
        return_code=completed.returncode,
        stdout=completed.stdout.strip(),
        stderr=completed.stderr.strip(),
    )


def run_all(root: Path, verbose: bool = False) -> int:
    results = [_run_module(name, module, root) for name, module in SUITES]
    failures = [result for result in results if not result.passed]

    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"{status:4} {result.name:30} {result.module}")
        if verbose or not result.passed:
            if result.stdout:
                print(result.stdout)
            if result.stderr:
                print(result.stderr, file=sys.stderr)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "scope": "single-order",
        "passed": not failures,
        "summary": {
            "total": len(results),
            "passed": len(results) - len(failures),
            "failed": len(failures),
        },
        "results": [asdict(result) for result in results],
    }
    report_dir = root / "data" / "test_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "single_order_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n{report['summary']['passed']}/{report['summary']['total']} suites passed. "
        f"Report: {report_path}"
    )
    return 1 if failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all single-order MithaiMate regressions.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    raise SystemExit(run_all(root, verbose=args.verbose))


if __name__ == "__main__":
    main()
