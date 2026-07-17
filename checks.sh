#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-.}"
if [[ -x .venv/bin/python ]]; then
  PYTHON=.venv/bin/python
else
  PYTHON="${PYTHON:-python}"
fi
"$PYTHON" -m compileall -q app.py review_admin.py support_bot
"$PYTHON" -m support_bot.evals.runner
"$PYTHON" -m support_bot.evals.graph_smoke
"$PYTHON" -m support_bot.evals.multiturn_context_smoke
"$PYTHON" -m support_bot.evals.full_system_regression
"$PYTHON" -m support_bot.evals.dialogue_control_regression
"$PYTHON" -m support_bot.evals.identifier_grounding_regression
"$PYTHON" -m support_bot.evals.request_actionability_regression
"$PYTHON" -m support_bot.evals.response_safety_regression
"$PYTHON" -m support_bot.evals.policy_source_regression
"$PYTHON" -m support_bot.evals.app_flow_regression
if "$PYTHON" -m ruff --version >/dev/null 2>&1; then
  "$PYTHON" -m ruff check app.py review_admin.py support_bot
fi
