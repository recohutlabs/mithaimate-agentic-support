$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "."
py -3.12 -m compileall -q app.py review_admin.py support_bot
py -3.12 -m support_bot.evals.runner
py -3.12 -m support_bot.evals.graph_smoke
py -3.12 -m support_bot.evals.multiturn_context_smoke
py -3.12 -m support_bot.evals.full_system_regression
py -3.12 -m support_bot.evals.dialogue_control_regression
py -3.12 -m support_bot.evals.identifier_grounding_regression
py -3.12 -m support_bot.evals.request_actionability_regression
py -3.12 -m support_bot.evals.response_safety_regression
py -3.12 -m support_bot.evals.policy_source_regression
py -3.12 -m support_bot.evals.app_flow_regression
py -3.12 -m ruff check app.py review_admin.py support_bot
