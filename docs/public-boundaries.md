# Public Boundaries

This package is public-safe only if the following remain true.

## Never Commit Or Ship

- `.env` with real API keys (Z.ai, Langfuse, or others)
- local SQLite databases under `data/`
- LangGraph checkpoint databases
- uploaded attachment files (`.files/`)
- conversation history from private demos
- private absolute paths
- personal reviewer IDs or workspace identifiers

## Fixture Boundary

Seed orders in `support_bot/persistence/db.py` are fictional demo customers.
They are for local evals and demos only. Do not replace them with real customer
records before publishing.

## Runtime Boundary

Local runs recreate `data/mithaimate.db` and `data/checkpoints.db` as needed.
Those files must stay gitignored and must not be included in zip exports.
