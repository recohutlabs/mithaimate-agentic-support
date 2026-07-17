# MithaiMate Agentic Support

A modular, agentic-first customer-support system built with Chainlit, LangGraph,
GLM/Z.ai, centralized YAML policy, confidence-aware routing, durable context,
SQLite persistence, and human-in-the-loop review.

## Writeup

Companion article:

[Building MithaiMate: A Policy-Governed Agentic Support System with LangGraph](https://recohut-sparsh.medium.com/building-mithaimate-a-policy-governed-agentic-support-system-with-langgraph-30a5ccd7842e)

Public-release rules: [docs/public-boundaries.md](docs/public-boundaries.md).

## Runtime design

```text
Customer message
  → Chainlit boundary + dialogue-control classifier
  → new case or resume active case
  → Analysis Agent + read-only tools + central policy
  → structured proposal + verified facts + confidence
  → criticality gate
      ├─ missing/recoverable uncertainty → clarify and resume
      ├─ customer confirmation → pause and resume
      ├─ critical/unsafe uncertainty → HITL
      ├─ safe write → execute with authorization/idempotency
      └─ safe read-only → respond
  → Response Agent / deterministic safety fallback
  → persistence + audit
```

The Analysis Agent remains the planner. The gate does not replace it; it checks
that the proposal is grounded, policy-allowed, sufficiently confident, and not a
critical action that requires human authority.

## Important guarantees in this version

- Business rules live only in `support_bot/policy/policies.yaml`.
- Read tools cannot change order, refund, or ticket state.
- Write tools verify customer confirmation and HITL approval independently.
- Previous order/ticket IDs cannot silently leak into a new complaint.
- A single visible current-turn ID is preserved deterministically even if the LLM omits it.
- Multi-turn clarification stores confirmed case fields and does not ask for them repeatedly.
- Natural-language conversation control (`leave it`, topic switch, yes/no, pending answers)
  is handled by a typed dialogue-control classifier rather than an expanding synonym list.
- If dialogue control is unavailable, the system fails closed and accepts only structurally
  valid values such as an order ID, ticket ID, quantity, payment reference, or real attachment.
- Evidence fields are satisfied only by actual uploaded attachment metadata, not text such as
  `photo sent`.
- Critical actions, food-safety, fraud, legal/privacy, compensation, address-change, and return/
  exchange cases route to specialist review according to the central policy.
- Customer-facing responses receive a curated fact set; raw tool traces and `order_value` are
  excluded. Unsafe monetary or action-completion claims are rejected.
- Reviewer commands are disabled in customer chat unless explicitly enabled and authorized.

## Project structure

```text
support_bot/
├── graph.py                         LangGraph nodes, interrupts, routing
├── state.py                         Typed case state
├── agents/
│   ├── analysis_agent.py            Agentic planner
│   ├── dialogue_control.py          Conversation-control classifier
│   ├── dialogue_router.py           Structural pending-answer validation
│   ├── clarification_agent.py       Typed slot extraction
│   ├── response_agent.py            Grounded customer response
│   └── model_client.py
├── policy/
│   ├── policies.yaml                ONLY business-rule source
│   └── service.py                   Generic load/match/version logic
├── tools/
│   ├── read_tools.py                Side-effect-free facts
│   └── write_tools.py               Authorized/idempotent actions
├── safety/
│   ├── confidence.py
│   └── criticality_gate.py
├── hitl/
├── memory/
├── persistence/
├── schemas/
└── evals/
```

## Python version

Use Python **3.12**. Current Chainlit builds require Python `<3.14`.

## Install on Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3.12 -m pip install --upgrade pip
py -3.12 -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add `ZAI_API_KEY` to `.env`.

For mentor/demo traces, optionally set:

```env
DEMO_MODE=true
LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
```

Reviewer commands remain off by default. Prefer the separate CLI:

```powershell
py -3.12 review_admin.py list
py -3.12 review_admin.py approve REV-... "Approved after verification"
```

## Run

```powershell
py -3.12 -m chainlit run app.py -w
```

When replacing an older graph/state version, clear old local checkpoints once:

```powershell
Remove-Item -Recurse -Force .\data -ErrorAction SilentlyContinue
```

## Run all checks

```powershell
.\checks.ps1
```

The suite covers routing, policy enforcement, read/write separation, tool loop,
confirmation, HITL, idempotency, multi-turn slot memory, dialogue control,
identifier grounding, response safety, single-source policy changes, and the
Chainlit boundary using a test double.

## Production deployment notes

This is a production-oriented reference implementation, not a claim that SQLite
is suitable for Swiggy-scale deployment. Before multi-instance production:

1. Replace SQLite and the SQLite checkpointer with managed Postgres.
2. Enable authenticated order/ticket ownership checks (`ENFORCE_ORDER_OWNERSHIP=true`).
3. Use a dedicated RBAC-protected reviewer application and push customer notifications.
4. Store evidence files in durable object storage with antivirus scanning; current demo flow
   stores safe attachment metadata only.
5. Add real order/payment/ticket APIs, queues, circuit breakers, rate limits, and DLQs.
6. Add policy approval/rollout/rollback controls and production confidence calibration.
7. Apply PII encryption, retention policies, audit access controls, and secrets management.
