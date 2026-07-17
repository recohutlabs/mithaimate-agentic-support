from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from support_bot.agents.model_client import get_model_client
from support_bot.config import get_settings
from support_bot.memory.context_resolver import extract_order_ids, extract_ticket_ids
from support_bot.observability import observe
from support_bot.schemas.dialogue import ClarificationExtraction

_EXTRACTION_PROMPT = """
You extract structured values from one customer clarification answer.
Use only the supplied pending_fields. Never invent values and never overwrite
confirmed context. The answer may supply one or several fields. Order IDs and
ticket IDs must match their visible formats. If a field is not answered, leave
it unresolved. Return only JSON with: values, unresolved_fields, confidence,
reason.
""".strip()


def _fallback(
    answer_text: str,
    pending_fields: Sequence[str],
    attachments: Sequence[Mapping[str, Any]],
) -> ClarificationExtraction:
    values: dict[str, Any] = {}
    unresolved = list(pending_fields)

    if "order_id" in unresolved:
        ids = extract_order_ids(answer_text)
        if ids:
            values["order_id"] = ids[0]
            unresolved.remove("order_id")
    if "ticket_id" in unresolved:
        ids = extract_ticket_ids(answer_text)
        if ids:
            values["ticket_id"] = ids[0]
            unresolved.remove("ticket_id")

    evidence_fields = {
        "damage_evidence",
        "wrong_item_evidence",
        "package_evidence",
    }
    for field in list(unresolved):
        if field in evidence_fields and attachments:
            values[field] = [dict(item) for item in attachments]
            unresolved.remove(field)

    ordinary = [
        field
        for field in unresolved
        if field not in {"order_id", "ticket_id"} | evidence_fields
    ]
    # The policy orders required fields. When a clarification question is asking
    # for one slot but the decision still carries all remaining slots, bind the
    # reply to the first unresolved policy slot. The LLM extractor remains the
    # primary path; this deterministic fallback keeps the workflow usable when
    # the model is unavailable.
    if answer_text.strip() and ordinary:
        field = ordinary[0]
        values[field] = answer_text.strip()
        unresolved.remove(field)

    return ClarificationExtraction(
        values=values,
        unresolved_fields=unresolved,
        confidence=0.45 if values else 0.1,
        reason="Conservative fallback extraction was used.",
    )


def _parse(content: str) -> ClarificationExtraction:
    cleaned = (content or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "", 1).replace("```", "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("No JSON object in clarification extraction output.")
    return ClarificationExtraction.model_validate(json.loads(cleaned[start : end + 1]))


@observe(name="clarification_extraction")
def extract_clarification_values(
    answer_text: str,
    *,
    pending_fields: Sequence[str],
    question: str,
    case_context: Mapping[str, Any],
    attachments: Sequence[Mapping[str, Any]] | None = None,
) -> ClarificationExtraction:
    files = list(attachments or [])
    if not pending_fields:
        return ClarificationExtraction(
            values={},
            unresolved_fields=[],
            confidence=1.0,
            reason="The clarification resolves intent rather than a named slot.",
        )

    settings = get_settings()
    payload = {
        "question": question,
        "answer": answer_text,
        "pending_fields": list(pending_fields),
        "confirmed_context": dict(case_context),
        "attachments": files,
    }
    try:
        response = get_model_client().chat.completions.create(
            model=settings.model,
            messages=[
                {"role": "system", "content": _EXTRACTION_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False, default=str),
                },
            ],
            temperature=0.0,
            max_tokens=350,
            reasoning_effort="none",
            name="clarification_extraction",
            metadata={"app": settings.app_name, "node": "clarification_extraction"},
        )
        parsed = _parse(response.choices[0].message.content or "")
        # Ignore model-created keys outside the authoritative pending-field list.
        allowed = set(pending_fields)
        parsed.values = {key: value for key, value in parsed.values.items() if key in allowed}

        # Evidence fields are satisfied only by an actual uploaded file. Text such
        # as "photo sent" must never become proof by itself.
        evidence_fields = {"damage_evidence", "wrong_item_evidence", "package_evidence"}
        for field in evidence_fields & allowed:
            if files:
                parsed.values[field] = [dict(item) for item in files]
            else:
                parsed.values.pop(field, None)

        parsed.unresolved_fields = [field for field in pending_fields if field not in parsed.values]
        return parsed
    except Exception:
        return _fallback(answer_text, pending_fields, files)
