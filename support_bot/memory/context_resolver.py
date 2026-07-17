from __future__ import annotations

import re
from copy import deepcopy
from typing import Any, Dict, Iterable, Mapping, Sequence

ORDER_ID_PATTERN = re.compile(r"\bMM\d{4,}\b", re.IGNORECASE)
TICKET_ID_PATTERN = re.compile(r"\bTKT-[A-Z0-9-]+\b", re.IGNORECASE)


def extract_order_ids(text: str) -> list[str]:
    return [match.group(0).upper() for match in ORDER_ID_PATTERN.finditer(text or "")]


def extract_ticket_ids(text: str) -> list[str]:
    return [match.group(0).upper() for match in TICKET_ID_PATTERN.finditer(text or "")]


def redact_identifiers(text: str) -> str:
    """Remove identifiers from background history so they cannot become new facts."""

    value = ORDER_ID_PATTERN.sub("[PREVIOUS_ORDER_ID]", text or "")
    return TICKET_ID_PATTERN.sub("[PREVIOUS_TICKET_ID]", value)


def sanitized_background_history(
    history: Sequence[Mapping[str, Any]],
    *,
    limit: int = 12,
) -> list[Dict[str, str]]:
    result: list[Dict[str, str]] = []
    for item in list(history)[-limit:]:
        role = str(item.get("role") or "user")
        content = redact_identifiers(str(item.get("content") or ""))
        result.append({"role": role, "content": content})
    return result


def new_case_context() -> Dict[str, Any]:
    return {
        "issue_type": None,
        "order_id": None,
        "ticket_id": None,
        "customer_goal": None,
        "detected_language": None,
        "entities": {},
        "confirmed_fields": [],
    }


def _present(value: Any) -> bool:
    return value not in (None, "", [], {})


def _unique(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value and value not in seen:
            result.append(value)
            seen.add(value)
    return result


def allowed_identifiers_for_case(
    current_message: str,
    case_context: Mapping[str, Any] | None,
) -> Dict[str, set[str]]:
    context = dict(case_context or {})
    order_ids = set(extract_order_ids(current_message))
    ticket_ids = set(extract_ticket_ids(current_message))
    if _present(context.get("order_id")):
        order_ids.add(str(context["order_id"]).upper())
    if _present(context.get("ticket_id")):
        ticket_ids.add(str(context["ticket_id"]).upper())
    return {"order_ids": order_ids, "ticket_ids": ticket_ids}


def seed_analysis_identifiers_from_current_message(
    analysis: Mapping[str, Any],
    *,
    current_message: str,
) -> Dict[str, Any]:
    """Deterministically preserve unambiguous IDs visible in the current turn.

    The LLM remains responsible for intent and planning, but identifier capture
    must not depend on model recall. A single visible order/ticket ID is safe to
    seed; multiple IDs remain unresolved for the agent to clarify.
    """

    seeded = dict(analysis)
    order_ids = _unique(extract_order_ids(current_message))
    ticket_ids = _unique(extract_ticket_ids(current_message))

    if not _present(seeded.get("order_id")) and len(order_ids) == 1:
        seeded["order_id"] = order_ids[0]
    if not _present(seeded.get("ticket_id")) and len(ticket_ids) == 1:
        seeded["ticket_id"] = ticket_ids[0]
    return seeded


def sanitize_analysis_identifiers(
    analysis: Mapping[str, Any],
    *,
    current_message: str,
    case_context: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    """Drop IDs invented from unrelated background conversation history."""

    sanitized = dict(analysis)
    allowed = allowed_identifiers_for_case(current_message, case_context)

    order_id = str(sanitized.get("order_id") or "").upper()
    if order_id and order_id not in allowed["order_ids"]:
        sanitized["order_id"] = None
        missing = list(sanitized.get("missing_fields") or [])
        if "order_id" not in missing:
            missing.append("order_id")
        sanitized["missing_fields"] = missing

    ticket_id = str(sanitized.get("ticket_id") or "").upper()
    if ticket_id and ticket_id not in allowed["ticket_ids"]:
        sanitized["ticket_id"] = None
        missing = list(sanitized.get("missing_fields") or [])
        if "ticket_id" not in missing:
            missing.append("ticket_id")
        sanitized["missing_fields"] = missing

    return sanitized


def merge_analysis_into_case_context(
    case_context: Mapping[str, Any] | None,
    analysis: Mapping[str, Any],
) -> Dict[str, Any]:
    """Merge newly analyzed fields without erasing confirmed case slots."""

    merged = deepcopy(dict(case_context or new_case_context()))
    merged.setdefault("entities", {})
    merged.setdefault("confirmed_fields", [])

    for field in ("order_id", "ticket_id", "customer_goal", "detected_language"):
        value = analysis.get(field)
        if _present(value):
            merged[field] = value

    issue_type = analysis.get("issue_type")
    if _present(issue_type) and issue_type != "unknown":
        merged["issue_type"] = issue_type

    entities = dict(merged.get("entities") or {})
    for key, value in dict(analysis.get("entities") or {}).items():
        if _present(value):
            entities[key] = value
    merged["entities"] = entities

    confirmed = list(merged.get("confirmed_fields") or [])
    for field in ("order_id", "ticket_id"):
        if _present(merged.get(field)):
            confirmed.append(field)
    confirmed.extend(key for key, value in entities.items() if _present(value))
    merged["confirmed_fields"] = _unique(confirmed)
    return merged


def analysis_with_case_context(
    analysis: Mapping[str, Any],
    case_context: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return an analysis payload grounded in the accumulated active case."""

    grounded = dict(analysis)
    if not _present(grounded.get("order_id")) and _present(case_context.get("order_id")):
        grounded["order_id"] = case_context.get("order_id")
    if not _present(grounded.get("ticket_id")) and _present(case_context.get("ticket_id")):
        grounded["ticket_id"] = case_context.get("ticket_id")
    if grounded.get("issue_type") in (None, "", "unknown") and _present(
        case_context.get("issue_type")
    ):
        grounded["issue_type"] = case_context.get("issue_type")
    if not _present(grounded.get("customer_goal")) and _present(case_context.get("customer_goal")):
        grounded["customer_goal"] = case_context.get("customer_goal")
    if grounded.get("detected_language") in (None, "", "unknown") and _present(
        case_context.get("detected_language")
    ):
        grounded["detected_language"] = case_context.get("detected_language")

    entities = dict(case_context.get("entities") or {})
    entities.update(
        {
            key: value
            for key, value in dict(grounded.get("entities") or {}).items()
            if _present(value)
        }
    )
    grounded["entities"] = entities
    grounded["missing_fields"] = list(grounded.get("missing_fields") or [])
    return grounded


def apply_clarification_values(
    case_context: Mapping[str, Any] | None,
    values: Mapping[str, Any],
) -> Dict[str, Any]:
    """Apply only explicitly extracted clarification values to the active case."""

    updated = deepcopy(dict(case_context or new_case_context()))
    updated.setdefault("entities", {})
    updated.setdefault("confirmed_fields", [])

    for field, value in values.items():
        if not _present(value):
            continue
        if field == "order_id":
            updated["order_id"] = str(value).upper()
        elif field == "ticket_id":
            updated["ticket_id"] = str(value).upper()
        else:
            entities = dict(updated.get("entities") or {})
            entities[field] = value
            updated["entities"] = entities
        updated["confirmed_fields"] = _unique([*updated.get("confirmed_fields", []), field])
    return updated


def apply_clarification_answer(
    case_context: Mapping[str, Any] | None,
    pending_fields: Iterable[str],
    answer_text: str,
) -> Dict[str, Any]:
    """Backward-compatible conservative clarification helper.

    New graph code uses the structured clarification extractor. This helper is
    retained for external callers and fills at most one ordinary field.
    """

    fields = [field for field in pending_fields if field]
    values: dict[str, Any] = {}
    if "order_id" in fields:
        ids = extract_order_ids(answer_text)
        if ids:
            values["order_id"] = ids[0]
            fields.remove("order_id")
    if "ticket_id" in fields:
        ids = extract_ticket_ids(answer_text)
        if ids:
            values["ticket_id"] = ids[0]
            fields.remove("ticket_id")
    if answer_text.strip() and len(fields) == 1:
        values[fields[0]] = answer_text.strip()
    return apply_clarification_values(case_context, values)


def validate_read_tool_identifiers(
    tool_name: str,
    arguments: Mapping[str, Any],
    current_message: str,
    case_context: Mapping[str, Any] | None,
) -> str | None:
    """Reject stale IDs that came only from unrelated conversation history."""

    allowed = allowed_identifiers_for_case(current_message, case_context)
    if tool_name in {"order_lookup_tool", "refund_status_tool"}:
        order_id = str(arguments.get("order_id") or "").upper()
        if order_id and order_id not in allowed["order_ids"]:
            return "ungrounded_order_id"
    if tool_name == "ticket_status_tool":
        ticket_id = str(arguments.get("ticket_id") or "").upper()
        if ticket_id and ticket_id not in allowed["ticket_ids"]:
            return "ungrounded_ticket_id"
    return None
