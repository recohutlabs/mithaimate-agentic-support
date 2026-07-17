from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from support_bot.memory.context_resolver import extract_order_ids, extract_ticket_ids

_PAYMENT_REFERENCE = re.compile(r"\b[A-Z0-9][A-Z0-9._/-]{5,}\b", re.IGNORECASE)
_QUANTITY = re.compile(
    r"^\s*\d+(?:\.\d+)?\s*(?:kg|g|gm|grams?|packs?|boxes?|tins?|items?|pcs?|pieces?)?\s*$",
    re.IGNORECASE,
)
_EVIDENCE_FIELDS = {"damage_evidence", "wrong_item_evidence", "package_evidence"}


def structurally_answers_pending(
    text: str,
    *,
    pending_fields: Sequence[str],
    attachments: Sequence[Mapping[str, Any]] | None = None,
) -> bool:
    """Return True only when the message can be validated without semantics.

    Natural-language meaning is intentionally left to the dialogue-control
    model. This fallback only accepts strongly typed values such as IDs,
    quantities, transaction references, and uploaded evidence.
    """

    fields = list(pending_fields or [])
    files = list(attachments or [])
    if not fields:
        return False

    if "order_id" in fields and extract_order_ids(text):
        return True
    if "ticket_id" in fields and extract_ticket_ids(text):
        return True
    if any(field in _EVIDENCE_FIELDS for field in fields) and files:
        return True
    if "received_quantity" in fields and _QUANTITY.fullmatch(text or ""):
        return True
    if "payment_reference" in fields and _PAYMENT_REFERENCE.search(text or ""):
        return True
    return False


def meta_clarification_for_pending(
    pending_type: str,
    original_question: str,
) -> str:
    if pending_type == "customer_confirmation":
        return (
            "I could not tell whether you want to proceed. Please reply clearly "
            "with yes or no, or state that you want to close this request."
        )
    return (
        "I could not tell whether you were answering the pending question, "
        "closing this request, or starting a new issue. Please answer this question "
        f"directly: {original_question}"
    )
