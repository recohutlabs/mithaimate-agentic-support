"""Identifier grounding regressions for short or ambiguous customer turns."""

from __future__ import annotations

from support_bot.memory.context_resolver import (
    sanitize_analysis_identifiers,
    seed_analysis_identifiers_from_current_message,
)


def run() -> None:
    # A visible unambiguous order ID is retained even if the model omitted it.
    analysis = seed_analysis_identifiers_from_current_message(
        {"issue_type": "unknown", "order_id": None, "ticket_id": None},
        current_message="Mera order MM1025 already deliver ho gaya hai.",
    )
    assert analysis["order_id"] == "MM1025"

    # Multiple IDs are not guessed.
    analysis = seed_analysis_identifiers_from_current_message(
        {"issue_type": "unknown", "order_id": None, "ticket_id": None},
        current_message="Compare MM1024 and MM1025.",
    )
    assert analysis["order_id"] is None

    # An ID copied only from old history is dropped.
    analysis = sanitize_analysis_identifiers(
        {
            "issue_type": "refund_request",
            "order_id": "MM1027",
            "missing_fields": [],
        },
        current_message="Refund kab milega?",
        case_context={},
    )
    assert analysis["order_id"] is None
    assert "order_id" in analysis["missing_fields"]

    # A confirmed active-case ID remains valid across clarification turns.
    analysis = sanitize_analysis_identifiers(
        {
            "issue_type": "missing_item",
            "order_id": "MM1025",
            "missing_fields": [],
        },
        current_message="Kaju Katli",
        case_context={"order_id": "MM1025"},
    )
    assert analysis["order_id"] == "MM1025"

    print("Identifier grounding regressions passed.")


if __name__ == "__main__":
    run()
