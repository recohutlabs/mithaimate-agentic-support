from __future__ import annotations

from typing import Any, Dict, Literal

from pydantic import BaseModel, ConfigDict, Field

ControlIntent = Literal[
    "answer_pending_question",
    "confirm_yes",
    "confirm_no",
    "cancel_current_case",
    "start_new_case",
    "switch_topic",
    "continue_current_case",
    "unknown",
]


class DialogueControlDecision(BaseModel):
    """Semantic routing decision for a user utterance.

    This model describes conversational control only. It does not classify the
    business issue or decide policy outcomes.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    intent: ControlIntent
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    normalized_text: str = ""


class ClarificationExtraction(BaseModel):
    """Structured values extracted from one clarification answer."""

    model_config = ConfigDict(extra="forbid")

    values: Dict[str, Any] = Field(default_factory=dict)
    unresolved_fields: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""
