from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

LanguageStyle = Literal["hindi", "english", "hinglish", "mixed", "unknown"]
Criticality = Literal["low", "medium", "high", "critical", "unknown"]


class AgentAnalysis(BaseModel):
    """Structured proposal produced by the autonomous Analysis Agent."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    detected_language: LanguageStyle = "unknown"
    issue_type: str = "unknown"
    secondary_issue_types: List[str] = Field(default_factory=list)
    customer_goal: str = ""
    request_is_actionable: bool = True
    clarification_question_if_not_actionable: Optional[str] = None
    requires_issue_selection: bool = False
    issue_selection_question: Optional[str] = None

    order_id: Optional[str] = None
    ticket_id: Optional[str] = None
    entities: Dict[str, Any] = Field(default_factory=dict)
    missing_fields: List[str] = Field(default_factory=list)

    policy_id: str = "unknown"
    policy_version: str = ""
    policy_rule_id: Optional[str] = None

    proposed_action: str
    agent_confidence: float = Field(ge=0.0, le=1.0)
    criticality: Criticality = "unknown"

    decision_rationale: str
    evidence: List[str] = Field(default_factory=list)
    unsupported_assumptions_to_avoid: List[str] = Field(default_factory=list)

    @field_validator("order_id")
    @classmethod
    def normalize_order_id(cls, value: Optional[str]) -> Optional[str]:
        return value.strip().upper() if value and value.strip() else None

    @field_validator("ticket_id")
    @classmethod
    def normalize_ticket_id(cls, value: Optional[str]) -> Optional[str]:
        return value.strip().upper() if value and value.strip() else None

    @field_validator("issue_type", "policy_id", "proposed_action")
    @classmethod
    def non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("must not be empty")
        return value.strip()


class AnalysisParseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analysis: AgentAnalysis
    parse_error: Optional[str] = None
    raw_text: str = ""


def _extract_json(text: str) -> Dict[str, Any]:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("No JSON object found in Analysis Agent output.")
    return json.loads(cleaned[start : end + 1])


def parse_agent_analysis(text: str) -> AnalysisParseResult:
    try:
        payload = _extract_json(text)
        return AnalysisParseResult(
            analysis=AgentAnalysis.model_validate(payload),
            raw_text=text or "",
        )
    except (ValueError, json.JSONDecodeError, ValidationError) as exc:
        fallback = AgentAnalysis(
            detected_language="unknown",
            issue_type="unknown",
            customer_goal="Unable to validate the analysis output.",
            request_is_actionable=False,
            clarification_question_if_not_actionable=(
                "Could you describe the exact issue and what help you need?"
            ),
            missing_fields=[],
            policy_id="unknown",
            proposed_action="request_human_review",
            agent_confidence=0.0,
            criticality="high",
            decision_rationale=(
                "The model output did not match the required schema, so autonomous action is unsafe."
            ),
            evidence=[],
            unsupported_assumptions_to_avoid=[
                "Do not infer order, payment, refund, cancellation, or ticket facts."
            ],
        )
        return AnalysisParseResult(
            analysis=fallback,
            parse_error=str(exc),
            raw_text=text or "",
        )
