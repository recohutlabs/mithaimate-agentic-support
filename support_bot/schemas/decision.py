from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

DecisionRoute = Literal[
    "clarify",
    "customer_confirmation",
    "hitl",
    "execute",
    "respond",
]


class ConfidenceScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: float = Field(ge=0.0, le=1.0)
    entity: float = Field(ge=0.0, le=1.0)
    tool_evidence: float = Field(ge=0.0, le=1.0)
    policy_match: float = Field(ge=0.0, le=1.0)
    consistency: float = Field(ge=0.0, le=1.0)
    overall: float = Field(ge=0.0, le=1.0)
    reasons: List[str] = Field(default_factory=list)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: DecisionRoute
    issue_type: str
    effective_action: str
    agent_proposed_action: str
    proposal_valid: bool
    policy_override_applied: bool

    policy_id: str
    policy_version: str
    policy_rule_id: Optional[str] = None
    criticality: str = "unknown"
    hitl_required: bool = False
    customer_confirmation_required: bool = False
    write_action_required: bool = False
    next_after_confirmation: Optional[Literal["hitl", "execute", "respond"]] = None

    missing_fields: List[str] = Field(default_factory=list)
    clarification_question: Optional[str] = None
    customer_confirmation_question: Optional[str] = None
    confidence: ConfidenceScore
    confidence_threshold: float
    clarification_threshold: float

    reason: str
    response_guidance: str = ""
    allowed_actions: List[str] = Field(default_factory=list)
    prohibited_actions: List[str] = Field(default_factory=list)
    facts: Dict[str, Any] = Field(default_factory=dict)
