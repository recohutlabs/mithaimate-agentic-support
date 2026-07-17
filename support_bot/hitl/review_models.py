from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

ReviewStatus = Literal[
    "pending",
    "approved",
    "rejected",
    "needs_customer_info",
    "edited",
]
ReviewDecision = Literal["approve", "reject", "request_info", "edit"]


class HumanReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_id: str
    review_key: str
    thread_id: str
    conversation_id: Optional[str] = None
    customer_id: Optional[str] = None
    order_id: Optional[str] = None
    issue_type: str
    proposed_action: str
    policy_id: str
    policy_version: str
    confidence: float
    criticality: str
    reason: str
    facts: Dict[str, Any] = Field(default_factory=dict)
    status: ReviewStatus = "pending"
    reviewer_id: Optional[str] = None
    reviewer_decision: Optional[str] = None
    reviewer_note: Optional[str] = None
    edited_action: Optional[str] = None


class HumanReviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: ReviewDecision
    reviewer_id: str = "demo-reviewer"
    note: str = ""
    edited_action: Optional[str] = None
    question_for_customer: Optional[str] = None
