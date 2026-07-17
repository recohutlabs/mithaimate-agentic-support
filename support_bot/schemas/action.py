from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_name: str
    idempotency_key: str
    thread_id: str
    conversation_id: str
    customer_id: Optional[str] = None
    order_id: Optional[str] = None
    issue_type: str
    policy_id: str
    policy_version: str
    policy_rule_id: Optional[str] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)
    preconditions: Dict[str, Any] = Field(default_factory=dict)
    customer_confirmation_required: bool = False
    customer_confirmed: bool = False
    human_review_required: bool = False
    human_review_id: Optional[str] = None


class ActionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "succeeded",
        "failed",
        "rejected",
        "cancelled",
        "already_executed",
        "not_required",
    ]
    action_name: str
    message: str
    data: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
