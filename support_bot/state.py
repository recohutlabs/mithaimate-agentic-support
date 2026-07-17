from __future__ import annotations

from typing import Any, Dict, List, Optional

from typing_extensions import TypedDict


class SupportState(TypedDict, total=False):
    # Identity and durable routing
    thread_id: str
    conversation_id: str
    case_id: str
    customer_id: str

    # Customer-facing conversation history only
    conversation_history: List[Dict[str, str]]
    current_user_message: str
    current_user_attachments: List[Dict[str, Any]]

    # Case-scoped structured memory. This persists across clarification turns
    # inside the same LangGraph thread and prevents repeated questions.
    case_context: Dict[str, Any]
    pending_missing_fields: List[str]
    clarification_round: int
    clarification_no_progress_count: int

    suggested_order_id: Optional[str]
    suggested_ticket_id: Optional[str]
    pending_context_candidate_field: Optional[str]

    case_status: str
    pending_interrupt: Optional[Dict[str, Any]]
    context_candidate_field: Optional[str]
    current_explicit_order_id: Optional[str]
    awaiting_customer_confirmation: bool

    # Analysis-agent tool loop
    agent_messages: List[Dict[str, Any]]
    tool_trace: List[Dict[str, Any]]
    analysis_tool_iterations: int

    # Structured outputs
    analysis: Dict[str, Any]
    analysis_parse_error: Optional[str]
    facts: Dict[str, Any]
    policy_resolution: Dict[str, Any]
    confidence: Dict[str, Any]
    decision: Dict[str, Any]
    action_result: Dict[str, Any]

    # Interrupt and resume state
    clarification_question: Optional[str]
    customer_confirmation_status: Optional[str]
    human_review_id: Optional[str]
    human_review_status: Optional[str]
    human_feedback: Optional[str]

    # Final output
    initial_decision: dict
    final_outcome: dict 
    final_response: str
    error: Optional[str]
