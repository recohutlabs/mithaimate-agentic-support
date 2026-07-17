from __future__ import annotations

import json
from typing import Any, Dict, List

from support_bot.agents.model_client import get_model_client
from support_bot.config import get_settings
from support_bot.memory.context_resolver import sanitized_background_history
from support_bot.observability import observe
from support_bot.policy.service import get_policy_service
from support_bot.schemas.analysis import AgentAnalysis, AnalysisParseResult, parse_agent_analysis
from support_bot.tools.read_tools import build_openai_tools

_policy_service = get_policy_service()



def build_analysis_prompt() -> str:
    issue_types = ", ".join(_policy_service.issue_types())
    return f"""
You are the autonomous Analysis Agent for MithaiMate customer support.

You are the main planner. Your responsibilities are to understand the complete
conversation, classify the issue, retrieve the authoritative central policy,
call read-only tools for verified facts, and propose the next action.

Available issue types:
{issue_types}

Agentic operating rules:
1. Use conversation context, but never silently reuse an old order ID when the
   current reference is ambiguous. Mark order_id as missing or propose a
   clarification.
2. Always call policy_lookup_tool for the primary issue type.
3. Call order_lookup_tool when an order ID is available and the issue concerns
   an order.
4. Call refund_status_tool for refund questions.
5. Call ticket_status_tool for an existing ticket query.
6. Tools exposed here are read-only. Never claim that a write action completed.
7. Resolve the matching policy rule from verified facts. When one rule clearly
   matches, propose that rule's preferred_action exactly. Use another allowed
   action only when the customer goal or evidence clearly requires it.
8. The confidence score represents confidence in your understanding and proposed
   next action, not permission to perform a risky action.
9. Derive criticality, confirmation, and human-review requirements only from
   the retrieved central policy. Do not embed or invent business rules.
10. If required information is missing, populate missing_fields and propose the
    exact clarification action.
11. If the customer only states an order fact/status and does not describe a
    problem or requested help, set request_is_actionable=false, issue_type=unknown,
    proposed_action=ask_for_more_information, and provide one targeted clarification
    question. Do not route a recoverable incomplete request to human review.
12. If the message contains multiple independent support goals and there is no
    clear safety priority or explicit human request, set requires_issue_selection=true
    and ask which issue should be handled first. Put the other issues in
    secondary_issue_types. Safety-critical issues and explicit human requests take
    priority and do not require issue selection.
13. Do not expose internal policy names in a future customer-facing response.
14. When the customer asks for the status, tracking, delivery state, or current
    state of an order without reporting that it is late, use issue_type=order_status.
    Use late_delivery only when the customer says the order is late, delayed,
    overdue, or has not arrived by the expected time.

When tool use is complete, return ONLY one valid JSON object. No markdown and no
extra explanation. It must validate against this JSON schema:
{json.dumps(AgentAnalysis.model_json_schema(), indent=2, ensure_ascii=False)}
""".strip()


def prepare_agent_messages(
    conversation_history: List[Dict[str, str]],
    current_user_message: str = "",
    *,
    case_context: Dict[str, Any] | None = None,
    attachments: List[Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    prior_history = list(conversation_history)
    if prior_history and prior_history[-1].get("role") == "user":
        if prior_history[-1].get("content", "").strip() == current_user_message.strip():
            prior_history = prior_history[:-1]

    safe_history = sanitized_background_history(prior_history, limit=12)
    history_text = "\n".join(
        f"{item.get('role', 'user').upper()}: {item.get('content', '')}" for item in safe_history
    )
    context_text = json.dumps(case_context or {}, ensure_ascii=False, default=str)
    attachment_text = json.dumps(attachments or [], ensure_ascii=False, default=str)

    return [
        {"role": "system", "content": build_analysis_prompt()},
        {
            "role": "user",
            "content": (
                "Analyze the CURRENT customer message as part of one active support case.\n\n"
                "Authoritative context rules:\n"
                "- CONFIRMED CASE CONTEXT is the only previous-case data that may be treated as fact.\n"
                "- Reuse confirmed fields and do not ask for them again unless a read tool proves them invalid.\n"
                "- Background history has identifiers redacted and is only for language/tone context.\n"
                "- Never reconstruct or guess an identifier from background history.\n"
                "- The current message may be one short clarification answer. Merge it with confirmed context.\n"
                "- Attachment metadata is factual. For damaged/wrong-item evidence, map uploaded image/file metadata into the relevant evidence entity.\n"
                "- Always retrieve the central policy for the resolved primary issue.\n\n"
                f"CONFIRMED CASE CONTEXT:\n{context_text}\n\n"
                f"CURRENT ATTACHMENTS:\n{attachment_text}\n\n"
                f"Background conversation:\n{history_text or '(none)'}\n\n"
                f"CURRENT customer message:\n{current_user_message}"
            ),
        },
    ]


@observe(name="analysis_agent")
def call_analysis_agent(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    settings = get_settings()
    response = get_model_client().chat.completions.create(
        model=settings.model,
        messages=messages,
        tools=build_openai_tools(),
        tool_choice="auto",
        temperature=0.1,
        max_tokens=1800,
        reasoning_effort="none",
        name="analysis_agent",
        metadata={"app": settings.app_name, "node": "analysis_agent"},
    )
    return response.choices[0].message.model_dump(exclude_none=True)


def parse_analysis_message(
    message: Dict[str, Any],
    tool_trace: List[Dict[str, Any]] | None = None,
) -> AnalysisParseResult:
    result = parse_agent_analysis(message.get("content", "") or "")

    if result.parse_error:
        return result

    analysis_dict = result.analysis.model_dump()

    validated = validate_analysis_consistency(
        analysis_dict,
        tool_trace or [],
    )

    return AnalysisParseResult(
        analysis=AgentAnalysis.model_validate(validated),
        parse_error=result.parse_error,
        raw_text=result.raw_text,
    )


def validate_analysis_consistency(
    analysis: Dict[str, Any],
    tool_trace: List[Dict[str, Any]],
) -> Dict[str, Any]:
    policy_ids = {
        item.get("arguments", {}).get("issue_type")
        for item in tool_trace
        if item.get("tool_name") == "policy_lookup_tool"
    }

    policy_ids.discard(None)
    policy_ids.discard("unknown")

    # Recover only when the model selected exactly one real policy
    # but its final structured issue_type became unknown.
    if analysis.get("issue_type") == "unknown" and len(policy_ids) == 1:
        recovered_issue = next(iter(policy_ids))
        analysis["issue_type"] = recovered_issue
        analysis["policy_id"] = recovered_issue

        # The request is known, so do not keep the generic unknown fallback.
        if analysis.get("proposed_action") == "ask_for_more_information":
            analysis["request_is_actionable"] = True

    return analysis