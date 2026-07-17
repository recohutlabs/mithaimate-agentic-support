from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping

from support_bot.observability import observe
from support_bot.persistence.order_repository import OrderRepository
from support_bot.persistence.ticket_repository import TicketRepository
from support_bot.policy.service import get_policy_service

_order_repository = OrderRepository()
_ticket_repository = TicketRepository()
_policy_service = get_policy_service()


@observe(name="order_lookup_tool")
def order_lookup_tool(order_id: str) -> Dict[str, Any]:
    normalized = (order_id or "").strip().upper()
    if not normalized:
        return {"lookup_status": "order_id_missing", "order_data": None}
    order = _order_repository.get(normalized)
    if not order:
        return {"lookup_status": "not_found", "order_data": None}
    return {"lookup_status": "found", "order_data": order}


@observe(name="refund_status_tool")
def refund_status_tool(order_id: str) -> Dict[str, Any]:
    normalized = (order_id or "").strip().upper()
    if not normalized:
        return {
            "refund_lookup_status": "order_id_missing",
            "refund_status": "cannot check",
            "order_data": None,
        }
    order = _order_repository.get(normalized)
    if not order:
        return {
            "refund_lookup_status": "not_found",
            "refund_status": "cannot check",
            "order_data": None,
        }
    recorded = order.get("refund_status")
    normalized_status = str(recorded).strip().lower() if recorded else "no record"
    return {
        "refund_lookup_status": "found",
        "refund_status": normalized_status,
        "expected_timeline": order.get("refund_expected_timeline"),
        "payment_status": order.get("payment_status"),
        "order_data": order,
    }


@observe(name="ticket_status_tool")
def ticket_status_tool(ticket_id: str) -> Dict[str, Any]:
    normalized = (ticket_id or "").strip().upper()
    if not normalized:
        return {"lookup_status": "ticket_id_missing", "ticket": None}
    ticket = _ticket_repository.get(normalized)
    if not ticket:
        return {"lookup_status": "not_found", "ticket": None}
    return {"lookup_status": "found", "ticket": ticket}


@observe(name="policy_lookup_tool")
def policy_lookup_tool(issue_type: str) -> Dict[str, Any]:
    return _policy_service.get_policy_for_agent(issue_type)


@observe(name="customer_order_history_tool")
def customer_order_history_tool(customer_id: str, limit: int = 5) -> Dict[str, Any]:
    if not customer_id:
        return {"lookup_status": "customer_id_missing", "orders": []}
    orders = _order_repository.list_for_customer(customer_id, max(1, min(limit, 20)))
    return {"lookup_status": "found", "orders": orders}


READ_TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "order_lookup_tool": {
        "function": order_lookup_tool,
        "description": "Read verified order facts using an order ID such as MM1027.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Order ID, for example MM1027.",
                }
            },
            "required": ["order_id"],
        },
    },
    "refund_status_tool": {
        "function": refund_status_tool,
        "description": "Read the currently recorded refund and payment facts. It never initiates a refund.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID."}
            },
            "required": ["order_id"],
        },
    },
    "ticket_status_tool": {
        "function": ticket_status_tool,
        "description": "Read an existing support ticket. It never creates another ticket.",
        "parameters": {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string", "description": "Ticket ID."}
            },
            "required": ["ticket_id"],
        },
    },
    "policy_lookup_tool": {
        "function": policy_lookup_tool,
        "description": "Retrieve the authoritative central policy for a detected issue type.",
        "parameters": {
            "type": "object",
            "properties": {
                "issue_type": {
                    "type": "string",
                    "enum": _policy_service.issue_types(),
                    "description": "Detected support issue type.",
                }
            },
            "required": ["issue_type"],
        },
    },
    "customer_order_history_tool": {
        "function": customer_order_history_tool,
        "description": "Read recent orders for an authenticated customer when context resolution needs it.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            "required": ["customer_id"],
        },
    },
}


def build_openai_tools(
    registry: Mapping[str, Mapping[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    selected = registry or READ_TOOL_REGISTRY
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": config["description"],
                "parameters": config["parameters"],
            },
        }
        for name, config in selected.items()
    ]


def execute_read_tool(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    if tool_name not in READ_TOOL_REGISTRY:
        return {
            "error": f"Unknown read tool: {tool_name}",
            "available_tools": sorted(READ_TOOL_REGISTRY),
        }
    function: Callable[..., Dict[str, Any]] = READ_TOOL_REGISTRY[tool_name]["function"]
    try:
        return function(**arguments)
    except TypeError as exc:
        return {
            "error": "invalid_arguments",
            "tool_name": tool_name,
            "details": str(exc),
            "received_arguments": arguments,
        }
    except Exception as exc:
        return {
            "error": "tool_execution_failed",
            "tool_name": tool_name,
            "details": str(exc),
        }


def _latest_result(
    tool_trace: List[Dict[str, Any]],
    tool_name: str,
) -> Dict[str, Any]:
    for item in reversed(tool_trace or []):
        if item.get("tool_name") == tool_name:
            return item.get("result", {}) or {}
    return {}


def build_facts_from_tool_trace(
    tool_trace: List[Dict[str, Any]],
    analysis: Mapping[str, Any],
    *,
    customer_id: str | None = None,
) -> Dict[str, Any]:
    order_result = _latest_result(tool_trace, "order_lookup_tool")
    refund_result = _latest_result(tool_trace, "refund_status_tool")
    ticket_result = _latest_result(tool_trace, "ticket_status_tool")
    policy_result = _latest_result(tool_trace, "policy_lookup_tool")

    order_data = order_result.get("order_data") or refund_result.get("order_data") or {}
    ticket = ticket_result.get("ticket") or {}
    entities = dict(analysis.get("entities") or {})

    order_id = analysis.get("order_id") or order_data.get("order_id")
    ticket_id = analysis.get("ticket_id") or ticket.get("ticket_id")
    payment_reference = entities.get("payment_reference")

    facts = {
        "customer_id": customer_id or order_data.get("customer_id"),
        "order_id": order_id,
        "ticket_id": ticket_id,
        "payment_reference": payment_reference,
        "order_lookup_status": order_result.get("lookup_status"),
        "order_status": order_data.get("order_status"),
        "payment_status": order_data.get("payment_status"),
        "refund_status": refund_result.get("refund_status"),
        "refund_lookup_status": refund_result.get("refund_lookup_status"),
        "expected_refund_timeline": refund_result.get("expected_timeline"),
        "delivery_eta": order_data.get("delivery_eta"),
        "order_value": order_data.get("order_value"),
        "order_data": order_data,
        "ticket_lookup_status": ticket_result.get("lookup_status"),
        "ticket": ticket,
        "retrieved_policy_id": policy_result.get("id"),
        "retrieved_policy_version": policy_result.get("version"),
        "tool_errors": [
            item.get("result", {}).get("error")
            for item in tool_trace or []
            if item.get("result", {}).get("error")
        ],
        "raw_tool_trace": tool_trace,
    }

    # Policy conditions and required fields can reference structured entities
    # such as missing_item_name or received_quantity. Expose non-empty entity
    # slots at the top level without allowing them to overwrite verified facts.
    for key, value in entities.items():
        if key not in facts and value not in (None, "", [], {}):
            facts[key] = value

    return facts
