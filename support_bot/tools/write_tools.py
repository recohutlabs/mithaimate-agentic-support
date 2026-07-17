from __future__ import annotations

from typing import Callable, Dict

from support_bot.hitl.review_service import HumanReviewService
from support_bot.observability import observe
from support_bot.persistence.audit_repository import AuditRepository
from support_bot.persistence.order_repository import OrderRepository
from support_bot.persistence.ticket_repository import TicketRepository
from support_bot.schemas.action import ActionRequest, ActionResult

_orders = OrderRepository()
_tickets = TicketRepository()
_audit = AuditRepository()
_reviews = HumanReviewService()


def _existing_result(request: ActionRequest) -> ActionResult | None:
    existing = _audit.get_action_execution(request.idempotency_key)
    if not existing or not existing.get("result"):
        return None
    stored = dict(existing["result"])
    stored["status"] = "already_executed"
    return ActionResult.model_validate(stored)


def _start(request: ActionRequest) -> bool:
    return _audit.start_action(
        request.idempotency_key,
        request.action_name,
        request.model_dump(),
    )


def _finish(request: ActionRequest, result: ActionResult) -> ActionResult:
    _audit.complete_action(
        request.idempotency_key,
        result.status,
        result.model_dump(),
    )
    return result


@observe(name="submit_cancellation_request")
def submit_cancellation_request(request: ActionRequest) -> ActionResult:
    if not request.order_id:
        return ActionResult(
            status="failed",
            action_name=request.action_name,
            message="Order ID is required.",
            error="order_id_missing",
        )
    expected = request.preconditions.get("order_status_in", ["confirmed", "preparing"])
    update = _orders.update_status(
        request.order_id,
        "Cancellation Requested",
        expected_statuses=expected,
    )
    if update.get("status") != "updated":
        return ActionResult(
            status="failed",
            action_name=request.action_name,
            message="Cancellation request was not submitted because the order state changed.",
            data=update,
            error=update.get("status"),
        )
    return ActionResult(
        status="succeeded",
        action_name=request.action_name,
        message="Cancellation request submitted.",
        data=update,
    )


@observe(name="create_support_ticket")
def create_support_ticket(request: ActionRequest) -> ActionResult:
    created = _tickets.create(
        order_id=request.order_id,
        customer_id=request.customer_id,
        issue_type=request.issue_type,
        summary=str(request.parameters.get("summary", "Support review requested.")),
        priority=str(request.parameters.get("priority", "medium")),
        assigned_queue=str(request.parameters.get("assigned_queue", "general_support")),
        expected_response_time=str(
            request.parameters.get("expected_response_time", "within 2 hours")
        ),
        policy_id=request.policy_id,
        policy_version=request.policy_version,
        source_action=request.action_name,
        idempotency_key=request.idempotency_key,
    )
    return ActionResult(
        status="succeeded",
        action_name=request.action_name,
        message="Support ticket created.",
        data=created,
    )


@observe(name="log_delivery_issue")
def log_delivery_issue(request: ActionRequest) -> ActionResult:
    request.parameters.setdefault("assigned_queue", "delivery_support")
    request.parameters.setdefault("summary", "Delivery issue logged for review.")
    return create_support_ticket(request)


@observe(name="initiate_refund")
def initiate_refund(request: ActionRequest) -> ActionResult:
    if not request.order_id:
        return ActionResult(
            status="failed",
            action_name=request.action_name,
            message="Order ID is required.",
            error="order_id_missing",
        )
    amount = request.parameters.get("amount")
    update = _orders.update_refund(
        request.order_id,
        refund_status="pending",
        payment_status="Refund Pending",
        timeline="3-5 business days",
    )
    if update.get("status") != "updated":
        return ActionResult(
            status="failed",
            action_name=request.action_name,
            message="Refund could not be initiated.",
            data=update,
            error=update.get("status"),
        )
    return ActionResult(
        status="succeeded",
        action_name=request.action_name,
        message="Refund initiation recorded.",
        data={"amount": amount, **update},
    )


@observe(name="approve_replacement")
def approve_replacement(request: ActionRequest) -> ActionResult:
    # Demo implementation records the approved replacement as a ticket.
    request.parameters.setdefault("assigned_queue", "replacement_fulfilment")
    request.parameters.setdefault("summary", "Replacement approved after human review.")
    return create_support_ticket(request)


WRITE_ACTIONS: Dict[str, Callable[[ActionRequest], ActionResult]] = {
    "submit_cancellation_request": submit_cancellation_request,
    "create_support_ticket": create_support_ticket,
    "log_delivery_issue": log_delivery_issue,
    "initiate_refund": initiate_refund,
    "approve_replacement": approve_replacement,
}


def execute_write_action(request: ActionRequest) -> ActionResult:
    # Defense in depth: orchestration mistakes must not bypass approval gates.
    if request.customer_confirmation_required and not request.customer_confirmed:
        return ActionResult(
            status="failed",
            action_name=request.action_name,
            message="Customer confirmation is required before this action can run.",
            error="customer_confirmation_missing",
        )

    if request.human_review_required:
        review = _reviews.get(request.human_review_id or "")
        if not review or review.status not in {"approved", "edited"}:
            return ActionResult(
                status="failed",
                action_name=request.action_name,
                message="An approved human review is required before this action can run.",
                error="human_approval_missing",
            )

    existing = _existing_result(request)
    if existing:
        return existing

    if request.action_name not in WRITE_ACTIONS:
        return ActionResult(
            status="not_required",
            action_name=request.action_name,
            message="No write operation is required for this action.",
        )

    if not _start(request):
        existing = _existing_result(request)
        if existing:
            return existing
        return ActionResult(
            status="failed",
            action_name=request.action_name,
            message="Action could not acquire its idempotency record.",
            error="idempotency_conflict",
        )

    try:
        result = WRITE_ACTIONS[request.action_name](request)
    except Exception as exc:
        result = ActionResult(
            status="failed",
            action_name=request.action_name,
            message="The action failed unexpectedly.",
            error=f"{type(exc).__name__}: {exc}",
        )
    return _finish(request, result)
