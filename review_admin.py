"""Demo reviewer CLI for listing and resuming HITL cases.

Examples:
    python review_admin.py list
    python review_admin.py approve REV-ABC123 "Approved after verification"
    python review_admin.py reject REV-ABC123 "Not eligible"
    python review_admin.py request-info REV-ABC123 "Please share a product photo"
    python review_admin.py edit REV-ABC123 initiate_refund
"""
from __future__ import annotations

import argparse
import json

from langgraph.types import Command

from support_bot.graph import get_graph
from support_bot.hitl.review_service import HumanReviewService


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list")
    list_parser.add_argument("--status", default="pending")

    for name in ["approve", "reject"]:
        command = sub.add_parser(name)
        command.add_argument("review_id")
        command.add_argument("note", nargs="?", default="")

    info = sub.add_parser("request-info")
    info.add_argument("review_id")
    info.add_argument("question")

    edit = sub.add_parser("edit")
    edit.add_argument("review_id")
    edit.add_argument("action")
    edit.add_argument("--note", default="")

    args = parser.parse_args()
    service = HumanReviewService()

    if args.command == "list":
        reviews = service.list(status=args.status)
        for review in reviews:
            print(json.dumps(review.model_dump(), indent=2, default=str))
        return

    review = service.get(args.review_id)
    if not review:
        raise SystemExit(f"Review not found: {args.review_id}")

    if args.command == "approve":
        payload = {"decision": "approve", "reviewer_id": "cli-reviewer", "note": args.note}
    elif args.command == "reject":
        payload = {"decision": "reject", "reviewer_id": "cli-reviewer", "note": args.note}
    elif args.command == "request-info":
        payload = {
            "decision": "request_info",
            "reviewer_id": "cli-reviewer",
            "question_for_customer": args.question,
        }
    else:
        payload = {
            "decision": "edit",
            "reviewer_id": "cli-reviewer",
            "edited_action": args.action,
            "note": args.note,
        }

    graph = get_graph()
    config = {"configurable": {"thread_id": review.thread_id}}
    result = graph.invoke(Command(resume=payload), config=config)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
