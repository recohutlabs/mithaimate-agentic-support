from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Dict, Optional

from support_bot.hitl.review_models import HumanReview, HumanReviewResponse
from support_bot.persistence.db import Database


class HumanReviewService:
    def __init__(self, database: Database | None = None) -> None:
        self.database = database or Database()

    @staticmethod
    def make_review_key(
        thread_id: str,
        case_id: str,
        proposed_action: str,
        order_id: str | None,
        policy_id: str,
        policy_version: str,
    ) -> str:
        raw = "|".join(
            [thread_id, case_id, proposed_action, order_id or "", policy_id, policy_version]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def create_or_get(
        self,
        *,
        thread_id: str,
        case_id: str,
        conversation_id: str | None,
        customer_id: str | None,
        order_id: str | None,
        issue_type: str,
        proposed_action: str,
        policy_id: str,
        policy_version: str,
        confidence: float,
        criticality: str,
        reason: str,
        facts: Dict[str, Any],
    ) -> HumanReview:
        review_key = self.make_review_key(
            thread_id,
            case_id,
            proposed_action,
            order_id,
            policy_id,
            policy_version,
        )
        with self.database.connect() as conn:
            existing = conn.execute(
                "SELECT * FROM hitl_reviews WHERE review_key = ?",
                (review_key,),
            ).fetchone()
            if existing:
                return self._row_to_model(dict(existing))

            review_id = f"REV-{uuid.uuid4().hex[:10].upper()}"
            conn.execute(
                """
                INSERT INTO hitl_reviews (
                    review_id, review_key, thread_id, conversation_id,
                    customer_id, order_id, issue_type, proposed_action,
                    policy_id, policy_version, confidence, criticality,
                    reason, facts_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    review_key,
                    thread_id,
                    conversation_id,
                    customer_id,
                    order_id,
                    issue_type,
                    proposed_action,
                    policy_id,
                    policy_version,
                    confidence,
                    criticality,
                    reason,
                    json.dumps(facts, ensure_ascii=False, default=str),
                    "pending",
                ),
            )
            row = conn.execute(
                "SELECT * FROM hitl_reviews WHERE review_id = ?",
                (review_id,),
            ).fetchone()
        return self._row_to_model(dict(row))

    def get(self, review_id: str) -> Optional[HumanReview]:
        with self.database.connect() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_reviews WHERE review_id = ?",
                (review_id,),
            ).fetchone()
        return self._row_to_model(dict(row)) if row else None

    def list(self, status: str | None = None, limit: int = 50) -> list[HumanReview]:
        query = "SELECT * FROM hitl_reviews"
        params: list[Any] = []
        if status:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.database.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_model(dict(row)) for row in rows]

    def list_for_conversation(
        self,
        conversation_id: str,
        status: str | None = None,
        limit: int = 50,
    ) -> list[HumanReview]:
        query = "SELECT * FROM hitl_reviews WHERE conversation_id = ?"
        params: list[Any] = [conversation_id]
        if status:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.database.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_model(dict(row)) for row in rows]

    def apply_response(
        self,
        review_id: str,
        response: HumanReviewResponse,
    ) -> HumanReview:
        status_map = {
            "approve": "approved",
            "reject": "rejected",
            "request_info": "needs_customer_info",
            "edit": "edited",
        }
        with self.database.connect() as conn:
            conn.execute(
                """
                UPDATE hitl_reviews SET
                    status = ?, reviewer_id = ?, reviewer_decision = ?,
                    reviewer_note = ?, edited_action = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE review_id = ?
                """,
                (
                    status_map[response.decision],
                    response.reviewer_id,
                    response.decision,
                    response.note or response.question_for_customer,
                    response.edited_action,
                    review_id,
                ),
            )
            row = conn.execute(
                "SELECT * FROM hitl_reviews WHERE review_id = ?",
                (review_id,),
            ).fetchone()
        if not row:
            raise KeyError(f"Review not found: {review_id}")
        return self._row_to_model(dict(row))

    @staticmethod
    def _row_to_model(row: Dict[str, Any]) -> HumanReview:
        return HumanReview(
            review_id=row["review_id"],
            review_key=row["review_key"],
            thread_id=row["thread_id"],
            conversation_id=row.get("conversation_id"),
            customer_id=row.get("customer_id"),
            order_id=row.get("order_id"),
            issue_type=row.get("issue_type") or "unknown",
            proposed_action=row["proposed_action"],
            policy_id=row.get("policy_id") or "unknown",
            policy_version=row.get("policy_version") or "",
            confidence=float(row.get("confidence") or 0.0),
            criticality=row.get("criticality") or "unknown",
            reason=row.get("reason") or "",
            facts=json.loads(row.get("facts_json") or "{}"),
            status=row.get("status") or "pending",
            reviewer_id=row.get("reviewer_id"),
            reviewer_decision=row.get("reviewer_decision"),
            reviewer_note=row.get("reviewer_note"),
            edited_action=row.get("edited_action"),
        )
