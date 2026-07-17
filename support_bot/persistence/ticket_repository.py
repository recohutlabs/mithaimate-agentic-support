from __future__ import annotations

import uuid
from typing import Any, Dict, Optional

from support_bot.persistence.db import Database


class TicketRepository:
    def __init__(self, database: Database | None = None) -> None:
        self.database = database or Database()

    def create(
        self,
        *,
        order_id: str | None,
        customer_id: str | None,
        issue_type: str,
        summary: str,
        priority: str,
        assigned_queue: str,
        expected_response_time: str,
        policy_id: str,
        policy_version: str,
        source_action: str,
        idempotency_key: str,
    ) -> Dict[str, Any]:
        with self.database.connect() as conn:
            existing = conn.execute(
                "SELECT * FROM tickets WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing:
                return {"status": "existing", "ticket": dict(existing)}

            safe_order_id = (order_id or "UNKNOWN").upper()
            ticket_id = f"TKT-{safe_order_id}-{uuid.uuid4().hex[:6].upper()}"
            conn.execute(
                """
                INSERT INTO tickets (
                    ticket_id, order_id, customer_id, issue_type, summary,
                    status, priority, assigned_queue, expected_response_time,
                    policy_id, policy_version, source_action, idempotency_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id, order_id, customer_id, issue_type, summary,
                    "created", priority, assigned_queue, expected_response_time,
                    policy_id, policy_version, source_action, idempotency_key,
                ),
            )
            row = conn.execute(
                "SELECT * FROM tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
        return {"status": "created", "ticket": dict(row)}

    def get(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        normalized = (ticket_id or "").strip().upper()
        if not normalized:
            return None
        with self.database.connect() as conn:
            row = conn.execute(
                "SELECT * FROM tickets WHERE ticket_id = ?",
                (normalized,),
            ).fetchone()
        return dict(row) if row else None

    def update_status(self, ticket_id: str, status: str) -> Optional[Dict[str, Any]]:
        normalized = ticket_id.strip().upper()
        with self.database.connect() as conn:
            conn.execute(
                """
                UPDATE tickets SET status = ?, updated_at = CURRENT_TIMESTAMP
                WHERE ticket_id = ?
                """,
                (status, normalized),
            )
            row = conn.execute(
                "SELECT * FROM tickets WHERE ticket_id = ?",
                (normalized,),
            ).fetchone()
        return dict(row) if row else None
