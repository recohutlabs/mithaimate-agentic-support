from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, Optional

from support_bot.persistence.db import Database


class AuditRepository:
    def __init__(self, database: Database | None = None) -> None:
        self.database = database or Database()

    def log(
        self,
        event_type: str,
        payload: Dict[str, Any],
        *,
        thread_id: str | None = None,
        conversation_id: str | None = None,
        customer_id: str | None = None,
        order_id: str | None = None,
        policy_id: str | None = None,
        policy_version: str | None = None,
    ) -> None:
        with self.database.connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (
                    event_type, thread_id, conversation_id, customer_id,
                    order_id, policy_id, policy_version, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_type,
                    thread_id,
                    conversation_id,
                    customer_id,
                    order_id,
                    policy_id,
                    policy_version,
                    json.dumps(payload, ensure_ascii=False, default=str),
                ),
            )

    def get_action_execution(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        with self.database.connect() as conn:
            row = conn.execute(
                "SELECT * FROM action_executions WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["request"] = json.loads(result.pop("request_json"))
        result["result"] = (
            json.loads(result.pop("result_json")) if result.get("result_json") else None
        )
        return result

    def start_action(self, idempotency_key: str, action_name: str, request: Dict[str, Any]) -> bool:
        with self.database.connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO action_executions (
                        idempotency_key, action_name, status, request_json
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        idempotency_key,
                        action_name,
                        "started",
                        json.dumps(request, ensure_ascii=False, default=str),
                    ),
                )
                return True
            except sqlite3.IntegrityError:
                return False

    def complete_action(
        self,
        idempotency_key: str,
        status: str,
        result: Dict[str, Any],
    ) -> None:
        with self.database.connect() as conn:
            conn.execute(
                """
                UPDATE action_executions
                SET status = ?, result_json = ?, updated_at = CURRENT_TIMESTAMP
                WHERE idempotency_key = ?
                """,
                (
                    status,
                    json.dumps(result, ensure_ascii=False, default=str),
                    idempotency_key,
                ),
            )
