from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping

from support_bot.persistence.db import Database


class ConversationStore:
    def __init__(self, database: Database | None = None) -> None:
        self.database = database or Database()

    def ensure_conversation(self, conversation_id: str, customer_id: str | None = None) -> None:
        with self.database.connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (conversation_id, customer_id)
                VALUES (?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    customer_id = COALESCE(excluded.customer_id, conversations.customer_id),
                    updated_at = CURRENT_TIMESTAMP
                """,
                (conversation_id, customer_id),
            )

    def append_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: Dict[str, Any] | None = None,
    ) -> None:
        self.ensure_conversation(conversation_id)
        with self.database.connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_messages (
                    conversation_id, role, content, metadata_json
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    json.dumps(metadata or {}, ensure_ascii=False, default=str),
                ),
            )

    def get_messages(self, conversation_id: str, limit: int = 30) -> List[Dict[str, str]]:
        with self.database.connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM (
                    SELECT id, role, content
                    FROM conversation_messages
                    WHERE conversation_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) ORDER BY id ASC
                """,
                (conversation_id, limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in rows]

    def update_context(
        self,
        conversation_id: str,
        *,
        customer_id: str | None = None,
        active_order_id: str | None = None,
        active_ticket_id: str | None = None,
        active_issue_type: str | None = None,
        summary: str | None = None,
    ) -> None:
        self.ensure_conversation(conversation_id, customer_id)
        with self.database.connect() as conn:
            conn.execute(
                """
                UPDATE conversations SET
                    customer_id = COALESCE(?, customer_id),
                    active_order_id = COALESCE(?, active_order_id),
                    active_ticket_id = COALESCE(?, active_ticket_id),
                    active_issue_type = COALESCE(?, active_issue_type),
                    summary = COALESCE(?, summary),
                    updated_at = CURRENT_TIMESTAMP
                WHERE conversation_id = ?
                """,
                (
                    customer_id,
                    active_order_id,
                    active_ticket_id,
                    active_issue_type,
                    summary,
                    conversation_id,
                ),
            )

    def set_active_case(
        self,
        conversation_id: str,
        *,
        thread_id: str,
        pending_type: str | None = None,
        pending_payload: Mapping[str, Any] | None = None,
    ) -> None:
        self.ensure_conversation(conversation_id)
        with self.database.connect() as conn:
            conn.execute(
                """
                UPDATE conversations SET
                    active_case_thread_id = ?,
                    pending_interrupt_type = ?,
                    pending_interrupt_json = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE conversation_id = ?
                """,
                (
                    thread_id,
                    pending_type,
                    json.dumps(dict(pending_payload or {}), ensure_ascii=False, default=str)
                    if pending_payload is not None
                    else None,
                    conversation_id,
                ),
            )

    def clear_active_case(self, conversation_id: str) -> None:
        self.ensure_conversation(conversation_id)
        with self.database.connect() as conn:
            conn.execute(
                """
                UPDATE conversations SET
                    active_case_thread_id = NULL,
                    pending_interrupt_type = NULL,
                    pending_interrupt_json = NULL,
                    updated_at = CURRENT_TIMESTAMP
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            )

    def get_context(self, conversation_id: str) -> Dict[str, Any]:
        with self.database.connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        if not row:
            return {}
        result = dict(row)
        raw = result.get("pending_interrupt_json")
        try:
            result["pending_interrupt"] = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            result["pending_interrupt"] = None
        return result
