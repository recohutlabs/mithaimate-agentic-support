from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

from support_bot.persistence.db import Database


class OrderRepository:
    def __init__(self, database: Database | None = None) -> None:
        self.database = database or Database()

    def get(self, order_id: str) -> Optional[Dict[str, Any]]:
        normalized = (order_id or "").strip().upper()
        if not normalized:
            return None
        with self.database.connect() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (normalized,),
            ).fetchone()
        return dict(row) if row else None

    def list_for_customer(self, customer_id: str, limit: int = 10) -> list[Dict[str, Any]]:
        with self.database.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM orders
                WHERE customer_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (customer_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_status(
        self,
        order_id: str,
        new_status: str,
        *,
        expected_statuses: Iterable[str] | None = None,
    ) -> Dict[str, Any]:
        normalized = order_id.strip().upper()
        with self.database.connect() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (normalized,),
            ).fetchone()
            if not row:
                return {"status": "not_found", "order_id": normalized}

            current = dict(row)
            expected = {item.strip().lower() for item in (expected_statuses or [])}
            if expected and str(current["order_status"]).strip().lower() not in expected:
                return {
                    "status": "precondition_failed",
                    "order_id": normalized,
                    "current_order_status": current["order_status"],
                    "expected_statuses": sorted(expected),
                }

            conn.execute(
                """
                UPDATE orders
                SET order_status = ?, updated_at = CURRENT_TIMESTAMP
                WHERE order_id = ?
                """,
                (new_status, normalized),
            )
            updated = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (normalized,),
            ).fetchone()
        return {"status": "updated", "order": dict(updated)}

    def update_refund(
        self,
        order_id: str,
        refund_status: str,
        payment_status: str,
        timeline: str | None,
    ) -> Dict[str, Any]:
        normalized = order_id.strip().upper()
        with self.database.connect() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (normalized,),
            ).fetchone()
            if not row:
                return {"status": "not_found", "order_id": normalized}
            conn.execute(
                """
                UPDATE orders
                SET refund_status = ?, payment_status = ?,
                    refund_expected_timeline = ?, updated_at = CURRENT_TIMESTAMP
                WHERE order_id = ?
                """,
                (refund_status, payment_status, timeline, normalized),
            )
            updated = conn.execute(
                "SELECT * FROM orders WHERE order_id = ?",
                (normalized,),
            ).fetchone()
        return {"status": "updated", "order": dict(updated)}
