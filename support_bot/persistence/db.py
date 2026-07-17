from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Iterator

from support_bot.config import get_settings

_SCHEMA_LOCK = RLock()
_SCHEMA_READY: set[str] = set()


class Database:
    def __init__(self, path: str | Path | None = None) -> None:
        settings = get_settings()
        self.path = Path(path or settings.database_path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(
            self.path,
            timeout=30,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _ensure_schema(self) -> None:
        key = str(self.path)
        if key in _SCHEMA_READY:
            return
        with _SCHEMA_LOCK:
            if key in _SCHEMA_READY:
                return
            with self.connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS orders (
                        order_id TEXT PRIMARY KEY,
                        customer_name TEXT NOT NULL,
                        customer_id TEXT NOT NULL,
                        city TEXT,
                        product TEXT,
                        quantity TEXT,
                        order_status TEXT NOT NULL,
                        payment_status TEXT NOT NULL,
                        refund_status TEXT,
                        refund_expected_timeline TEXT,
                        delivery_eta TEXT,
                        delivery_partner TEXT,
                        order_value REAL DEFAULT 0,
                        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );

                    CREATE TABLE IF NOT EXISTS tickets (
                        ticket_id TEXT PRIMARY KEY,
                        order_id TEXT,
                        customer_id TEXT,
                        issue_type TEXT NOT NULL,
                        summary TEXT,
                        status TEXT NOT NULL,
                        priority TEXT NOT NULL,
                        assigned_queue TEXT,
                        expected_response_time TEXT,
                        policy_id TEXT,
                        policy_version TEXT,
                        source_action TEXT,
                        idempotency_key TEXT UNIQUE,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );

                    CREATE TABLE IF NOT EXISTS audit_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_type TEXT NOT NULL,
                        thread_id TEXT,
                        conversation_id TEXT,
                        customer_id TEXT,
                        order_id TEXT,
                        policy_id TEXT,
                        policy_version TEXT,
                        payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );

                    CREATE TABLE IF NOT EXISTS action_executions (
                        idempotency_key TEXT PRIMARY KEY,
                        action_name TEXT NOT NULL,
                        status TEXT NOT NULL,
                        request_json TEXT NOT NULL,
                        result_json TEXT,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );

                    CREATE TABLE IF NOT EXISTS conversations (
                        conversation_id TEXT PRIMARY KEY,
                        customer_id TEXT,
                        active_order_id TEXT,
                        active_ticket_id TEXT,
                        active_issue_type TEXT,
                        active_case_thread_id TEXT,
                        pending_interrupt_type TEXT,
                        pending_interrupt_json TEXT,
                        summary TEXT,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );

                    CREATE TABLE IF NOT EXISTS conversation_messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata_json TEXT,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id)
                    );

                    CREATE TABLE IF NOT EXISTS hitl_reviews (
                        review_id TEXT PRIMARY KEY,
                        review_key TEXT UNIQUE NOT NULL,
                        thread_id TEXT NOT NULL,
                        conversation_id TEXT,
                        customer_id TEXT,
                        order_id TEXT,
                        issue_type TEXT,
                        proposed_action TEXT NOT NULL,
                        policy_id TEXT,
                        policy_version TEXT,
                        confidence REAL,
                        criticality TEXT,
                        reason TEXT,
                        facts_json TEXT NOT NULL,
                        status TEXT NOT NULL,
                        reviewer_id TEXT,
                        reviewer_decision TEXT,
                        reviewer_note TEXT,
                        edited_action TEXT,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )
                self._ensure_column(conn, "conversations", "active_case_thread_id", "TEXT")
                self._ensure_column(conn, "conversations", "pending_interrupt_type", "TEXT")
                self._ensure_column(conn, "conversations", "pending_interrupt_json", "TEXT")
                self._seed_orders(conn)
            _SCHEMA_READY.add(key)

    @staticmethod
    def _ensure_column(
        conn: sqlite3.Connection,
        table: str,
        column: str,
        definition: str,
    ) -> None:
        columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    @staticmethod
    def _seed_orders(conn: sqlite3.Connection) -> None:
        count = conn.execute("SELECT COUNT(*) AS count FROM orders").fetchone()["count"]
        if count:
            return

        rows = [
            (
                "MM1024", "Rahul Sharma", "CUST-RAHUL", "Pune",
                "Diwali Gift Hamper", "1 box", "Delayed", "Paid",
                None, None, "Today by 8 PM", "Shiprocket", 1299.0,
            ),
            (
                "MM1025", "Anjali Verma", "CUST-ANJALI", "Delhi",
                "Kaju Katli", "2 kg", "Delivered", "Paid",
                None, None, "Delivered yesterday", "Delhivery", 1800.0,
            ),
            (
                "MM1026", "Amit Jain", "CUST-AMIT", "Jaipur",
                "Namkeen Combo", "3 packs", "Cancelled", "Refund Pending",
                "pending", "3-5 business days", "Not applicable", "N/A", 750.0,
            ),
            (
                "MM1027", "Priya Nair", "CUST-PRIYA", "Bengaluru",
                "Rasgulla Tin", "2 tins", "Out for Delivery", "Paid",
                None, None, "Today by 6 PM", "Xpressbees", 950.0,
            ),
            (
                "MM1028", "Mohit Verma", "CUST-MOHIT", "Mumbai",
                "Soan Papdi Gift Box", "4 boxes", "Delivered", "Paid",
                None, None, "Delivered today", "Shadowfax", 1600.0,
            ),
            (
                "MM1029", "Neha Gupta", "CUST-NEHA", "Hyderabad",
                "Motichoor Laddu", "1 kg", "Preparing", "Paid",
                None, None, "Tomorrow by 12 PM", "Not assigned yet", 820.0,
            ),
        ]
        conn.executemany(
            """
            INSERT INTO orders (
                order_id, customer_name, customer_id, city, product, quantity,
                order_status, payment_status, refund_status,
                refund_expected_timeline, delivery_eta, delivery_partner,
                order_value
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
