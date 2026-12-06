import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.config import get_settings
from app.schemas import AuditEntry


class LedgerRepository:
    """Repository Pattern encapsulating ACID SQLite transactions for customer EMI & audit ledgers."""

    def __init__(self, db_path: str | None = None) -> None:
        if db_path is not None:
            self.db_path = db_path
        else:
            raw_url = get_settings().database_url
            self.db_path = raw_url.replace("sqlite:///", "", 1)

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._init_schema()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Provides an atomic ACID transaction with automatic COMMIT or ROLLBACK."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            conn.execute("BEGIN;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS customers (
                    customer_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    loan_id TEXT NOT NULL UNIQUE,
                    emi_amount_inr REAL NOT NULL CHECK (emi_amount_inr >= 0),
                    next_due_date TEXT NOT NULL,
                    reschedule_count INTEGER NOT NULL DEFAULT 0 CHECK (reschedule_count >= 0),
                    status TEXT NOT NULL DEFAULT 'ACTIVE'
                );

                CREATE TABLE IF NOT EXISTS disputes (
                    dispute_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    transaction_ref TEXT NOT NULL,
                    amount_inr REAL NOT NULL CHECK (amount_inr > 0),
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    audit_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    customer_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    amount_inr REAL NOT NULL,
                    intent TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    requires_hitl INTEGER NOT NULL,
                    policy_citation TEXT NOT NULL,
                    spoken_response TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def seed_demo_data(self) -> None:
        """Idempotently inserts realistic Indian FinTech accounts for local testing & demos."""
        base_due = (datetime.now(UTC) + timedelta(days=5)).date().isoformat()
        demo_customers = [
            ("CUST-101", "Arjun Sharma", "+91-98401-11223", "LN-8801", 4500.0, base_due, 0, "ACTIVE"),
            ("CUST-102", "Priya Nair", "+91-98402-44556", "LN-8802", 12800.0, base_due, 1, "ACTIVE"),
            ("CUST-103", "Karthik Iyer", "+91-98403-77889", "LN-8803", 25000.0, base_due, 2, "DELINQUENT"),
        ]
        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO customers (
                    customer_id, full_name, phone, loan_id,
                    emi_amount_inr, next_due_date, reschedule_count, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                demo_customers,
            )

    def get_customer(self, customer_id: str) -> dict[str, Any] | None:
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM customers WHERE customer_id = ?;",
                (customer_id,),
            ).fetchone()
            return dict(row) if row else None

    def reschedule_emi(self, customer_id: str, shift_days: int) -> dict[str, Any]:
        """Atomically shifts a customer's EMI due date if within policy limits (max 2 reschedules, <= 15 days)."""
        if not 1 <= shift_days <= 15:
            raise ValueError("EMI due date can only be shifted between 1 and 15 days.")

        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM customers WHERE customer_id = ?;",
                (customer_id,),
            ).fetchone()
            if row is None:
                raise LookupError(f"Customer '{customer_id}' not found.")
            if row["reschedule_count"] >= 2:
                raise PermissionError("Maximum EMI reschedule limit (2) already reached.")

            current_due = datetime.fromisoformat(row["next_due_date"]).date()
            updated_due = (current_due + timedelta(days=shift_days)).isoformat()

            conn.execute(
                """
                UPDATE customers
                SET next_due_date = ?, reschedule_count = reschedule_count + 1
                WHERE customer_id = ?;
                """,
                (updated_due, customer_id),
            )
            updated = conn.execute(
                "SELECT * FROM customers WHERE customer_id = ?;",
                (customer_id,),
            ).fetchone()
            return dict(updated)

    def create_dispute(
        self, customer_id: str, transaction_ref: str, amount_inr: float, reason: str
    ) -> dict[str, Any]:
        """Atomically opens a payment dispute ticket linked to a valid customer."""
        if amount_inr <= 0:
            raise ValueError("Dispute amount must be greater than zero.")

        dispute_id = f"DSP-{uuid4().hex[:8].upper()}"
        created_at = datetime.now(UTC).isoformat()

        with self.transaction() as conn:
            customer = conn.execute(
                "SELECT customer_id FROM customers WHERE customer_id = ?;",
                (customer_id,),
            ).fetchone()
            if customer is None:
                raise LookupError(f"Customer '{customer_id}' not found.")

            conn.execute(
                """
                INSERT INTO disputes (
                    dispute_id, customer_id, transaction_ref, amount_inr, reason, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'OPEN', ?);
                """,
                (dispute_id, customer_id, transaction_ref, amount_inr, reason, created_at),
            )
            row = conn.execute(
                "SELECT * FROM disputes WHERE dispute_id = ?;",
                (dispute_id,),
            ).fetchone()
            return dict(row)
    def approve_dispute(self, dispute_id: str) -> dict[str, Any]:
        """Atomically transitions an OPEN dispute to APPROVED_BY_SUPERVISOR."""
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM disputes WHERE dispute_id = ?;",
                (dispute_id,),
            ).fetchone()
            if row is None:
                raise LookupError(f"Dispute '{dispute_id}' not found.")

            conn.execute(
                "UPDATE disputes SET status = 'APPROVED_BY_SUPERVISOR' WHERE dispute_id = ?;",
                (dispute_id,),
            )
            updated = conn.execute(
                "SELECT * FROM disputes WHERE dispute_id = ?;",
                (dispute_id,),
            ).fetchone()
            return dict(updated)
        
    def record_audit(self, entry: AuditEntry) -> str:
        """Persists an immutable compliance AuditEntry into audit_logs."""
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    audit_id, session_id, customer_id, action_type, amount_inr,
                    intent, approved, requires_hitl, policy_citation, spoken_response, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    entry.audit_id,
                    entry.session_id,
                    entry.customer_id,
                    entry.action_type,
                    entry.amount_inr,
                    entry.verdict.intent,
                    int(entry.verdict.approved),
                    int(entry.verdict.requires_hitl),
                    entry.verdict.policy_citation,
                    entry.verdict.spoken_response,
                    entry.created_at.isoformat(),
                ),
            )
        return entry.audit_id