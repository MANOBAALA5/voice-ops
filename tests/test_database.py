import sqlite3

import pytest

from app.database import LedgerRepository
from app.schemas import ActionVerdict, AuditEntry


def test_ledger_emi_reschedule_and_policy_guards(tmp_path):
    repo = LedgerRepository(db_path=str(tmp_path / "test_ledger.db"))
    repo.seed_demo_data()

    updated = repo.reschedule_emi("CUST-101", 7)
    assert updated["reschedule_count"] == 1

    with pytest.raises(ValueError, match="between 1 and 15 days"):
        repo.reschedule_emi("CUST-101", 20)

    with pytest.raises(PermissionError, match="Maximum EMI reschedule limit"):
        repo.reschedule_emi("CUST-103", 5)


def test_ledger_acid_rollback_and_audit_trail(tmp_path):
    repo = LedgerRepository(db_path=str(tmp_path / "test_acid.db"))
    repo.seed_demo_data()

    with pytest.raises(sqlite3.IntegrityError), repo.transaction() as conn:
        conn.execute("UPDATE customers SET reschedule_count = 99 WHERE customer_id = 'CUST-101';")
        conn.execute("UPDATE customers SET emi_amount_inr = -500 WHERE customer_id = 'CUST-101';")

    customer = repo.get_customer("CUST-101")
    assert customer is not None
    assert customer["reschedule_count"] == 0
    assert customer["emi_amount_inr"] == 4500.0

    dispute = repo.create_dispute("CUST-102", "TXN-998877", 12800.0, "Duplicate UPI debit")
    assert dispute["status"] == "OPEN"

    verdict = ActionVerdict(
        intent="payment_dispute",
        approved=True,
        requires_hitl=True,
        tool_name="create_dispute",
        tool_args={"dispute_id": dispute["dispute_id"]},
        policy_citation="RBI Digital Payments Ombudsman Guideline 3.1",
        spoken_response="I have logged your dispute and routed it for supervisor review.",
    )
    audit_id = repo.record_audit(
        AuditEntry(
            session_id="sess-99",
            customer_id="CUST-102",
            action_type="payment_dispute",
            amount_inr=12800.0,
            verdict=verdict,
        )
    )
    assert len(audit_id) > 0