import sqlite3

import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.database import LedgerRepository
from app.schemas import (
    ActionVerdict,
    AudioChunk,
    AuditEntry,
    ConversationPhase,
    TurnState,
)


@pytest.fixture(autouse=True)
def clear_settings_cache():
    """Ensure @lru_cache on get_settings() is cleared before and after every test."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_settings_gemini_defaults_and_immutability(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    settings = get_settings()
    assert settings.llm_provider == "gemini"
    assert settings.primary_gemini_model == "gemini-2.5-flash"
    assert settings.audio_sample_rate == 16000

    with pytest.raises(ValidationError):
        settings.audio_sample_rate = 24000


def test_settings_fail_fast_missing_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="OPENAI_API_KEY is required"):
        Settings(_env_file=None)


def test_audio_chunk_pcm_validation():
    valid_chunk = AudioChunk(session_id="sess-01", sequence_id=1, pcm_bytes=b"\x00\x01" * 480)
    assert len(valid_chunk.pcm_bytes) == 960

    with pytest.raises(ValidationError):
        AudioChunk(session_id="sess-01", sequence_id=2, pcm_bytes=b"")

    with pytest.raises(ValidationError):
        AudioChunk(session_id="sess-01", sequence_id=3, pcm_bytes=b"\x00\x01\x02")


def test_turn_state_and_audit_entry_contracts():
    turn = TurnState(session_id="sess-01", speech_prob=0.82, consecutive_speech_frames=3)
    assert turn.phase == ConversationPhase.LISTENING

    verdict = ActionVerdict(
        intent="emi_reschedule",
        approved=True,
        requires_hitl=False,
        tool_name="reschedule_emi",
        tool_args={"customer_id": "CUST-101", "days": 7},
        policy_citation="RBI Fair Practices Code Sec 4.2",
        spoken_response="I have rescheduled your EMI due date by 7 days.",
    )
    audit = AuditEntry(
        session_id="sess-01",
        customer_id="CUST-101",
        action_type="emi_reschedule",
        amount_inr=4500.0,
        verdict=verdict,
    )
    assert audit.verdict.approved is True
    assert audit.amount_inr == 4500.0


def test_ledger_emi_reschedule_and_policy_guards(tmp_path):
    db_file = str(tmp_path / "test_ledger.db")
    repo = LedgerRepository(db_path=db_file)
    repo.seed_demo_data()

    # CUST-101 starts with reschedule_count=0 -> valid 7-day shift succeeds
    updated = repo.reschedule_emi("CUST-101", 7)
    assert updated["reschedule_count"] == 1

    # Shift > 15 days violates policy
    with pytest.raises(ValueError, match="between 1 and 15 days"):
        repo.reschedule_emi("CUST-101", 20)

    # CUST-103 already has reschedule_count=2 -> third reschedule blocked
    with pytest.raises(PermissionError, match="Maximum EMI reschedule limit"):
        repo.reschedule_emi("CUST-103", 5)


def test_ledger_acid_rollback_and_audit_trail(tmp_path):
    db_file = str(tmp_path / "test_acid.db")
    repo = LedgerRepository(db_path=db_file)
    repo.seed_demo_data()

    # Force a mid-transaction failure and verify ROLLBACK leaves count untouched
    with pytest.raises(sqlite3.IntegrityError), repo.transaction() as conn:
        conn.execute(
            "UPDATE customers SET reschedule_count = 99 WHERE customer_id = 'CUST-101';"
        )
        # Violate CHECK (emi_amount_inr >= 0) to trigger rollback
        conn.execute(
            "UPDATE customers SET emi_amount_inr = -500 WHERE customer_id = 'CUST-101';"
        )

    customer = repo.get_customer("CUST-101")
    assert customer is not None
    assert customer["reschedule_count"] == 0
    assert customer["emi_amount_inr"] == 4500.0

    # Verify dispute creation + immutable audit log persistence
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