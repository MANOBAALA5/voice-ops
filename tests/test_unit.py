import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings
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

    # Empty buffer must fail
    with pytest.raises(ValidationError):
        AudioChunk(session_id="sess-01", sequence_id=2, pcm_bytes=b"")

    # Odd-byte buffer (corrupted PCM16 frame) must fail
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