from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class ConversationPhase(str, Enum):
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    ESCALATED = "escalated"


class AudioChunk(BaseModel):
    """Represents a single 30ms PCM16 mono audio frame from the WebSocket client."""

    session_id: str = Field(..., min_length=1)
    sequence_id: int = Field(..., ge=0)
    sample_rate: int = Field(default=16000, gt=0)
    duration_ms: int = Field(default=30, ge=10, le=100)
    pcm_bytes: bytes = Field(..., description="Raw 16-bit little-endian PCM payload")
    timestamp_ms: float = Field(
        default_factory=lambda: datetime.now(UTC).timestamp() * 1000
    )

    @field_validator("pcm_bytes")
    @classmethod
    def validate_pcm_alignment(cls, value: bytes) -> bytes:
        if len(value) == 0:
            raise ValueError("AudioChunk payload cannot be empty")
        if len(value) % 2 != 0:
            raise ValueError("PCM16 audio buffer must have an even byte length")
        return value


class TurnState(BaseModel):
    """Tracks real-time full-duplex turn state, VAD barge-in, and latency telemetry."""

    session_id: str
    turn_id: str = Field(default_factory=lambda: str(uuid4()))
    phase: ConversationPhase = ConversationPhase.LISTENING
    speech_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    consecutive_speech_frames: int = Field(default=0, ge=0)
    transcript_partial: str = ""
    transcript_final: str = ""
    ttft_ms: float | None = Field(default=None, description="Time to first LLM token")
    ttfa_ms: float | None = Field(default=None, description="Time to first TTS audio byte")


class ActionVerdict(BaseModel):
    """Structured output contract enforced on LangGraph tool/guardrail decisions."""

    intent: Literal["emi_reschedule", "payment_dispute", "refund_request", "general_faq", "escalate"]
    approved: bool
    requires_hitl: bool = Field(
        default=False,
        description="True when policy threshold is exceeded and human supervisor approval is needed",
    )
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)
    policy_citation: str = Field(..., min_length=1)
    spoken_response: str = Field(..., min_length=1, max_length=500)


class AuditEntry(BaseModel):
    """Immutable compliance record written to the SQLite ledger for every executed action."""

    audit_id: str = Field(default_factory=lambda: str(uuid4()))
    session_id: str
    customer_id: str
    action_type: str
    amount_inr: float = Field(default=0.0, ge=0.0)
    verdict: ActionVerdict
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))