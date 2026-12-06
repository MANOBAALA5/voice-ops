import math
import re
import struct
from collections.abc import AsyncIterator, Callable

import edge_tts
import numpy as np
from faster_whisper import WhisperModel

from app.core.config import Settings, get_settings
from app.schemas import AudioChunk, ConversationPhase, TurnState


class SileroONNXEstimator:
    """CPU ONNX neural voice activity detector operating on 30ms (480-sample) 16kHz frames."""

    def __init__(self, sample_rate: int = 16000) -> None:
        from silero_vad import load_silero_vad

        self.sample_rate = sample_rate
        self.model = load_silero_vad(onnx=True)

    def reset_states(self) -> None:
        self.model.reset_states()

    def __call__(self, pcm_bytes: bytes) -> float:
        audio_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        if audio_int16.size == 0:
            return 0.0

        # Silero VAD v5 expects 512 samples @ 16kHz (32ms); pad 480-sample (30ms) frames cleanly
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        if audio_float32.size < 512:
            audio_float32 = np.pad(audio_float32, (0, 512 - audio_float32.size))
        elif audio_float32.size > 512:
            audio_float32 = audio_float32[:512]

        import torch

        with torch.no_grad():
            prob = self.model(torch.from_numpy(audio_float32), self.sample_rate).item()
        return round(float(prob), 4)


class VADStateMachine:
    """30ms PCM16 energy/probability detector tracking speech onset, silence end-of-turn, and barge-in."""

    def __init__(
        self,
        threshold: float = 0.65,
        barge_in_frames: int = 3,
        silence_frames_to_commit: int = 12,
        prob_estimator: Callable[[bytes], float] | None = None,
    ) -> None:
        self.threshold = threshold
        self.barge_in_frames = barge_in_frames
        self.silence_frames_to_commit = silence_frames_to_commit
        self._prob_estimator = prob_estimator or self._rms_speech_probability
        self.consecutive_speech = 0
        self.consecutive_silence = 0
        self.has_captured_speech = False

    @staticmethod
    def _rms_speech_probability(pcm_bytes: bytes) -> float:
        """Fast $0 CPU fallback estimator mapping normalized PCM16 RMS energy to [0.0, 1.0]."""
        sample_count = len(pcm_bytes) // 2
        if sample_count == 0:
            return 0.0
        samples = struct.unpack(f"<{sample_count}h", pcm_bytes)
        mean_sq = sum(s * s for s in samples) / sample_count
        rms = math.sqrt(mean_sq) / 32768.0
        return min(1.0, round(rms * 8.0, 4))

    def process_chunk(self, chunk: AudioChunk, turn: TurnState) -> tuple[TurnState, str | None]:
        """Evaluates one 30ms frame and returns (updated_turn, event_signal)."""
        prob = self._prob_estimator(chunk.pcm_bytes)
        is_speech = prob >= self.threshold
        event: str | None = None

        if is_speech:
            self.consecutive_speech += 1
            self.consecutive_silence = 0
            self.has_captured_speech = True

            # Barge-in trigger: 3 consecutive speech frames (90ms) while assistant is speaking
            if (
                turn.phase == ConversationPhase.SPEAKING
                and self.consecutive_speech >= self.barge_in_frames
            ):
                turn.phase = ConversationPhase.INTERRUPTED
                event = "BARGE_IN_CLEAR"
        else:
            self.consecutive_speech = 0
            if self.has_captured_speech:
                self.consecutive_silence += 1
                if self.consecutive_silence >= self.silence_frames_to_commit:
                    turn.phase = ConversationPhase.PROCESSING
                    self.has_captured_speech = False
                    self.consecutive_silence = 0
                    event = "END_OF_TURN"

        turn.speech_prob = prob
        turn.consecutive_speech_frames = self.consecutive_speech
        return turn, event


class SentenceStreamChunker:
    """Buffers streaming LLM tokens and yields complete sentences immediately for low TTFA."""

    _BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")

    def __init__(self) -> None:
        self._buffer = ""

    def push(self, token: str) -> list[str]:
        self._buffer += token
        parts = self._BOUNDARY_RE.split(self._buffer)
        if len(parts) <= 1:
            return []
        self._buffer = parts[-1]
        return [s.strip() for s in parts[:-1] if s.strip()]

    def flush(self) -> str | None:
        rem = self._buffer.strip()
        self._buffer = ""
        return rem or None


class AudioPipeline:
    """CPU-optimized streaming Ear (Silero VAD + Faster-Whisper INT8) & Mouth (Edge-TTS)."""

    def __init__(
        self,
        settings: Settings | None = None,
        lazy_load_stt: bool = True,
        use_neural_vad: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        estimator: Callable[[bytes], float] | None = None
        if use_neural_vad:
            try:
                estimator = SileroONNXEstimator(sample_rate=self.settings.audio_sample_rate)
            except (ImportError, OSError, RuntimeError, ValueError):
                estimator = None  # Graceful fallback to RMS energy estimator

        self.vad = VADStateMachine(
            threshold=self.settings.vad_threshold,
            prob_estimator=estimator,
        )
        self._whisper: WhisperModel | None = None
        if not lazy_load_stt:
            self._load_whisper()

    def _load_whisper(self) -> WhisperModel:
        if self._whisper is None:
            self._whisper = WhisperModel(
                self.settings.whisper_model_size,
                device="cpu",
                compute_type=self.settings.whisper_compute_type,
                cpu_threads=self.settings.whisper_cpu_threads,
            )
        return self._whisper

    def transcribe_pcm(self, pcm_bytes: bytes) -> str:
        """Transcribes accumulated 16kHz PCM16 mono bytes using INT8 Whisper on CPU."""
        if not pcm_bytes:
            return ""
        audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        model = self._load_whisper()
        segments, _ = model.transcribe(audio_np, beam_size=1, language="en")
        return " ".join(seg.text.strip() for seg in segments).strip()

    async def synthesize_stream(
        self, text: str, voice: str = "en-IN-NeerjaNeural"
    ) -> AsyncIterator[bytes]:
        """Streams MP3 audio bytes from Edge-TTS as soon as chunks arrive."""
        if not text.strip():
            return
        communicate = edge_tts.Communicate(text=text, voice=voice)
        async for message in communicate.stream():
            if message["type"] == "audio" and message.get("data"):
                yield message["data"]