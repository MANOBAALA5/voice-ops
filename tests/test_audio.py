import struct

from app.audio_pipeline import SentenceStreamChunker, VADStateMachine
from app.schemas import AudioChunk, ConversationPhase, TurnState


def _make_pcm_frame(amplitude: int, samples: int = 480) -> bytes:
    return struct.pack(f"<{samples}h", *([amplitude] * samples))


def test_vad_barge_in_triggers_after_three_speech_frames():
    vad = VADStateMachine(threshold=0.65, barge_in_frames=3)
    turn = TurnState(session_id="sess-audio-1", phase=ConversationPhase.SPEAKING)
    loud_pcm = _make_pcm_frame(amplitude=12000)

    # Frame 1 & 2: below 90ms onset -> still SPEAKING
    for seq in (0, 1):
        turn, event = vad.process_chunk(
            AudioChunk(session_id="sess-audio-1", sequence_id=seq, pcm_bytes=loud_pcm),
            turn,
        )
        assert event is None
        assert turn.phase == ConversationPhase.SPEAKING

    # Frame 3 (90ms): triggers BARGE_IN_CLEAR
    turn, event = vad.process_chunk(
        AudioChunk(session_id="sess-audio-1", sequence_id=2, pcm_bytes=loud_pcm),
        turn,
    )
    assert event == "BARGE_IN_CLEAR"
    assert turn.phase == ConversationPhase.INTERRUPTED


def test_vad_end_of_turn_after_silence():
    vad = VADStateMachine(threshold=0.65, silence_frames_to_commit=3)
    turn = TurnState(session_id="sess-audio-2", phase=ConversationPhase.LISTENING)

    # 1 speech frame followed by 3 silent frames -> END_OF_TURN
    turn, _ = vad.process_chunk(
        AudioChunk(session_id="sess-audio-2", sequence_id=0, pcm_bytes=_make_pcm_frame(12000)),
        turn,
    )
    for seq in range(1, 4):
        turn, event = vad.process_chunk(
            AudioChunk(session_id="sess-audio-2", sequence_id=seq, pcm_bytes=_make_pcm_frame(0)),
            turn,
        )
    assert event == "END_OF_TURN"
    assert turn.phase == ConversationPhase.PROCESSING


def test_sentence_stream_chunker():
    chunker = SentenceStreamChunker()
    assert chunker.push("Hello Arjun, ") == []
    assert chunker.push("your EMI is due tomorrow. ") == ["Hello Arjun, your EMI is due tomorrow."]
    assert chunker.push("Would you like to reschedule?") == []
    assert chunker.flush() == "Would you like to reschedule?"