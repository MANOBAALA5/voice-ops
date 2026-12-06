import asyncio
import json
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.agent_graph import VoiceOpsAgentGraph
from app.audio_pipeline import AudioPipeline, SentenceStreamChunker
from app.core.config import get_settings
from app.database import LedgerRepository
from app.rag_engine import PolicyRAGEngine
from app.schemas import AudioChunk, ConversationPhase, TurnState

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(offline_agent: bool = False) -> FastAPI:
    settings = get_settings()
    ledger = LedgerRepository()
    ledger.seed_demo_data()
    rag = PolicyRAGEngine()
    audio = AudioPipeline(settings=settings, lazy_load_stt=True)
    agent = VoiceOpsAgentGraph(ledger=ledger, rag_engine=rag, offline_mode=offline_agent)

    app = FastAPI(title="VoiceOps AI", version="1.0.0")
    app.state.ledger = ledger
    app.state.rag = rag
    app.state.audio = audio
    app.state.agent = agent

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/health")
    async def health_check() -> dict[str, str]:
        return {
            "status": "ok",
            "environment": settings.environment,
            "llm_provider": settings.llm_provider,
        }

    @app.get("/")
    async def index():
        index_file = STATIC_DIR / "index.html"
        if index_file.exists() and index_file.stat().st_size > 0:
            return FileResponse(str(index_file))
        return JSONResponse({"service": "VoiceOps AI", "ws_endpoint": "/ws/call/{session_id}"})

    @app.get("/api/customers/{customer_id}")
    async def get_customer(customer_id: str):
        customer = ledger.get_customer(customer_id)
        if not customer:
            return JSONResponse(status_code=404, content={"error": "Customer not found"})
        return customer

    @app.websocket("/ws/call/{session_id}")
    async def call_websocket(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        turn = TurnState(session_id=session_id)
        pcm_buffer = bytearray()
        seq_counter = 0
        active_tts_task: asyncio.Task[Any] | None = None
        customer_id = websocket.query_params.get("customer_id", "CUST-101")

        async def cancel_active_speech(reason: str) -> None:
            nonlocal active_tts_task
            if active_tts_task and not active_tts_task.done():
                active_tts_task.cancel()
                with suppress(asyncio.CancelledError):
                    await active_tts_task
            active_tts_task = None
            turn.phase = ConversationPhase.INTERRUPTED
            await websocket.send_json({"event": "BARGE_IN_CLEAR", "reason": reason})

        async def run_agent_and_stream_reply(utterance: str, synthesize_audio: bool = True) -> None:
            t_start = time.perf_counter()
            turn.phase = ConversationPhase.PROCESSING
            turn.transcript_final = utterance

            result = await asyncio.to_thread(
                agent.run_turn, session_id, customer_id, utterance
            )
            verdict = result["verdict"]
            ttft_ms = round((time.perf_counter() - t_start) * 1000, 2)
            turn.ttft_ms = ttft_ms
            turn.phase = ConversationPhase.SPEAKING

            await websocket.send_json(
                {
                    "event": "AGENT_VERDICT",
                    "session_id": session_id,
                    "utterance": utterance,
                    "verdict": verdict.model_dump(),
                    "tool_output": result.get("tool_output"),
                    "audit_id": result.get("audit_id"),
                    "telemetry": {"ttft_ms": ttft_ms},
                }
            )

            if synthesize_audio:
                chunker = SentenceStreamChunker()
                sentences = chunker.push(verdict.spoken_response + " ")
                tail = chunker.flush()
                if tail:
                    sentences.append(tail)

                first_audio_sent = False
                for sentence in sentences:
                    async for mp3_chunk in audio.synthesize_stream(sentence):
                        if not first_audio_sent:
                            turn.ttfa_ms = round((time.perf_counter() - t_start) * 1000, 2)
                            await websocket.send_json(
                                {"event": "TELEMETRY", "ttfa_ms": turn.ttfa_ms}
                            )
                            first_audio_sent = True
                        await websocket.send_bytes(mp3_chunk)

            turn.phase = ConversationPhase.LISTENING
            await websocket.send_json({"event": "TURN_COMPLETE", "phase": turn.phase.value})

        try:
            await websocket.send_json(
                {"event": "SESSION_READY", "session_id": session_id, "customer_id": customer_id}
            )
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break

                # Binary upstream: 30ms PCM16 mono audio frames
                if "bytes" in message and message["bytes"] is not None:
                    raw_bytes = message["bytes"]
                    chunk = AudioChunk(
                        session_id=session_id, sequence_id=seq_counter, pcm_bytes=raw_bytes
                    )
                    seq_counter += 1
                    turn, vad_event = audio.vad.process_chunk(chunk, turn)

                    if vad_event == "BARGE_IN_CLEAR":
                        await cancel_active_speech("user_voice_onset")
                        pcm_buffer.clear()

                    if turn.speech_prob >= settings.vad_threshold:
                        pcm_buffer.extend(raw_bytes)

                    if vad_event == "END_OF_TURN" and pcm_buffer:
                        captured = bytes(pcm_buffer)
                        pcm_buffer.clear()
                        transcript = await asyncio.to_thread(audio.transcribe_pcm, captured)
                        if transcript:
                            active_tts_task = asyncio.create_task(
                                run_agent_and_stream_reply(transcript, synthesize_audio=True)
                            )

                # JSON upstream: text utterance simulation, barge-in trigger, or HITL override
                elif "text" in message and message["text"] is not None:
                    payload = json.loads(message["text"])
                    msg_type = payload.get("type", "utterance")

                    if msg_type == "barge_in":
                        await cancel_active_speech("manual_barge_in")
                    elif msg_type == "utterance":
                        text = str(payload.get("text", "")).strip()
                        speak = bool(payload.get("synthesize_audio", False))
                        if text:
                            await cancel_active_speech("new_turn_override")
                            active_tts_task = asyncio.create_task(
                                run_agent_and_stream_reply(text, synthesize_audio=speak)
                            )
                    elif msg_type == "hitl_approve":
                        dispute_id = str(payload.get("dispute_id", "")).strip()
                        if dispute_id:
                            updated_dispute = ledger.approve_dispute(dispute_id)
                            await websocket.send_json(
                                {
                                    "event": "HITL_APPROVED",
                                    "session_id": session_id,
                                    "dispute": updated_dispute,
                                }
                            )
        except WebSocketDisconnect:
            pass
        finally:
            if active_tts_task and not active_tts_task.done():
                active_tts_task.cancel()

    return app


app = create_app(offline_agent=False)