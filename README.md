# VoiceOps AI — Real-Time Low-Latency FinTech Voice Operations Agent

Full-duplex WebSocket voice agent engineered for Indian FinTech collections, EMI rescheduling, payment dispute resolution, and RBI Fair Practices compliance—optimized for zero-GPU CPU inference (`Intel i5-8400` / `16 GB RAM`).

## Architecture Overview

```text
Browser Mic (16kHz PCM16, 30ms frames) ──► FastAPI Full-Duplex WebSocket (/ws/call/{session_id})
                                                  │
                 ┌────────────────────────────────┴────────────────────────────────┐
                 ▼                                                                 ▼
        VAD Barge-In Engine                                              LangGraph Cyclic Agent
   (90ms onset -> BARGE_IN_CLEAR)                                   1. Hybrid RAG (BM25 + Chroma RRF)
                 │                                                  2. Structured ActionVerdict
                 ▼                                                  3. Deterministic Policy Guardrails
      Faster-Whisper INT8 STT                                       4. ACID SQLite Ledger + Audit Trail
                 │                                                                 │
                 └──────────────────────► Sentence Chunker ──► Edge-TTS Stream ────┘