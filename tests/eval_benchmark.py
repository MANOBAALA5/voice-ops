import statistics
import struct
import tempfile
import time

from app.agent_graph import VoiceOpsAgentGraph
from app.audio_pipeline import VADStateMachine
from app.database import LedgerRepository
from app.rag_engine import PolicyRAGEngine
from app.schemas import AudioChunk, ConversationPhase, TurnState

EVAL_CASES = [
    ("CUST-101", "Please reschedule my EMI due date by 7 days", "emi_reschedule", True, False),
    ("CUST-102", "Duplicate UPI debit of 12800 rupees on TXN-9910", "payment_dispute", True, True),
    ("CUST-103", "Push my installment due date by 5 days", "escalate", False, True),
    ("CUST-101", "Are there foreclosure charges on floating rate loans?", "general_faq", True, False),
    ("CUST-102", "I will report this fraud to the banking ombudsman", "escalate", False, True),
]


def run_benchmark() -> dict[str, float]:
    # 1. Measure VAD Barge-In Cut Latency across 50 trials
    barge_in_latencies_ms: list[float] = []
    loud_pcm = struct.pack("<480h", *([14000] * 480))

    for i in range(50):
        vad = VADStateMachine(threshold=0.65, barge_in_frames=3)
        turn = TurnState(session_id=f"bench-vad-{i}", phase=ConversationPhase.SPEAKING)
        t0 = time.perf_counter()
        for seq in range(3):
            turn, event = vad.process_chunk(
                AudioChunk(session_id=turn.session_id, sequence_id=seq, pcm_bytes=loud_pcm),
                turn,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert event == "BARGE_IN_CLEAR"
        barge_in_latencies_ms.append(elapsed_ms)

    # 2. Measure End-to-End Agent Graph Turn Latency & Task Accuracy
    turn_latencies_ms: list[float] = []
    passed_cases = 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, (cust_id, utterance, expected_intent, expected_approved, expected_hitl) in enumerate(EVAL_CASES):
            ledger = LedgerRepository(db_path=f"{tmp_dir}/bench_{idx}.db")
            ledger.seed_demo_data()
            agent = VoiceOpsAgentGraph(ledger=ledger, rag_engine=PolicyRAGEngine(), offline_mode=True)

            t0 = time.perf_counter()
            res = agent.run_turn(session_id=f"bench-ag-{idx}", customer_id=cust_id, user_utterance=utterance)
            turn_latencies_ms.append((time.perf_counter() - t0) * 1000)

            v = res["verdict"]
            if v.intent == expected_intent and v.approved == expected_approved and v.requires_hitl == expected_hitl:
                passed_cases += 1

    accuracy_pct = (passed_cases / len(EVAL_CASES)) * 100.0
    p50_turn_ms = statistics.median(turn_latencies_ms)
    p95_barge_ms = sorted(barge_in_latencies_ms)[int(0.95 * len(barge_in_latencies_ms))]

    print("=== VoiceOps AI Latency & Accuracy Benchmark ===")
    print(f"Task Completion Accuracy : {accuracy_pct:.1f}% ({passed_cases}/{len(EVAL_CASES)})")
    print(f"Agent Graph Turn (p50)   : {p50_turn_ms:.2f} ms")
    print(f"VAD Barge-In Cut (p95)   : {p95_barge_ms:.4f} ms (Target < 100 ms)")
    return {
        "accuracy_pct": accuracy_pct,
        "p50_turn_ms": p50_turn_ms,
        "p95_barge_ms": p95_barge_ms,
    }


def test_benchmark_meets_sla():
    metrics = run_benchmark()
    assert metrics["accuracy_pct"] == 100.0
    assert metrics["p95_barge_ms"] < 100.0


if __name__ == "__main__":
    run_benchmark()