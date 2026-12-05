import struct

from fastapi.testclient import TestClient

from app.main import create_app
from app.mcp_server import (
    lookup_customer_account,
    search_rbi_policies,
    simulate_voice_turn,
)


def test_mcp_server_tools():
    cust = lookup_customer_account("CUST-101")
    assert cust["found"] is True
    assert cust["full_name"] == "Arjun Sharma"

    policies = search_rbi_policies("foreclosure fee waiver", top_k=1)
    assert policies[0]["clause_id"] == "POL-REF-03"

    sim = simulate_voice_turn("CUST-102", "Duplicate UPI debit of 12800 rupees on TXN-5511")
    assert sim["verdict"]["requires_hitl"] is True


def test_websocket_full_duplex_turn_and_barge_in():
    app = create_app(offline_agent=True)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    with client.websocket_connect("/ws/call/ws-test-01?customer_id=CUST-101") as ws:
        ready = ws.receive_json()
        assert ready["event"] == "SESSION_READY"

        # Send text utterance turn (synthesize_audio=False for $0 offline CI)
        ws.send_json(
            {
                "type": "utterance",
                "text": "Please reschedule my EMI due date by 7 days",
                "synthesize_audio": False,
            }
        )
        verdict_msg = ws.receive_json()
        assert verdict_msg["event"] == "AGENT_VERDICT"
        assert verdict_msg["verdict"]["approved"] is True
        assert verdict_msg["tool_output"]["reschedule_count"] == 1

        done_msg = ws.receive_json()
        assert done_msg["event"] == "TURN_COMPLETE"

        # Send 3 loud binary PCM16 frames (90ms) -> verify VAD processing without crash
        loud_frame = struct.pack("<480h", *([12000] * 480))
        for _ in range(3):
            ws.send_bytes(loud_frame)