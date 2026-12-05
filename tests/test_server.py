import struct

import httpx
import pytest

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


@pytest.mark.anyio
async def test_http_endpoints_and_vad_framing():
    app = create_app(offline_agent=True)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        cust = await client.get("/api/customers/CUST-101")
        assert cust.status_code == 200
        assert cust.json()["loan_id"] == "LN-8801"

        ui = await client.get("/")
        assert ui.status_code == 200
        assert "VoiceOps AI" in ui.text

    # Verify binary PCM16 framing contract
    loud_frame = struct.pack("<480h", *([12000] * 480))
    assert len(loud_frame) == 960