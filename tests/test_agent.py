from app.agent_graph import VoiceOpsAgentGraph
from app.database import LedgerRepository
from app.rag_engine import PolicyRAGEngine


def test_agent_graph_approves_valid_emi_reschedule(tmp_path):
    ledger = LedgerRepository(db_path=str(tmp_path / "agent_ok.db"))
    ledger.seed_demo_data()
    agent = VoiceOpsAgentGraph(ledger=ledger, rag_engine=PolicyRAGEngine(), offline_mode=True)

    result = agent.run_turn(
        session_id="sess-ag-1",
        customer_id="CUST-101",
        user_utterance="Please reschedule my EMI due date by 7 days",
    )
    assert result["verdict"].approved is True
    assert result["verdict"].requires_hitl is False
    assert result["tool_output"]["reschedule_count"] == 1
    assert result["audit_id"] is not None


def test_agent_graph_blocks_ineligible_customer_and_escalates(tmp_path):
    ledger = LedgerRepository(db_path=str(tmp_path / "agent_esc.db"))
    ledger.seed_demo_data()
    agent = VoiceOpsAgentGraph(ledger=ledger, rag_engine=PolicyRAGEngine(), offline_mode=True)

    # CUST-103 already has reschedule_count=2 and status=DELINQUENT -> guardrail blocks mutation
    result = agent.run_turn(
        session_id="sess-ag-2",
        customer_id="CUST-103",
        user_utterance="Can you push my EMI by 5 days?",
    )
    assert result["verdict"].approved is False
    assert result["verdict"].requires_hitl is True
    assert result["verdict"].intent == "escalate"
    assert result.get("tool_output") is None


def test_agent_graph_flags_high_value_dispute_for_hitl(tmp_path):
    ledger = LedgerRepository(db_path=str(tmp_path / "agent_hitl.db"))
    ledger.seed_demo_data()
    agent = VoiceOpsAgentGraph(ledger=ledger, rag_engine=PolicyRAGEngine(), offline_mode=True)

    result = agent.run_turn(
        session_id="sess-ag-3",
        customer_id="CUST-102",
        user_utterance="I have a duplicate UPI payment dispute of 12800 rupees on TXN-7744",
    )
    assert result["verdict"].approved is True
    assert result["verdict"].requires_hitl is True
    assert result["tool_output"]["amount_inr"] == 12800.0