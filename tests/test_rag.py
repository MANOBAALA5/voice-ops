from app.rag_engine import PolicyRAGEngine


def test_hybrid_rag_rrf_retrieval():
    rag = PolicyRAGEngine()

    dispute_hits = rag.retrieve("duplicate UPI payment of 12800 rupees", top_k=2)
    assert len(dispute_hits) == 2
    assert dispute_hits[0].clause_id == "POL-DSP-01"
    assert "Unauthorised Electronic Transactions" in dispute_hits[0].citation
    assert dispute_hits[0].score >= dispute_hits[1].score

    emi_hits = rag.retrieve("push back my upcoming installment due date", top_k=1)
    assert emi_hits[0].clause_id == "POL-EMI-01"

    assert rag.retrieve("   ") == []