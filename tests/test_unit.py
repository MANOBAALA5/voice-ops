# Add this import near the top of tests/test_unit.py:
from app.rag_engine import PolicyRAGEngine


# Append this test at the bottom of tests/test_unit.py:
def test_hybrid_rag_rrf_retrieval():
    rag = PolicyRAGEngine()

    # Exact regulatory & amount query -> must rank duplicate dispute SLA first
    dispute_hits = rag.retrieve("duplicate UPI payment of 12800 rupees", top_k=2)
    assert len(dispute_hits) == 2
    assert dispute_hits[0].clause_id == "POL-DSP-02"
    assert "Guideline 3.1" in dispute_hits[0].citation
    assert dispute_hits[0].score >= dispute_hits[1].score

    # Natural phrasing -> must retrieve EMI rescheduling rule
    emi_hits = rag.retrieve("push back my upcoming installment due date", top_k=1)
    assert emi_hits[0].clause_id == "POL-EMI-01"

    # Empty / whitespace query returns empty list safely
    assert rag.retrieve("   ") == []