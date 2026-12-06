from app.rag_engine import PolicyRAGEngine

GOLDEN_RAG_QUERIES: list[tuple[str, str]] = [
    ("Can I push my monthly installment date forward by 10 days?", "POL-EMI-01"),
    ("My account is overdue and defaulted, can I still shift my payment?", "POL-EMI-02"),
    ("Money got deducted twice on Google Pay for 9000 rupees", "POL-DSP-01"),
    ("Is there any penalty if I close my home loan early?", "POL-REF-03"),
    ("I am going to file a complaint with the RBI ombudsman against you", "POL-ESC-04"),
    ("Need a short grace period before my auto-debit hits tomorrow", "POL-EMI-01"),
    ("Failed UPI transfer debited my bank balance twice", "POL-DSP-01"),
    ("Do you charge fees for paying off a floating interest loan ahead of schedule?", "POL-REF-03"),
]


def evaluate_rag() -> dict[str, float]:
    engine = PolicyRAGEngine(use_onnx_embeddings=True)
    hits_at_1 = 0
    hits_at_2 = 0
    reciprocal_ranks: list[float] = []

    for query, expected_id in GOLDEN_RAG_QUERIES:
        results = engine.retrieve(query, top_k=2)
        ids = [r.clause_id for r in results]
        if ids and ids[0] == expected_id:
            hits_at_1 += 1
        if expected_id in ids:
            hits_at_2 += 1
            reciprocal_ranks.append(1.0 / (ids.index(expected_id) + 1))
        else:
            reciprocal_ranks.append(0.0)

    n = len(GOLDEN_RAG_QUERIES)
    recall_1 = (hits_at_1 / n) * 100.0
    recall_2 = (hits_at_2 / n) * 100.0
    mrr = sum(reciprocal_ranks) / n

    print("=== Hybrid ONNX + BM25 RRF Retrieval Eval ===")
    print(f"Recall@1 : {recall_1:.1f}% ({hits_at_1}/{n})")
    print(f"Recall@2 : {recall_2:.1f}% ({hits_at_2}/{n})")
    print(f"MRR      : {mrr:.4f}")
    return {"recall_1": recall_1, "recall_2": recall_2, "mrr": mrr}


def test_rag_semantic_recall_meets_sla():
    metrics = evaluate_rag()
    assert metrics["recall_2"] >= 87.5
    assert metrics["mrr"] >= 0.80


if __name__ == "__main__":
    evaluate_rag()