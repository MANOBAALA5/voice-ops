import hashlib
import math
import re
from dataclasses import dataclass

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from rank_bm25 import BM25Okapi


@dataclass(frozen=True)
class PolicyClause:
    clause_id: str
    title: str
    citation: str
    content: str
    score: float = 0.0


class LocalHashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic zero-network fallback embedding function when ONNX weights are unavailable."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "local_hash_embedding"

    def get_config(self) -> dict[str, int]:
        return {"dim": self.dim}

    def __call__(self, input: Documents) -> Embeddings:
        vectors: Embeddings = []
        for text in input:
            vec = [0.0] * self.dim
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for tok in tokens:
                idx = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16) % self.dim
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


DEFAULT_RBI_POLICIES: list[PolicyClause] = [
    PolicyClause(
        clause_id="POL-EMI-01",
        title="EMI Due Date Rescheduling Window",
        citation="RBI Fair Practices Code Sec 4.2 & Internal SOP-11",
        content=(
            "Active borrowers with fewer than 2 prior reschedules may defer an upcoming EMI "
            "due date by 1 to 15 calendar days without penal interest if requested at least "
            "24 hours before the scheduled auto-debit date."
        ),
    ),
    PolicyClause(
        clause_id="POL-EMI-02",
        title="Delinquent Account Restructuring Escalation",
        citation="RBI Prudential Framework on Resolution of Stressed Assets",
        content=(
            "Borrowers flagged as DELINQUENT or exceeding 2 prior EMI deferrals are ineligible "
            "for automated due-date shifts and must be routed to a Human Collections Specialist."
        ),
    ),
    PolicyClause(
        clause_id="POL-DSP-01",
        title="Unauthorized UPI / Auto-Debit Dispute SLA",
        citation="RBI Circular on Limiting Liability of Customers in Unauthorised Electronic Transactions",
        content=(
            "Duplicate debit or failed UPI reversal claims up to INR 5,000 qualify for instant "
            "provisional shadow credit. Disputes exceeding INR 5,000 require Supervisor HITL sign-off "
            "and T+5 working day reconciliation."
        ),
    ),
    PolicyClause(
        clause_id="POL-REF-03",
        title="Floating Rate Loan Foreclosure & Prepayment",
        citation="RBI Master Direction on Foreclosure Charges (NBFC-ND-SI)",
        content=(
            "Zero foreclosure charges or prepayment penalties apply on floating-rate term loans "
            "sanctioned to individual borrowers for non-business purposes."
        ),
    ),
    PolicyClause(
        clause_id="POL-ESC-04",
        title="Mandatory Human Escalation Triggers",
        citation="RBI Integrated Ombudsman Scheme 2021 Clause 8",
        content=(
            "Any customer threatening legal action, banking ombudsman complaint, harassment allegation, "
            "or fraud claim must be immediately transferred to a senior human supervisor."
        ),
    ),
]


class PolicyRAGEngine:
    """Hybrid BM25 + ChromaDB ONNX Dense Vector Engine fused via Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        clauses: list[PolicyClause] | None = None,
        use_onnx_embeddings: bool = True,
    ) -> None:
        self.clauses = clauses or DEFAULT_RBI_POLICIES
        self._clause_map = {c.clause_id: c for c in self.clauses}

        # 1. Lexical BM25 Index
        tokenized_corpus = [self._tokenize(f"{c.title} {c.content}") for c in self.clauses]
        self._bm25 = BM25Okapi(tokenized_corpus)

        # 2. Dense ChromaDB HNSW Index (all-MiniLM-L6-v2 ONNX with hash fallback)
        embedder: EmbeddingFunction[Documents] = LocalHashEmbeddingFunction()
        if use_onnx_embeddings:
            try:
                embedder = ONNXMiniLM_L6_V2()
            except (ImportError, OSError, RuntimeError, ValueError):
                embedder = LocalHashEmbeddingFunction()

        self._client = chromadb.Client()
        self._collection = self._client.get_or_create_collection(
            name="rbi_fintech_policies_v2",
            embedding_function=embedder,
        )
        if self._collection.count() == 0:
            self._collection.add(
                ids=[c.clause_id for c in self.clauses],
                documents=[f"{c.title}: {c.content}" for c in self.clauses],
                metadatas=[{"citation": c.citation, "title": c.title} for c in self.clauses],
            )

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def retrieve(self, query: str, top_k: int = 2, rrf_k: int = 60) -> list[PolicyClause]:
        if not query.strip():
            return []
        """Fuses BM25 lexical rankings and Chroma dense rankings via Reciprocal Rank Fusion."""
        tokens = self._tokenize(query)
        bm25_scores = self._bm25.get_scores(tokens)
        bm25_ranked = sorted(
            zip([c.clause_id for c in self.clauses], bm25_scores, strict=True),
            key=lambda x: x[1],
            reverse=True,
        )

        dense_res = self._collection.query(query_texts=[query], n_results=len(self.clauses))
        dense_ids: list[str] = dense_res["ids"][0] if dense_res.get("ids") else []

        rrf_scores: dict[str, float] = {c.clause_id: 0.0 for c in self.clauses}
        for rank, (cid, _) in enumerate(bm25_ranked, start=1):
            rrf_scores[cid] += 1.0 / (rrf_k + rank)
        for rank, cid in enumerate(dense_ids, start=1):
            rrf_scores[cid] += 1.0 / (rrf_k + rank)

        ordered = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results: list[PolicyClause] = []
        for cid, score in ordered:
            base = self._clause_map[cid]
            results.append(
                PolicyClause(
                    clause_id=base.clause_id,
                    title=base.title,
                    citation=base.citation,
                    content=base.content,
                    score=round(score, 6),
                )
            )
        return results
