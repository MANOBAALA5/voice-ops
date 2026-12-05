import math
import re
from dataclasses import dataclass
from typing import Protocol

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from rank_bm25 import BM25Okapi


@dataclass(frozen=True)
class PolicyClause:
    clause_id: str
    title: str
    citation: str
    content: str
    score: float = 0.0 





class RetrieverBackend(Protocol):
    def search(self, query: str, top_k: int) -> list[str]: ...


class LocalHashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Zero-download, deterministic CPU embedding adapter for fast offline/CI vector search."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    @classmethod
    def build_from_config(cls, config: dict[str, int]) -> "LocalHashEmbeddingFunction":
        return cls(dim=config.get("dim", 128))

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
            for token in tokens:
                idx = hash(token) % self.dim
                vec[idx] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

DEFAULT_FINTECH_POLICIES: list[PolicyClause] = [
    PolicyClause(
        clause_id="POL-EMI-01",
        title="EMI Due Date Rescheduling Eligibility",
        citation="RBI Fair Practices Code Sec 4.2",
        content=(
            "Active loan accounts may reschedule an upcoming EMI due date by 1 to 15 calendar days "
            "up to a maximum of 2 times per loan tenure without late fee penalties. Accounts with "
            "2 prior reschedules or DELINQUENT status require human supervisor escalation."
        ),
    ),
    PolicyClause(
        clause_id="POL-DSP-02",
        title="UPI & Auto-Debit Duplicate Payment Dispute SLA",
        citation="RBI Digital Payments Ombudsman Guideline 3.1",
        content=(
            "Duplicate UPI or NACH auto-debit deductions must be logged with a valid transaction "
            "reference ID. Automated instant provisional credit is permitted only for disputes up to "
            "INR 5,000. Any dispute exceeding INR 5,000 requires Human-in-the-Loop (HITL) supervisor approval "
            "and settles within T+3 working days."
        ),
    ),
    PolicyClause(
        clause_id="POL-REF-03",
        title="Prepayment & Foreclosure Fee Waiver",
        citation="RBI Master Direction on Floating Rate Loans Sec 7.4",
        content=(
            "Zero foreclosure charges or prepayment penalties apply to individual borrowers on "
            "floating-rate term loans. Refunds for excess EMI collections are processed back to "
            "the source bank account within 5 business days."
        ),
    ),
    PolicyClause(
        clause_id="POL-ESC-04",
        title="Mandatory Supervisor Escalation Triggers",
        citation="VoiceOps Internal Risk & Compliance Charter Sec 2.1",
        content=(
            "Immediately escalate to a human supervisor if the customer requests a waiver above "
            "INR 5,000, alleges fraud or unauthorized account takeover, or expresses intent to file "
            "a legal or banking ombudsman complaint."
        ),
    ),
]


class PolicyRAGEngine:
    """Hybrid BM25 + ChromaDB HNSW retriever merged via Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        policies: list[PolicyClause] | None = None,
        persist_dir: str | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.policies = policies or DEFAULT_FINTECH_POLICIES
        self.rrf_k = rrf_k
        self._policy_map = {p.clause_id: p for p in self.policies}

        # 1. Lexical BM25 Index
        tokenized_corpus = [self._tokenize(f"{p.title} {p.citation} {p.content}") for p in self.policies]
        self._bm25 = BM25Okapi(tokenized_corpus)

        # 2. Dense ChromaDB HNSW Index (ephemeral in-memory if persist_dir is None)
        client = (
            chromadb.PersistentClient(path=persist_dir)
            if persist_dir
            else chromadb.EphemeralClient()
        )
        self._collection = client.get_or_create_collection(
            name="voiceops_rbi_policies",
            embedding_function=LocalHashEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )
        self._index_chroma()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _index_chroma(self) -> None:
        if self._collection.count() == len(self.policies):
            return
        self._collection.upsert(
            ids=[p.clause_id for p in self.policies],
            documents=[f"{p.title} ({p.citation}): {p.content}" for p in self.policies],
            metadatas=[{"citation": p.citation, "title": p.title} for p in self.policies],
        )

    def _bm25_rank(self, query: str) -> list[str]:
        scores = self._bm25.get_scores(self._tokenize(query))
        ranked = sorted(
            zip(self.policies, scores, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
        return [clause.clause_id for clause, score in ranked if score > 0]

    def _vector_rank(self, query: str, n_results: int) -> list[str]:
        result = self._collection.query(query_texts=[query], n_results=n_results)
        ids = result.get("ids") or [[]]
        return list(ids[0])

    def retrieve(self, query: str, top_k: int = 2) -> list[PolicyClause]:
        """Fuses lexical BM25 and vector HNSW rankings using Reciprocal Rank Fusion."""
        if not query.strip():
            return []

        bm25_ids = self._bm25_rank(query)
        vector_ids = self._vector_rank(query, n_results=min(len(self.policies), max(top_k * 2, 3)))

        rrf_scores: dict[str, float] = {}
        for rank, clause_id in enumerate(bm25_ids, start=1):
            rrf_scores[clause_id] = rrf_scores.get(clause_id, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, clause_id in enumerate(vector_ids, start=1):
            rrf_scores[clause_id] = rrf_scores.get(clause_id, 0.0) + 1.0 / (self.rrf_k + rank)

        ordered_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
        return [
            PolicyClause(
                clause_id=self._policy_map[cid].clause_id,
                title=self._policy_map[cid].title,
                citation=self._policy_map[cid].citation,
                content=self._policy_map[cid].content,
                score=round(rrf_scores[cid], 6),
            )
            for cid in ordered_ids
        ]