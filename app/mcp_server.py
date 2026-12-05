from typing import Any

from mcp.server.fastmcp import FastMCP

from app.agent_graph import VoiceOpsAgentGraph
from app.database import LedgerRepository
from app.rag_engine import PolicyRAGEngine

mcp = FastMCP("VoiceOps-AI-Operations")

_ledger = LedgerRepository()
_ledger.seed_demo_data()
_rag = PolicyRAGEngine()
_agent = VoiceOpsAgentGraph(ledger=_ledger, rag_engine=_rag, offline_mode=True)


@mcp.tool()
def lookup_customer_account(customer_id: str) -> dict[str, Any]:
    """Fetches a customer's EMI balance, due date, reschedule count, and account status."""
    record = _ledger.get_customer(customer_id)
    if record is None:
        return {"found": False, "customer_id": customer_id}
    return {"found": True, **record}


@mcp.tool()
def search_rbi_policies(query: str, top_k: int = 2) -> list[dict[str, Any]]:
    """Queries the Hybrid BM25 + ChromaDB RRF compliance engine for RBI & internal rules."""
    clauses = _rag.retrieve(query=query, top_k=top_k)
    return [
        {
            "clause_id": c.clause_id,
            "title": c.title,
            "citation": c.citation,
            "content": c.content,
            "rrf_score": c.score,
        }
        for c in clauses
    ]


@mcp.tool()
def simulate_voice_turn(
    customer_id: str, utterance: str, session_id: str = "mcp-sim-01"
) -> dict[str, Any]:
    """Runs a full LangGraph turn (RAG -> Intent -> Guardrail -> SQLite Audit) on a simulated utterance."""
    result = _agent.run_turn(
        session_id=session_id, customer_id=customer_id, user_utterance=utterance
    )
    verdict = result["verdict"]
    return {
        "session_id": session_id,
        "customer_id": customer_id,
        "verdict": verdict.model_dump(),
        "tool_output": result.get("tool_output"),
        "audit_id": result.get("audit_id"),
    }


if __name__ == "__main__":
    mcp.run()