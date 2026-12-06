import re
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.core.llm_factory import get_llm
from app.database import LedgerRepository
from app.rag_engine import PolicyClause, PolicyRAGEngine
from app.schemas import ActionVerdict, AuditEntry

HITL_DISPUTE_THRESHOLD_INR = 5000.0


class VoiceAgentState(TypedDict, total=False):
    session_id: str
    customer_id: str
    user_utterance: str
    messages: Annotated[list[AnyMessage], add_messages]
    retrieved_policies: list[PolicyClause]
    verdict: ActionVerdict
    tool_output: dict[str, Any] | None
    audit_id: str | None


class VoiceOpsAgentGraph:
    """Cyclic LangGraph orchestrator with multi-turn checkpointer memory, RAG, guardrails, and HITL."""

    def __init__(
        self,
        ledger: LedgerRepository,
        rag_engine: PolicyRAGEngine,
        llm: BaseChatModel | None = None,
        offline_mode: bool = False,
    ) -> None:
        self.ledger = ledger
        self.rag = rag_engine
        self.offline_mode = offline_mode
        self._llm = llm if (llm is not None or offline_mode) else get_llm()
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(VoiceAgentState)
        builder.add_node("retrieve_policy", self._retrieve_policy_node)
        builder.add_node("reason_and_route", self._reason_and_route_node)
        builder.add_node("guardrail_check", self._guardrail_node)
        builder.add_node("execute_tool", self._execute_tool_node)

        builder.add_edge(START, "retrieve_policy")
        builder.add_edge("retrieve_policy", "reason_and_route")
        builder.add_edge("reason_and_route", "guardrail_check")
        builder.add_conditional_edges(
            "guardrail_check",
            self._route_after_guardrail,
            {"execute": "execute_tool", "skip": END},
        )
        builder.add_edge("execute_tool", END)
        return builder.compile(checkpointer=self.checkpointer)

    def _retrieve_policy_node(self, state: VoiceAgentState) -> VoiceAgentState:
        policies = self.rag.retrieve(state.get("user_utterance", ""), top_k=2)
        return {"retrieved_policies": policies}

    def _reason_and_route_node(self, state: VoiceAgentState) -> VoiceAgentState:
        utterance = state.get("user_utterance", "")
        customer_id = state.get("customer_id", "CUST-101")
        history = state.get("messages", [])
        policies = state.get("retrieved_policies", [])
        top_citation = policies[0].citation if policies else "RBI Fair Practices Code Sec 4.2"

        if self.offline_mode or self._llm is None:
            prior_text = " ".join(
                m.content for m in history if isinstance(m, HumanMessage) and isinstance(m.content, str)
            )
            combined = f"{prior_text} {utterance}".strip()
            verdict = self._deterministic_offline_verdict(combined, customer_id, top_citation)
            return {
                "verdict": verdict,
                "messages": [
                    HumanMessage(content=utterance),
                    AIMessage(content=verdict.spoken_response),
                ],
            }

        customer = self.ledger.get_customer(customer_id)
        policy_context = "\n".join(
            f"- [{p.clause_id}] {p.title} ({p.citation}): {p.content}" for p in policies
        )
        system_prompt = (
            "You are VoiceOps AI, a concise, polite Indian FinTech collections & support voice agent.\n"
            "Keep spoken_response under 2 short sentences optimized for natural speech.\n"
            f"Customer Profile: {customer}\n"
            f"Applicable Policies:\n{policy_context}\n"
            "Rules:\n"
            "- Only approve 'emi_reschedule' for 1 to 15 days if reschedule_count < 2.\n"
            "- Set requires_hitl=True for any 'payment_dispute' or 'refund_request' above INR 5000.\n"
            "- Set intent='escalate' for fraud, legal threats, or ineligible requests."
        )
        structured_llm = self._llm.with_structured_output(ActionVerdict)
        verdict = structured_llm.invoke(
            [SystemMessage(content=system_prompt), *history[-6:], HumanMessage(content=utterance)]
        )
        return {
            "verdict": verdict,
            "messages": [
                HumanMessage(content=utterance),
                AIMessage(content=verdict.spoken_response),
            ],
        }

    @staticmethod
    def _deterministic_offline_verdict(
        utterance: str, customer_id: str, citation: str
    ) -> ActionVerdict:
        """Zero-API deterministic parser for offline unit tests and local dry runs."""
        text = utterance.lower()
        numbers = [int(n) for n in re.findall(r"\d+", text)]

        if "fraud" in text or "ombudsman" in text or "legal" in text:
            return ActionVerdict(
                intent="escalate",
                approved=False,
                requires_hitl=True,
                policy_citation="RBI Integrated Ombudsman Scheme 2021 Clause 8",
                spoken_response="I am connecting you to a senior supervisor immediately to assist with this matter.",
            )

        if "dispute" in text or "duplicate" in text or "upi" in text:
            amount = float(numbers[0]) if numbers else 2500.0
            txn_match = re.search(r"txn[-_a-z0-9]+", text)
            txn_ref = txn_match.group(0).upper() if txn_match else "TXN-AUTO-001"
            hitl = amount > HITL_DISPUTE_THRESHOLD_INR
            return ActionVerdict(
                intent="payment_dispute",
                approved=True,
                requires_hitl=hitl,
                tool_name="create_dispute",
                tool_args={
                    "customer_id": customer_id,
                    "transaction_ref": txn_ref,
                    "amount_inr": amount,
                    "reason": utterance[:120],
                },
                policy_citation=citation,
                spoken_response=(
                    f"I have logged your dispute for {int(amount)} rupees and routed it for supervisor approval."
                    if hitl
                    else f"I have logged your dispute for {int(amount)} rupees with instant provisional review."
                ),
            )

        if "reschedule" in text or "due date" in text or "emi" in text or "push" in text:
            days = numbers[0] if numbers else 7
            return ActionVerdict(
                intent="emi_reschedule",
                approved=True,
                requires_hitl=False,
                tool_name="reschedule_emi",
                tool_args={"customer_id": customer_id, "shift_days": days},
                policy_citation=citation,
                spoken_response=f"I have rescheduled your upcoming EMI due date by {days} days.",
            )

        return ActionVerdict(
            intent="general_faq",
            approved=True,
            requires_hitl=False,
            policy_citation=citation,
            spoken_response="Floating-rate individual loans carry zero foreclosure charges under RBI guidelines.",
        )

    def _guardrail_node(self, state: VoiceAgentState) -> VoiceAgentState:
        """Hard deterministic policy enforcement layer before any SQLite mutation."""
        verdict = state["verdict"]
        customer_id = state.get("customer_id", "CUST-101")
        customer = self.ledger.get_customer(customer_id)

        if customer is None:
            return {
                "verdict": verdict.model_copy(
                    update={
                        "approved": False,
                        "requires_hitl": True,
                        "spoken_response": "I could not verify your account ID. Let me transfer you to a specialist.",
                    }
                )
            }

        if verdict.intent == "emi_reschedule":
            days = int(verdict.tool_args.get("shift_days", 0))
            if customer["reschedule_count"] >= 2 or customer["status"] == "DELINQUENT" or not (1 <= days <= 15):
                return {
                    "verdict": verdict.model_copy(
                        update={
                            "intent": "escalate",
                            "approved": False,
                            "requires_hitl": True,
                            "policy_citation": "RBI Fair Practices Code Sec 4.2",
                            "spoken_response": (
                                "Your account has reached the self-service reschedule limit, "
                                "so I am routing you to a supervisor for review."
                            ),
                        }
                    )
                }

        if verdict.intent in {"payment_dispute", "refund_request"}:
            amount = float(verdict.tool_args.get("amount_inr", 0.0))
            if amount > HITL_DISPUTE_THRESHOLD_INR and not verdict.requires_hitl:
                return {
                    "verdict": verdict.model_copy(
                        update={
                            "requires_hitl": True,
                            "policy_citation": "RBI Circular on Limiting Liability of Customers in Unauthorised Electronic Transactions",
                        }
                    )
                }

        return {"verdict": verdict}

    @staticmethod
    def _route_after_guardrail(state: VoiceAgentState) -> str:
        verdict = state["verdict"]
        if verdict.approved and verdict.tool_name in {"reschedule_emi", "create_dispute"}:
            return "execute"
        return "skip"

    def _execute_tool_node(self, state: VoiceAgentState) -> VoiceAgentState:
        verdict = state["verdict"]
        customer_id = state.get("customer_id", "CUST-101")
        session_id = state.get("session_id", "default-session")
        output: dict[str, Any] = {}
        amount_inr = 0.0

        if verdict.tool_name == "reschedule_emi":
            shift_days = int(verdict.tool_args.get("shift_days", 7))
            output = self.ledger.reschedule_emi(customer_id=customer_id, shift_days=shift_days)
            amount_inr = float(output["emi_amount_inr"])
        elif verdict.tool_name == "create_dispute":
            amount_inr = float(verdict.tool_args.get("amount_inr", 0.0))
            output = self.ledger.create_dispute(
                customer_id=customer_id,
                transaction_ref=str(verdict.tool_args.get("transaction_ref", "TXN-UNKNOWN")),
                amount_inr=amount_inr,
                reason=str(verdict.tool_args.get("reason", "Voice dispute")),
            )

        audit_id = self.ledger.record_audit(
            AuditEntry(
                session_id=session_id,
                customer_id=customer_id,
                action_type=verdict.intent,
                amount_inr=amount_inr,
                verdict=verdict,
            )
        )
        return {"tool_output": output, "audit_id": audit_id}

    def run_turn(
        self, session_id: str, customer_id: str, user_utterance: str
    ) -> VoiceAgentState:
        return self.graph.invoke(
            {
                "session_id": session_id,
                "customer_id": customer_id,
                "user_utterance": user_utterance,
                "tool_output": None,
                "audit_id": None,
            },
            config={"configurable": {"thread_id": session_id}},
        )