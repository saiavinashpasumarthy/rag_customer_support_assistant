"""
RAG Demo — runs fully offline using TF-IDF embeddings.
Production version uses HuggingFace/OpenAI embeddings + real LLM.
"""
import sys, os, uuid, time
sys.path.insert(0, os.path.dirname(__file__))

from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Optional
from offline_embeddings import TFIDFVectorStore
from hitl import HITLModule

# ── Knowledge Base ────────────────────────────────────────────────────────────

SAMPLE_KB = """
RETURNS AND REFUNDS POLICY
We accept returns within 30 days of purchase for all unused items in original condition.
Refunds are processed within 5-7 business days after we receive the returned item.
To initiate a return, log into your account and navigate to Orders > Return Item.
Digital products and downloadable software are non-refundable once accessed.
Damaged or defective items qualify for immediate replacement at no extra cost.

SHIPPING AND DELIVERY
Standard shipping takes 5 to 7 business days and is free on orders over $50.
Express shipping takes 2 business days and costs an additional $15.
Same-day delivery is available in select cities for orders placed before 12 PM.
International shipping is available to over 30 countries with delivery in 10-14 days.
Tracking numbers are emailed within 24 hours of dispatch.

ACCOUNT AND BILLING
To reset your password, click Forgot Password on the login page and check your email.
You can update your billing information under Account Settings > Payment Methods.
To cancel your subscription, go to Account > Subscription > Cancel Subscription.
Your personal data can be downloaded from Account > Privacy > Download My Data.
Two-factor authentication is available and recommended for account security.

PRODUCT WARRANTY
All hardware products come with a 1-year limited manufacturer warranty.
The warranty covers manufacturing defects but does not cover physical damage or misuse.
Extended warranty plans (2 or 3 years) are available at checkout for eligible products.
To file a warranty claim, email warranty@support.com or call 1-800-555-0100.
International warranty coverage depends on your country of purchase.

TECHNICAL SUPPORT
Our support team is available Monday through Friday 9 AM to 6 PM EST.
Live chat support is available 24 hours a day, 7 days a week on our website.
Email support typically responds within 24 hours on business days.
Phone support line: 1-800-555-0199.
Community forums are available at community.support.com for peer-to-peer help.
"""

# ── State ─────────────────────────────────────────────────────────────────────

class SupportState(TypedDict):
    session_id: str
    user_query: str
    intent: str
    retrieved_chunks: List[str]
    confidence_score: float
    hitl_required: bool
    final_response: str
    history: List[dict]

# ── Intent Detection ──────────────────────────────────────────────────────────

def detect_intent(query: str) -> str:
    q = query.lower()
    if any(k in q for k in ["manager", "supervisor", "escalate", "angry", "furious",
                              "unacceptable", "lawsuit", "speak to", "human agent"]):
        return "escalate"
    if any(k in q for k in ["broken", "not working", "failed", "issue", "error",
                              "wrong", "disappointing", "problem"]):
        return "complaint"
    if any(k in q for k in ["how", "what", "when", "where", "can i", "do you",
                              "is there", "policy", "cost", "price"]):
        return "faq"
    return "unknown"

# ── Build KB ──────────────────────────────────────────────────────────────────

def build_knowledge_base():
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=40)
    docs = [Document(page_content=SAMPLE_KB, metadata={"source": "kb"})]
    chunks = splitter.split_documents(docs)
    store = TFIDFVectorStore()
    store.add_documents(chunks)
    print(f"[SETUP] Knowledge base ready: {len(chunks)} chunks indexed")
    return store

# ── LangGraph Nodes ───────────────────────────────────────────────────────────

store = build_knowledge_base()
hitl_module = HITLModule()

def input_node(state: SupportState) -> SupportState:
    print(f"\n[NODE: input] '{state['user_query'][:70]}'")
    state["session_id"] = state.get("session_id") or str(uuid.uuid4())[:8]
    state["hitl_required"] = False
    return state

def retrieval_node(state: SupportState) -> SupportState:
    results = store.similarity_search_with_score(state["user_query"], k=4)
    chunks, scores = [], []
    for doc, score in results:
        chunks.append(doc.page_content)
        scores.append(score)
    state["retrieved_chunks"] = chunks
    avg_score = sum(scores) / len(scores) if scores else 0.0
    state["confidence_score"] = avg_score
    print(f"[NODE: retrieval] {len(chunks)} chunks | confidence={avg_score:.2f}")
    return state

def intent_routing_node(state: SupportState) -> SupportState:
    intent = detect_intent(state["user_query"])
    state["intent"] = intent
    low_conf = state["confidence_score"] < 0.05
    no_ctx = all(len(c.strip()) < 20 for c in state["retrieved_chunks"])
    state["hitl_required"] = (intent == "escalate") or low_conf or no_ctx
    print(f"[NODE: intent] intent={intent} | HITL={state['hitl_required']}")
    return state

def answer_node(state: SupportState) -> SupportState:
    ctx = "\n\n".join(state["retrieved_chunks"][:3])
    snippet = ctx[:400].strip()
    answer = (
        f"Based on our knowledge base:\n\n{snippet}\n\n"
        f"I hope that addresses your question about: '{state['user_query'][:60]}'. "
        "Feel free to ask if you need more help!"
    )
    state["final_response"] = answer
    print(f"[NODE: answer] Response generated")
    return state

def hitl_node(state: SupportState) -> SupportState:
    escalation_reason = "escalate" if state["intent"] == "escalate" else \
                        "low_confidence" if state["confidence_score"] < 0.05 else "no_context"
    result = hitl_module.escalate(
        session_id=state["session_id"],
        query=state["user_query"],
        intent=state["intent"],
        reason=escalation_reason,
        context_chunks=state["retrieved_chunks"],
    )
    state["final_response"] = result["response"]
    print(f"[NODE: hitl] Ticket: {result['ticket_id']}")
    return state

def output_node(state: SupportState) -> SupportState:
    entry = {
        "session_id": state["session_id"],
        "query": state["user_query"],
        "intent": state["intent"],
        "confidence": round(state["confidence_score"], 3),
        "hitl": state["hitl_required"],
    }
    state["history"] = state.get("history", []) + [entry]
    return state

def route_after_intent(state: SupportState) -> str:
    return "hitl" if state["hitl_required"] else "answer"

# ── Build Graph ───────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(SupportState)
    g.add_node("input", input_node)
    g.add_node("retrieval", retrieval_node)
    g.add_node("intent_routing", intent_routing_node)
    g.add_node("answer", answer_node)
    g.add_node("hitl", hitl_node)
    g.add_node("output", output_node)
    g.set_entry_point("input")
    g.add_edge("input", "retrieval")
    g.add_edge("retrieval", "intent_routing")
    g.add_conditional_edges("intent_routing", route_after_intent, {"answer": "answer", "hitl": "hitl"})
    g.add_edge("answer", "output")
    g.add_edge("hitl", "output")
    g.add_edge("output", END)
    return g.compile()

# ── Run Demo ──────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("   RAG Customer Support Assistant — LangGraph + HITL")
    print("=" * 65)

    graph = build_graph()

    queries = [
        ("Q1 - FAQ", "How do I return a product?"),
        ("Q2 - FAQ", "What is your shipping policy?"),
        ("Q3 - FAQ", "How long does the warranty last?"),
        ("Q4 - Escalate", "I want to speak to a manager, this is unacceptable!"),
        ("Q5 - Out of scope", "Tell me about quantum entanglement experiments."),
        ("Q6 - Complaint", "My order is broken and not working"),
    ]

    for label, query in queries:
        print(f"\n{'═'*65}")
        print(f"  {label}: {query}")
        print(f"{'─'*65}")
        state = {
            "session_id": str(uuid.uuid4())[:8],
            "user_query": query,
            "intent": "", "retrieved_chunks": [], "confidence_score": 0.0,
            "hitl_required": False, "final_response": "", "history": [],
        }
        result = graph.invoke(state)
        print(f"\n🤖 RESPONSE:\n{result['final_response'][:300]}")
        print(f"\n📊 intent={result['intent']} | confidence={result['confidence_score']:.3f} | HITL={result['hitl_required']}")

    print(f"\n{'═'*65}")
    print("✅ Demo completed successfully.")

if __name__ == "__main__":
    main()