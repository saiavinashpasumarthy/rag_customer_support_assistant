"""
LangGraph Workflow Engine
Implements graph-based control flow with conditional routing and HITL escalation.

Graph Structure:
  [START] → [classify_intent] → [retrieve_context] → [generate_response]
                                                            ↓
                                              [route_response] → [direct_answer]
                                                            ↓
                                              [route_response] → [escalate_to_human] → [human_review]
"""

import json
from typing import TypedDict, Optional, Literal
from langgraph.graph import StateGraph, START, END


# ─────────────────────────────────────────────
# STATE DEFINITION
# ─────────────────────────────────────────────

class SupportState(TypedDict):
    """
    State object that flows through all graph nodes.
    Each node reads and updates this state.
    """
    # Input
    user_query: str
    session_id: str

    # Processing
    intent: str                          # classified intent
    retrieved_chunks: list[dict]         # top-k context chunks
    raw_answer: str                      # LLM-generated answer
    confidence: float                    # retrieval confidence score

    # Routing
    route: Literal["direct", "escalate"] # routing decision

    # Output
    final_response: str                  # response sent to user
    escalated: bool                      # whether HITL was triggered
    human_response: Optional[str]        # human agent's response
    error: Optional[str]                 # any error that occurred


# ─────────────────────────────────────────────
# NODE FUNCTIONS
# ─────────────────────────────────────────────

def classify_intent_node(state: SupportState) -> SupportState:
    """
    Node 1: Classify the user's intent.
    Categories: billing, technical, account, shipping, general, escalation_request
    """
    query = state["user_query"].lower()

    intent_keywords = {
        "billing":            ["bill", "payment", "invoice", "charge", "refund", "price", "subscription", "plan", "cancel", "upgrade"],
        "technical":          ["error", "bug", "crash", "not working", "api", "integration", "install", "broken", "issue", "fail"],
        "account":            ["password", "login", "account", "email", "username", "2fa", "security", "profile"],
        "shipping":           ["ship", "delivery", "return", "tracking", "package", "order"],
        "escalation_request": ["human", "agent", "person", "speak to", "manager", "urgent", "complaint"],
    }

    detected_intent = "general"
    max_matches = 0

    for intent, keywords in intent_keywords.items():
        matches = sum(1 for kw in keywords if kw in query)
        if matches > max_matches:
            max_matches = matches
            detected_intent = intent

    print(f"[Node: classify_intent] Query='{state['user_query'][:50]}...' → Intent='{detected_intent}'")

    return {**state, "intent": detected_intent}


def retrieve_context_node(state: SupportState, collection=None, embed_fn=None) -> SupportState:
    """
    Node 2: Retrieve relevant chunks from ChromaDB.
    """
    from rag_pipeline import retrieve_relevant_chunks

    try:
        chunks = retrieve_relevant_chunks(
            query=state["user_query"],
            collection=collection,
            embed_fn=embed_fn,
            top_k=3
        )
        avg_confidence = sum(c["relevance_score"] for c in chunks) / len(chunks) if chunks else 0.0
        print(f"[Node: retrieve_context] Found {len(chunks)} chunks, avg confidence={avg_confidence:.3f}")
        return {**state, "retrieved_chunks": chunks, "confidence": avg_confidence}

    except Exception as e:
        print(f"[Node: retrieve_context] Error: {e}")
        return {**state, "retrieved_chunks": [], "confidence": 0.0, "error": str(e)}


def generate_response_node(state: SupportState) -> SupportState:
    """
    Node 3: Generate answer from LLM using retrieved context.
    """
    from rag_pipeline import generate_answer

    try:
        result = generate_answer(
            query=state["user_query"],
            context_chunks=state["retrieved_chunks"]
        )
        print(f"[Node: generate_response] Confidence={result['confidence']}, Sources={result['sources_used']}")
        return {
            **state,
            "raw_answer": result["answer"],
            "confidence": result["confidence"]
        }
    except Exception as e:
        print(f"[Node: generate_response] Error: {e}")
        return {
            **state,
            "raw_answer": "I encountered an error processing your request.",
            "error": str(e)
        }


def route_response_node(state: SupportState) -> SupportState:
    """
    Node 4 (Routing): Decide whether to answer directly or escalate.

    Escalation criteria:
    - Confidence < 0.35 (low retrieval match)
    - User explicitly requested human agent
    - No relevant chunks found
    - Error occurred during processing
    """
    should_escalate = False
    reason = ""

    if state.get("error"):
        should_escalate = True
        reason = "Processing error occurred"
    elif state["intent"] == "escalation_request":
        should_escalate = True
        reason = "User requested human agent"
    elif len(state.get("retrieved_chunks", [])) == 0:
        should_escalate = True
        reason = "No relevant context found"
    elif state.get("confidence", 0) < 0.35:
        should_escalate = True
        reason = "Low confidence in retrieved context"
    elif "escalate" in state.get("raw_answer", "").lower() or "human agent" in state.get("raw_answer", "").lower():
        should_escalate = True
        reason = "LLM suggested escalation"

    route = "escalate" if should_escalate else "direct"
    print(f"[Node: route_response] Route='{route}'" + (f" Reason='{reason}'" if should_escalate else ""))

    return {**state, "route": route}


def direct_answer_node(state: SupportState) -> SupportState:
    """
    Node 5a: Format and deliver a direct answer.
    """
    response = (
        f"Hello! Here's what I found for you:\n\n"
        f"{state['raw_answer']}\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"Confidence: {'High' if state['confidence'] > 0.6 else 'Medium' if state['confidence'] > 0.4 else 'Low'} "
        f"({state['confidence']:.0%}) | Sources Used: {len(state.get('retrieved_chunks', []))}\n"
        f"Session ID: {state['session_id']}"
    )

    return {**state, "final_response": response, "escalated": False}


def escalate_to_human_node(state: SupportState) -> SupportState:
    """
    Node 5b: HITL Escalation - prepare escalation ticket.
    """
    escalation_ticket = {
        "ticket_id": f"ESC-{state['session_id'][:8].upper()}",
        "query": state["user_query"],
        "intent": state.get("intent", "unknown"),
        "confidence": state.get("confidence", 0),
        "partial_answer": state.get("raw_answer", ""),
        "reason": "Auto-escalated by system"
    }

    print(f"[Node: escalate_to_human] Ticket created: {escalation_ticket['ticket_id']}")

    response = (
        f"I'm connecting you with a human support agent.\n\n"
        f"Ticket ID: {escalation_ticket['ticket_id']}\n"
        f"Your query has been forwarded to our support team.\n\n"
        f"While you wait, here's what I found (may be incomplete):\n"
        f"{state.get('raw_answer', 'No partial answer available.')}\n\n"
        f"A human agent will respond within 2-4 hours during business hours."
    )

    return {
        **state,
        "final_response": response,
        "escalated": True,
        "human_response": None  # Will be filled when human responds
    }


def human_review_node(state: SupportState) -> SupportState:
    """
    Node 6: HITL - Simulate human agent review.
    In production, this would pause the graph and wait for human input.
    """
    # In real HITL, this node would interrupt and wait
    # Here we simulate with a placeholder
    human_input = state.get("human_response")

    if human_input:
        final = f"[Human Agent Response]\n{human_input}\n\nTicket: {state['session_id']}"
        print(f"[Node: human_review] Human responded: {human_input[:50]}...")
    else:
        final = state["final_response"]  # Keep escalation message
        print("[Node: human_review] Awaiting human input (HITL interrupt)")

    return {**state, "final_response": final}


# ─────────────────────────────────────────────
# CONDITIONAL EDGE FUNCTIONS
# ─────────────────────────────────────────────

def should_escalate(state: SupportState) -> Literal["direct_answer", "escalate_to_human"]:
    """Conditional edge: route based on escalation decision."""
    if state.get("route") == "escalate":
        return "escalate_to_human"
    return "direct_answer"


# ─────────────────────────────────────────────
# GRAPH BUILDER
# ─────────────────────────────────────────────

def build_support_graph(collection, embed_fn):
    """
    Build and compile the LangGraph workflow.

    Graph topology:
    START → classify_intent → retrieve_context → generate_response
                                                        ↓
                                              route_response (conditional)
                                                 ↓            ↓
                                           direct_answer  escalate_to_human
                                                 ↓            ↓
                                                END      human_review → END
    """

    # Bind collection and embed_fn to retrieve node
    def retrieve_node(state: SupportState) -> SupportState:
        return retrieve_context_node(state, collection=collection, embed_fn=embed_fn)

    graph = StateGraph(SupportState)

    # Add nodes
    graph.add_node("classify_intent", classify_intent_node)
    graph.add_node("retrieve_context", retrieve_node)
    graph.add_node("generate_response", generate_response_node)
    graph.add_node("route_response", route_response_node)
    graph.add_node("direct_answer", direct_answer_node)
    graph.add_node("escalate_to_human", escalate_to_human_node)
    graph.add_node("human_review", human_review_node)

    # Add edges (linear flow)
    graph.add_edge(START, "classify_intent")
    graph.add_edge("classify_intent", "retrieve_context")
    graph.add_edge("retrieve_context", "generate_response")
    graph.add_edge("generate_response", "route_response")

    # Conditional edge (routing)
    graph.add_conditional_edges(
        "route_response",
        should_escalate,
        {
            "direct_answer": "direct_answer",
            "escalate_to_human": "escalate_to_human"
        }
    )

    # Terminal edges
    graph.add_edge("direct_answer", END)
    graph.add_edge("escalate_to_human", "human_review")
    graph.add_edge("human_review", END)

    return graph.compile()
