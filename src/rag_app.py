"""
RAG-Based Customer Support Assistant
=====================================
Uses LangGraph for workflow orchestration + ChromaDB for vector storage + HITL escalation
"""

import os
import json
import time
import uuid
from typing import TypedDict, Annotated, List, Optional
from pathlib import Path

# LangChain & LangGraph imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END

# ChromaDB
import chromadb

# ─────────────────────────── STATE DEFINITION ────────────────────────────────

class SupportState(TypedDict):
    """State object that flows through the LangGraph nodes."""
    session_id: str
    user_query: str
    intent: str                        # 'faq', 'complaint', 'escalate', 'unknown'
    retrieved_chunks: List[str]
    confidence_score: float
    generated_answer: str
    hitl_required: bool
    human_response: Optional[str]
    final_response: str
    history: List[dict]


# ─────────────────────────── DOCUMENT INGESTION ───────────────────────────────

class DocumentIngestionPipeline:
    """Loads PDF → Chunks → Embeds → Stores in ChromaDB."""

    def __init__(self, persist_dir: str = "./chroma_db"):
        self.persist_dir = persist_dir
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ".", " "],
        )
        self.vectorstore: Optional[Chroma] = None

    def load_pdf(self, pdf_path: str) -> List[Document]:
        """Load and parse a PDF file."""
        print(f"[INGESTION] Loading PDF: {pdf_path}")
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        print(f"[INGESTION] Loaded {len(docs)} pages")
        return docs

    def chunk_documents(self, docs: List[Document]) -> List[Document]:
        """Split documents into smaller chunks."""
        chunks = self.text_splitter.split_documents(docs)
        print(f"[INGESTION] Created {len(chunks)} chunks (size=500, overlap=50)")
        return chunks

    def ingest(self, pdf_path: str) -> "DocumentIngestionPipeline":
        """Full ingestion pipeline: Load → Chunk → Embed → Store."""
        docs = self.load_pdf(pdf_path)
        chunks = self.chunk_documents(docs)
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_model,
            persist_directory=self.persist_dir,
            collection_name="customer_support_kb",
        )
        print(f"[INGESTION] Stored {len(chunks)} embeddings in ChromaDB at '{self.persist_dir}'")
        return self

    def load_existing(self) -> "DocumentIngestionPipeline":
        """Load an existing ChromaDB collection."""
        self.vectorstore = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embedding_model,
            collection_name="customer_support_kb",
        )
        print(f"[INGESTION] Loaded existing ChromaDB from '{self.persist_dir}'")
        return self

    def retrieve(self, query: str, k: int = 4) -> List[tuple]:
        """Retrieve top-k relevant chunks with similarity scores."""
        if not self.vectorstore:
            raise RuntimeError("Vectorstore not initialized. Run ingest() first.")
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return results  # List of (Document, score)


# ─────────────────────────── LLM LAYER (Mock + Anthropic) ────────────────────

class LLMLayer:
    """
    LLM abstraction. Uses Anthropic API if available, else mock responses.
    Replace ANTHROPIC_API_KEY with your key in production.
    """

    def __init__(self):
        self.api_key = os.getenv("ANTHROPIC_API_KEY", "")
        self.use_real_llm = bool(self.api_key)

    def detect_intent(self, query: str) -> str:
        """Classify user intent from query text."""
        query_lower = query.lower()
        # Rule-based intent detection (production: use embedding classifier)
        escalation_keywords = ["angry", "furious", "lawsuit", "refund urgent", "unacceptable",
                                "speak to manager", "speak to a manager", "human agent", "escalate",
                                "complaint", "manager", "supervisor"]
        faq_keywords = ["how", "what", "when", "where", "can i", "do you", "is there",
                        "policy", "price", "cost", "hours", "contact"]
        complaint_keywords = ["not working", "broken", "failed", "issue", "problem",
                               "wrong", "error", "disappointed", "unhappy"]

        if any(k in query_lower for k in escalation_keywords):
            return "escalate"
        elif any(k in query_lower for k in complaint_keywords):
            return "complaint"
        elif any(k in query_lower for k in faq_keywords):
            return "faq"
        else:
            return "unknown"

    def generate_answer(self, query: str, context_chunks: List[str]) -> dict:
        """Generate an answer given query + retrieved context."""
        context = "\n\n".join(context_chunks)

        if self.use_real_llm:
            return self._call_anthropic(query, context)
        else:
            return self._mock_generate(query, context)

    def _call_anthropic(self, query: str, context: str) -> dict:
        """Real Anthropic API call."""
        import anthropic
        client = anthropic.Anthropic(api_key=self.api_key)
        prompt = f"""You are a helpful customer support assistant.
Use ONLY the context below to answer the customer's question.
If the context does not contain enough information, say so clearly.

CONTEXT:
{context}

CUSTOMER QUESTION:
{query}

Provide a concise, helpful answer:"""

        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = message.content[0].text
        confidence = 0.85 if len(context) > 100 else 0.35
        return {"answer": answer, "confidence": confidence}

    def _mock_generate(self, query: str, context: str) -> dict:
        """Mock LLM response for demo / no-API-key mode."""
        if not context.strip():
            return {
                "answer": "I'm sorry, I couldn't find relevant information in our knowledge base to answer your question.",
                "confidence": 0.1,
            }
        # Simulate a contextual answer
        snippet = context[:300].strip()
        answer = (
            f"Based on our knowledge base: {snippet}...\n\n"
            f"For your question about '{query[:60]}', "
            "please review the above information or contact our support team for further assistance."
        )
        confidence = min(0.9, 0.4 + len(context) * 0.001)
        return {"answer": answer, "confidence": confidence}


# ─────────────────────────── LANGGRAPH NODES ─────────────────────────────────

class RAGWorkflow:
    """
    LangGraph-based workflow:

    [input_node] → [retrieval_node] → [intent_routing_node]
                                             ↓
                              [answer_node] ─ or ─ [hitl_node]
                                             ↓
                                       [output_node]
    """

    def __init__(self, ingestion: DocumentIngestionPipeline, llm: LLMLayer):
        self.ingestion = ingestion
        self.llm = llm
        self.graph = self._build_graph()

    # ── Node definitions ──────────────────────────────────────────────────────

    def input_node(self, state: SupportState) -> SupportState:
        """Validate and preprocess the incoming query."""
        print(f"\n[NODE: input] Query received: '{state['user_query'][:80]}'")
        state["session_id"] = state.get("session_id") or str(uuid.uuid4())[:8]
        state["hitl_required"] = False
        state["human_response"] = None
        return state

    def retrieval_node(self, state: SupportState) -> SupportState:
        """Retrieve relevant chunks from ChromaDB."""
        print(f"[NODE: retrieval] Searching knowledge base...")
        results = self.ingestion.retrieve(state["user_query"], k=4)

        chunks = []
        scores = []
        for doc, score in results:
            chunks.append(doc.page_content)
            scores.append(float(score))

        state["retrieved_chunks"] = chunks
        # ChromaDB distance: lower = more similar (L2); convert to confidence
        avg_distance = sum(scores) / len(scores) if scores else 1.0
        state["confidence_score"] = max(0.0, 1.0 - avg_distance)
        print(f"[NODE: retrieval] Retrieved {len(chunks)} chunks, confidence={state['confidence_score']:.2f}")
        return state

    def intent_routing_node(self, state: SupportState) -> SupportState:
        """Detect intent and decide if HITL is needed."""
        print(f"[NODE: intent_routing] Detecting intent...")
        intent = self.llm.detect_intent(state["user_query"])
        state["intent"] = intent
        print(f"[NODE: intent_routing] Intent = '{intent}'")

        # Escalation criteria
        low_confidence = state["confidence_score"] < 0.3
        no_context = len(state["retrieved_chunks"]) == 0 or all(
            len(c.strip()) < 20 for c in state["retrieved_chunks"]
        )
        explicit_escalation = intent == "escalate"

        state["hitl_required"] = low_confidence or no_context or explicit_escalation
        if state["hitl_required"]:
            reason = []
            if low_confidence:
                reason.append("low confidence")
            if no_context:
                reason.append("no relevant context")
            if explicit_escalation:
                reason.append("explicit escalation request")
            print(f"[NODE: intent_routing] HITL required: {', '.join(reason)}")
        return state

    def answer_node(self, state: SupportState) -> SupportState:
        """Generate answer using LLM + retrieved context."""
        print(f"[NODE: answer] Generating response with LLM...")
        result = self.llm.generate_answer(state["user_query"], state["retrieved_chunks"])
        state["generated_answer"] = result["answer"]
        state["confidence_score"] = result["confidence"]
        state["final_response"] = result["answer"]
        print(f"[NODE: answer] Answer generated (confidence={result['confidence']:.2f})")
        return state

    def hitl_node(self, state: SupportState) -> SupportState:
        """Human-in-the-Loop: Simulate or request human escalation."""
        print(f"[NODE: hitl] 🚨 Escalating to human agent...")
        print(f"[NODE: hitl] Session ID: {state['session_id']}")
        print(f"[NODE: hitl] Original query: {state['user_query']}")

        # In production: push to ticketing system, Slack, etc.
        # For demo: simulate human response after a short pause
        time.sleep(0.5)
        simulated_human_response = (
            "Hi! A human support agent has reviewed your query. "
            "We sincerely apologize for any inconvenience. "
            "A specialist will contact you within 24 hours at your registered email. "
            f"Your ticket ID is #{state['session_id'].upper()}. "
            "Is there anything else I can help you with in the meantime?"
        )
        state["human_response"] = simulated_human_response
        state["final_response"] = simulated_human_response
        print(f"[NODE: hitl] Human response generated for ticket #{state['session_id'].upper()}")
        return state

    def output_node(self, state: SupportState) -> SupportState:
        """Format and finalize the response."""
        print(f"[NODE: output] Finalizing response...")
        # Log to history
        entry = {
            "session_id": state["session_id"],
            "query": state["user_query"],
            "intent": state["intent"],
            "confidence": round(state["confidence_score"], 2),
            "hitl": state["hitl_required"],
            "response": state["final_response"],
        }
        state["history"] = state.get("history", []) + [entry]
        return state

    # ── Conditional edge ──────────────────────────────────────────────────────

    def route_after_intent(self, state: SupportState) -> str:
        """Routing function: decides 'answer' or 'hitl' path."""
        return "hitl" if state["hitl_required"] else "answer"

    # ── Graph construction ────────────────────────────────────────────────────

    def _build_graph(self) -> StateGraph:
        """Build and compile the LangGraph state machine."""
        builder = StateGraph(SupportState)

        # Add nodes
        builder.add_node("input", self.input_node)
        builder.add_node("retrieval", self.retrieval_node)
        builder.add_node("intent_routing", self.intent_routing_node)
        builder.add_node("answer", self.answer_node)
        builder.add_node("hitl", self.hitl_node)
        builder.add_node("output", self.output_node)

        # Set entry point
        builder.set_entry_point("input")

        # Define edges
        builder.add_edge("input", "retrieval")
        builder.add_edge("retrieval", "intent_routing")

        # Conditional routing after intent detection
        builder.add_conditional_edges(
            "intent_routing",
            self.route_after_intent,
            {"answer": "answer", "hitl": "hitl"},
        )

        builder.add_edge("answer", "output")
        builder.add_edge("hitl", "output")
        builder.add_edge("output", END)

        return builder.compile()

    # ── Public interface ──────────────────────────────────────────────────────

    def run(self, query: str, session_id: str = None) -> dict:
        """Execute the full RAG workflow for a given query."""
        initial_state: SupportState = {
            "session_id": session_id or str(uuid.uuid4())[:8],
            "user_query": query,
            "intent": "",
            "retrieved_chunks": [],
            "confidence_score": 0.0,
            "generated_answer": "",
            "hitl_required": False,
            "human_response": None,
            "final_response": "",
            "history": [],
        }
        result = self.graph.invoke(initial_state)
        return result


# ─────────────────────────── CLI INTERFACE ───────────────────────────────────

def run_demo():
    """Run a demo with sample queries against a mock knowledge base."""
    print("=" * 65)
    print("   RAG Customer Support Assistant (LangGraph + HITL Demo)")
    print("=" * 65)

    # Create a mock knowledge base text file if no PDF is available
    kb_path = Path("./data/knowledge_base.txt")
    kb_path.parent.mkdir(exist_ok=True)

    if not kb_path.exists():
        sample_kb = """
Customer Support Knowledge Base
================================

RETURNS & REFUNDS
We accept returns within 30 days of purchase. Items must be in original condition.
Refunds are processed within 5-7 business days after we receive the returned item.
To initiate a return, log into your account and select 'Return Item' under Orders.
Digital products are non-refundable once downloaded.

SHIPPING & DELIVERY
Standard shipping takes 5-7 business days.
Express shipping (2 business days) is available for $15.
Free shipping on all orders over $50.
International shipping is available to over 30 countries.

ACCOUNT MANAGEMENT
To reset your password, click 'Forgot Password' on the login page.
You can update billing information under Account > Payment Methods.
To cancel your subscription, go to Account > Subscription > Cancel.
Your data can be exported from Account > Privacy > Download Data.

PRODUCT WARRANTY
All products come with a 1-year limited warranty.
Warranty covers manufacturing defects but not physical damage.
Contact warranty@support.com or call 1-800-555-0100 for warranty claims.

TECHNICAL SUPPORT
Our support team is available Monday-Friday 9 AM to 6 PM EST.
Live chat support is available 24/7 on our website.
Email support response time is within 24 hours.
Phone support: 1-800-555-0199
"""
        kb_path.write_text(sample_kb)
        print(f"[SETUP] Created sample knowledge base at '{kb_path}'")

    # Initialize pipeline using the text file directly as chunks
    print("\n[SETUP] Initializing embedding pipeline...")
    ingestion = DocumentIngestionPipeline(persist_dir="./chroma_db")

    # Load from text as Document objects (bypass PDF loader for demo)
    from langchain_core.documents import Document as LCDoc
    text_content = kb_path.read_text()
    raw_docs = [LCDoc(page_content=text_content, metadata={"source": "knowledge_base.txt"})]
    chunks = ingestion.chunk_documents(raw_docs)
    ingestion.vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=ingestion.embedding_model,
        persist_directory="./chroma_db_demo",
        collection_name="demo_kb",
    )
    ingestion.persist_dir = "./chroma_db_demo"

    llm = LLMLayer()
    workflow = RAGWorkflow(ingestion=ingestion, llm=llm)

    # Demo queries
    sample_queries = [
        "How do I return a product?",
        "What is your shipping policy?",
        "I want to speak to a manager, this is unacceptable!",
        "How long does warranty last?",
        "Can I get information about quantum teleportation devices?",  # low confidence
    ]

    print("\n" + "─" * 65)
    print("Running sample queries through RAG workflow...")
    print("─" * 65)

    for i, query in enumerate(sample_queries, 1):
        print(f"\n{'═' * 65}")
        print(f"[QUERY {i}/{len(sample_queries)}] {query}")
        print("─" * 65)
        result = workflow.run(query)
        print(f"\n🤖 RESPONSE:")
        print(result["final_response"])
        print(f"\n📊 Meta | Intent: {result['intent']} | "
              f"Confidence: {result['confidence_score']:.2f} | "
              f"HITL: {result['hitl_required']}")

    print(f"\n{'═' * 65}")
    print("Demo complete. Workflow executed successfully.")


if __name__ == "__main__":
    run_demo()
