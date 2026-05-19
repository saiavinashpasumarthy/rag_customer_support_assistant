"""
RAG-Based Customer Support Assistant
Main Application Entry Point

Usage:
    python app.py                    # Interactive CLI mode
    python app.py --demo             # Run demo queries
    python app.py --pdf <path>       # Load custom PDF knowledge base
    python app.py --query "your question"  # Single query mode
"""

import sys
import os
import uuid
import argparse

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from rag_pipeline import (
    load_pdf_text,
    load_sample_knowledge_base,
    chunk_text,
    get_embedding_function,
    build_vector_store,
)
from graph_workflow import build_support_graph


# ─────────────────────────────────────────────
# SYSTEM INITIALIZATION
# ─────────────────────────────────────────────

def initialize_system(pdf_path: str = None) -> tuple:
    """
    Full pipeline initialization:
    1. Load knowledge base (PDF or sample)
    2. Chunk text
    3. Generate embeddings
    4. Store in ChromaDB
    5. Build LangGraph workflow
    """
    print("\n" + "="*60)
    print("   RAG CUSTOMER SUPPORT ASSISTANT - Initializing")
    print("="*60)

    # Step 1: Load knowledge base
    if pdf_path and os.path.exists(pdf_path):
        print(f"\n[1/5] Loading PDF: {pdf_path}")
        text = load_pdf_text(pdf_path)
        print(f"      Loaded {len(text.split())} words")
    else:
        print("\n[1/5] Loading sample knowledge base...")
        text = load_sample_knowledge_base()
        print(f"      Loaded {len(text.split())} words from built-in KB")

    # Step 2: Chunk
    print("\n[2/5] Chunking document (size=500, overlap=50)...")
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    print(f"      Created {len(chunks)} chunks")

    # Step 3: Embeddings
    print("\n[3/5] Loading embedding model...")
    embed_fn = get_embedding_function()

    # Step 4: Vector store
    print("\n[4/5] Building ChromaDB vector store...")
    collection, embed_fn = build_vector_store(chunks, embed_fn)

    # Step 5: Graph
    print("\n[5/5] Compiling LangGraph workflow...")
    graph = build_support_graph(collection, embed_fn)
    print("      Graph compiled: 7 nodes, conditional routing + HITL")

    print("\n" + "="*60)
    print("   ✓ System Ready!")
    print("="*60 + "\n")

    return graph


# ─────────────────────────────────────────────
# QUERY RUNNER
# ─────────────────────────────────────────────

def run_query(graph, query: str, human_response: str = None) -> dict:
    """Run a single query through the RAG pipeline."""
    initial_state = {
        "user_query": query,
        "session_id": str(uuid.uuid4()),
        "intent": "",
        "retrieved_chunks": [],
        "raw_answer": "",
        "confidence": 0.0,
        "route": "direct",
        "final_response": "",
        "escalated": False,
        "human_response": human_response,
        "error": None
    }

    print(f"\n{'─'*60}")
    print(f"  User: {query}")
    print(f"{'─'*60}")

    result = graph.invoke(initial_state)

    print(f"\n  Assistant ({result['intent']} | {'ESCALATED' if result['escalated'] else 'AUTO-ANSWERED'}):")
    print(f"\n{result['final_response']}\n")

    return result


# ─────────────────────────────────────────────
# DEMO MODE
# ─────────────────────────────────────────────

DEMO_QUERIES = [
    "How do I reset my password?",
    "What payment methods do you accept?",
    "I keep getting Error 429 from the API",
    "I want to speak to a human agent about my complaint",
    "What is the refund policy?",
    "How long does shipping take?",
    "Can you explain quantum entanglement in detail?",  # Out-of-scope → escalation
    "How do I cancel my subscription?",
    "Is TechFlow GDPR compliant?",
    "What's the uptime SLA for Enterprise plan?",
]

def run_demo(graph):
    """Run all demo queries."""
    print("\n" + "🚀 DEMO MODE — Running sample queries\n")
    results = []
    for i, query in enumerate(DEMO_QUERIES, 1):
        print(f"\n[Query {i}/{len(DEMO_QUERIES)}]")
        result = run_query(graph, query)
        results.append({
            "query": query,
            "intent": result["intent"],
            "confidence": result["confidence"],
            "escalated": result["escalated"]
        })

    # Summary report
    print("\n" + "="*60)
    print("  DEMO SUMMARY REPORT")
    print("="*60)
    print(f"  {'Query':<45} {'Intent':<15} {'Conf':>5} {'Route'}")
    print(f"  {'─'*45} {'─'*15} {'─'*5} {'─'*8}")
    for r in results:
        route = "ESCALATED" if r["escalated"] else "DIRECT"
        print(f"  {r['query'][:44]:<45} {r['intent']:<15} {r['confidence']:>5.2f} {route}")
    print("="*60)


# ─────────────────────────────────────────────
# INTERACTIVE CLI
# ─────────────────────────────────────────────

def run_interactive(graph):
    """Interactive CLI chat mode."""
    print("=" * 60)
    print("  RAG Customer Support Assistant")
    print("  Type 'quit' to exit | 'demo' for sample queries")
    print("=" * 60 + "\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if query.lower() == "demo":
            run_demo(graph)
            continue

        run_query(graph, query)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RAG Customer Support Assistant")
    parser.add_argument("--pdf", type=str, help="Path to PDF knowledge base")
    parser.add_argument("--demo", action="store_true", help="Run demo queries")
    parser.add_argument("--query", type=str, help="Single query mode")
    args = parser.parse_args()

    graph = initialize_system(pdf_path=args.pdf)

    if args.demo:
        run_demo(graph)
    elif args.query:
        run_query(graph, args.query)
    else:
        run_interactive(graph)


if __name__ == "__main__":
    main()