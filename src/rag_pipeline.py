"""
RAG-Based Customer Support Assistant
Core Pipeline: Document Ingestion, Embedding, Retrieval, LLM Generation
"""

import os
import uuid
import json
from typing import Optional
from pathlib import Path
import chromadb
from chromadb.config import Settings


# ─────────────────────────────────────────────
# 1. DOCUMENT PROCESSING MODULE
# ─────────────────────────────────────────────

def load_pdf_text(pdf_path: str) -> str:
    """Load text from a PDF file using pypdf."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text.strip()
    except Exception as e:
        print(f"[PDF Loader] Error: {e}")
        return ""


def load_sample_knowledge_base() -> str:
    """Returns a sample customer support knowledge base if no PDF is provided."""
    return """
CUSTOMER SUPPORT KNOWLEDGE BASE - TechFlow Solutions

## Product Overview
TechFlow offers three main products: TechFlow Basic (free), TechFlow Pro ($29/month), TechFlow Enterprise (custom pricing).

## Billing & Payments
- Billing is on the 1st of each month. 
- We accept Visa, Mastercard, PayPal, and bank transfers.
- Refunds are processed within 5-7 business days.
- Annual plans receive a 20% discount.
- To cancel a subscription, go to Settings > Billing > Cancel Subscription.

## Technical Support
- TechFlow supports Windows 10/11, macOS 12+, and Ubuntu 20.04+.
- Minimum RAM: 4GB (8GB recommended).
- For API issues, check the status page at status.techflow.com.
- API rate limit: 1000 requests/hour for Pro, unlimited for Enterprise.
- Authentication uses OAuth 2.0. Tokens expire after 24 hours.

## Account Management
- Password reset: go to login page, click "Forgot Password", enter your email.
- Two-factor authentication is available in Settings > Security.
- To update email, contact support@techflow.com with ID verification.

## Shipping & Returns (Hardware Products)
- Standard shipping: 5-7 business days.
- Express shipping: 1-2 business days ($15 extra).
- Returns accepted within 30 days in original packaging.
- Defective products replaced free of charge within 1 year.

## Common Error Codes
- Error 401: Unauthorized - check API key.
- Error 403: Forbidden - check permissions.
- Error 429: Too Many Requests - you've exceeded rate limits.
- Error 500: Internal Server Error - contact support.

## Data & Privacy
- Data is stored in AWS US-East-1 and EU-West-1.
- GDPR compliant. Data deletion requests processed within 30 days.
- Backups are performed daily and retained for 90 days.

## Integrations
- Native integrations: Slack, Jira, GitHub, Salesforce, Zapier.
- Webhook support available on Pro and Enterprise plans.
- REST API documentation at docs.techflow.com.

## SLA & Uptime
- Basic: 99.5% uptime guarantee.
- Pro: 99.9% uptime guarantee.
- Enterprise: 99.99% uptime with dedicated support.
- Support hours: Mon-Fri 9am-6pm EST for Basic, 24/7 for Pro/Enterprise.
"""


# ─────────────────────────────────────────────
# 2. CHUNKING MODULE
# ─────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """
    Split text into overlapping chunks.
    Returns list of {'id', 'text', 'metadata'} dicts.
    """
    words = text.split()
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append({
            "id": f"chunk_{chunk_id}",
            "text": chunk_text,
            "metadata": {
                "chunk_index": chunk_id,
                "word_start": start,
                "word_end": end,
                "word_count": end - start
            }
        })
        chunk_id += 1
        start += chunk_size - overlap  # overlap for context continuity

    return chunks


# ─────────────────────────────────────────────
# 3. EMBEDDING + VECTOR STORE MODULE
# ─────────────────────────────────────────────

def get_embedding_function():
    """
    Returns a callable embedding function.
    Uses SentenceTransformers locally (no API key needed).
    Falls back to simple TF-IDF-like hash if not available.
    """
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')

        def embed(texts: list[str]) -> list[list[float]]:
            return model.encode(texts).tolist()

        print("[Embeddings] Using SentenceTransformers (all-MiniLM-L6-v2)")
        return embed

    except ImportError:
        print("[Embeddings] SentenceTransformers not available, using hash-based fallback")

        def embed_fallback(texts: list[str]) -> list[list[float]]:
            """Simple deterministic embedding fallback for demo."""
            import hashlib
            embeddings = []
            for text in texts:
                words = text.lower().split()
                vec = [0.0] * 384
                for i, word in enumerate(words[:384]):
                    h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                    vec[h % 384] += 1.0 / (i + 1)
                norm = sum(x**2 for x in vec) ** 0.5 or 1.0
                vec = [x / norm for x in vec]
                embeddings.append(vec)
            return embeddings

        return embed_fallback


def build_vector_store(chunks: list[dict], embed_fn, collection_name: str = "support_kb") -> chromadb.Collection:
    """
    Store chunk embeddings in ChromaDB (in-memory for portability).
    """
    client = chromadb.Client()

    # Delete if exists (for re-runs)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    print(f"[VectorStore] Embedding {len(chunks)} chunks...")
    embeddings = embed_fn(texts)

    collection.add(
        documents=texts,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas
    )

    print(f"[VectorStore] Stored {len(chunks)} chunks in ChromaDB")
    return collection, embed_fn


# ─────────────────────────────────────────────
# 4. RETRIEVAL MODULE
# ─────────────────────────────────────────────

def retrieve_relevant_chunks(query: str, collection, embed_fn, top_k: int = 3) -> list[dict]:
    """
    Retrieve top-k most relevant chunks for a query.
    """
    query_embedding = embed_fn([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "distances", "metadatas"]
    )

    chunks = []
    for i in range(len(results["documents"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "distance": results["distances"][0][i],
            "metadata": results["metadatas"][0][i],
            "relevance_score": 1 - results["distances"][0][i]  # cosine → similarity
        })

    return chunks


# ─────────────────────────────────────────────
# 5. LLM RESPONSE GENERATION
# ─────────────────────────────────────────────

def generate_answer(query: str, context_chunks: list[dict]) -> dict:
    """
    Generate an answer using retrieved context.
    Uses Anthropic API via direct HTTP (no SDK needed).
    Returns: {'answer': str, 'confidence': float, 'sources_used': int}
    """
    import urllib.request

    context_text = "\n\n".join([
        f"[Source {i+1}]:\n{c['text']}"
        for i, c in enumerate(context_chunks)
    ])

    avg_relevance = sum(c["relevance_score"] for c in context_chunks) / len(context_chunks) if context_chunks else 0

    prompt = f"""You are a helpful customer support assistant. Answer the user's question based ONLY on the provided knowledge base context.

CONTEXT:
{context_text}

USER QUESTION: {query}

Instructions:
- Answer concisely and accurately based on the context
- If the context doesn't contain relevant information, say "I don't have enough information to answer that. Let me escalate this to a human agent."
- Do NOT make up information not in the context
- Be friendly and professional

ANSWER:"""

    # Try Anthropic API
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if api_key:
        try:
            payload = json.dumps({
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 500,
                "messages": [{"role": "user", "content": prompt}]
            }).encode()

            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01"
                }
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read())
                answer = data["content"][0]["text"].strip()
        except Exception as e:
            answer = _fallback_answer(query, context_chunks)
    else:
        answer = _fallback_answer(query, context_chunks)

    return {
        "answer": answer,
        "confidence": round(avg_relevance, 3),
        "sources_used": len(context_chunks)
    }


def _fallback_answer(query: str, context_chunks: list[dict]) -> str:
    """Rule-based answer generation when LLM API is unavailable."""
    if not context_chunks:
        return "I don't have enough information to answer that. Let me escalate this to a human agent."

    best = context_chunks[0]
    if best["relevance_score"] < 0.3:
        return "I couldn't find a confident answer in my knowledge base. I'll escalate this to a human support agent."

    # Extract most relevant sentences
    sentences = best["text"].split(". ")
    query_words = set(query.lower().split())
    scored = []
    for s in sentences:
        s_words = set(s.lower().split())
        score = len(query_words & s_words)
        scored.append((score, s))

    top_sentences = [s for _, s in sorted(scored, reverse=True)[:2]]
    return "Based on our knowledge base: " + ". ".join(top_sentences) + "."
