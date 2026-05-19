# RAG-Based Customer Support Assistant

A production-grade Retrieval-Augmented Generation system with LangGraph workflow orchestration and Human-in-the-Loop (HITL) escalation.

## Features

- **PDF Knowledge Base Ingestion** — Load and chunk any PDF document
- **Semantic Search** — SentenceTransformers + ChromaDB vector store
- **Intent Classification** — Automatic query categorization
- **Conditional Routing** — Smart escalation based on confidence scores
- **HITL Escalation** — Human agent escalation when AI confidence is low
- **LangGraph Orchestration** — 7-node graph with conditional edges

## Architecture

```
PDF → Chunking → Embeddings → ChromaDB
                                    ↓
Query → classify_intent → retrieve_context → generate_response
                                                      ↓
                                            route_response
                                           ↙             ↘
                                    direct_answer    escalate_to_human
                                          ↓                  ↓
                                         END           human_review → END
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Interactive mode
python app.py

# Demo mode (runs 10 sample queries)
python app.py --demo

# Custom PDF knowledge base
python app.py --pdf /path/to/your/document.pdf

# Single query
python app.py --query "How do I reset my password?"
```

## Environment Variables

```bash
ANTHROPIC_API_KEY=your_key_here  # Optional: for Claude LLM
OPENAI_API_KEY=your_key_here     # Optional: for GPT LLM
```

Without an API key, the system uses intelligent rule-based fallback.

## Project Structure

```
rag_project/
├── app.py                    # Main entry point
├── requirements.txt          
├── src/
│   ├── rag_pipeline.py       # Document processing, embeddings, retrieval
│   └── graph_workflow.py     # LangGraph nodes, edges, HITL
├── docs/
│   ├── HLD.pdf               # High-Level Design
│   ├── LLD.pdf               # Low-Level Design
│   └── TechnicalDoc.pdf      # Technical Documentation
└── tests/
    └── test_rag.py           # Test suite
```

## LangGraph Nodes

| Node | Role |
|------|------|
| `classify_intent` | Categorize query (billing/technical/account/etc.) |
| `retrieve_context` | Semantic search in ChromaDB |
| `generate_response` | LLM answer generation with context |
| `route_response` | Decide: direct answer or HITL escalation |
| `direct_answer` | Format and return confident answer |
| `escalate_to_human` | Create escalation ticket |
| `human_review` | HITL interrupt — human agent response |

## Escalation Triggers

- Retrieval confidence < 35%
- User explicitly requests human agent
- No relevant chunks found in KB
- LLM output suggests escalation
- Processing errors