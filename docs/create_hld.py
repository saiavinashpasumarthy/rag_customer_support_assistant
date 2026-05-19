"""Generate HLD PDF using ReportLab"""
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
import os

OUTPUT = "/mnt/user-data/outputs/HLD_RAG_Customer_Support.pdf"
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

# ── Styles ─────────────────────────────────────────────────────────────────

doc = SimpleDocTemplate(OUTPUT, pagesize=letter,
    leftMargin=1*inch, rightMargin=1*inch, topMargin=1*inch, bottomMargin=1*inch)
styles = getSampleStyleSheet()

BLUE = colors.HexColor("#1A3A5C")
ACCENT = colors.HexColor("#2E86AB")
LIGHT_BG = colors.HexColor("#EEF4FA")
ORANGE = colors.HexColor("#E07B39")
WHITE = colors.white

title_style = ParagraphStyle("TitleStyle", parent=styles["Title"],
    fontSize=24, textColor=BLUE, spaceAfter=6, leading=30, alignment=TA_CENTER)
subtitle_style = ParagraphStyle("SubTitle", parent=styles["Normal"],
    fontSize=13, textColor=ACCENT, spaceAfter=4, alignment=TA_CENTER)
h1 = ParagraphStyle("H1", parent=styles["Heading1"],
    fontSize=16, textColor=BLUE, spaceBefore=18, spaceAfter=8,
    borderPad=4, leading=22)
h2 = ParagraphStyle("H2", parent=styles["Heading2"],
    fontSize=13, textColor=ACCENT, spaceBefore=12, spaceAfter=6, leading=18)
body = ParagraphStyle("Body", parent=styles["Normal"],
    fontSize=10.5, spaceAfter=6, leading=16, alignment=TA_JUSTIFY)
bullet_style = ParagraphStyle("Bullet", parent=styles["Normal"],
    fontSize=10.5, spaceAfter=4, leading=16, leftIndent=20, bulletIndent=8)
caption = ParagraphStyle("Caption", parent=styles["Normal"],
    fontSize=9, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=4)

def HR():
    return HRFlowable(width="100%", thickness=1.5, color=ACCENT, spaceAfter=8, spaceBefore=8)

def section_header(text):
    return Paragraph(text, h1)

def sub_header(text):
    return Paragraph(text, h2)

def body_text(text):
    return Paragraph(text, body)

def bullet(text):
    return Paragraph(f"• &nbsp;{text}", bullet_style)

def sp(n=12):
    return Spacer(1, n)

# ── Color Table Helper ─────────────────────────────────────────────────────

def color_table(data, col_widths, header=True):
    t = Table(data, colWidths=col_widths)
    style = [
        ("BACKGROUND", (0,0), (-1,0), BLUE),
        ("TEXTCOLOR",  (0,0), (-1,0), WHITE),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0), (-1,-1), 9.5),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, LIGHT_BG]),
        ("GRID",       (0,0), (-1,-1), 0.5, colors.HexColor("#BBCCDD")),
        ("ALIGN",      (0,0), (-1,-1), "LEFT"),
        ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
        ("PADDING",    (0,0), (-1,-1), 6),
        ("TOPPADDING", (0,0), (-1,0), 8),
        ("BOTTOMPADDING", (0,0), (-1,0), 8),
    ]
    t.setStyle(TableStyle(style))
    return t

# ── Content ────────────────────────────────────────────────────────────────

story = []

# Cover
story += [
    sp(30),
    Paragraph("HIGH-LEVEL DESIGN (HLD)", title_style),
    sp(8),
    Paragraph("RAG-Based Customer Support Assistant", subtitle_style),
    Paragraph("with LangGraph Workflow Orchestration &amp; Human-in-the-Loop (HITL)", subtitle_style),
    sp(10),
    HR(),
    sp(6),
    Paragraph("Internship Final Project &nbsp;|&nbsp; Innomatics Research Labs", caption),
    Paragraph("Technology: Python · LangGraph · ChromaDB · Sentence Transformers · Anthropic Claude", caption),
    PageBreak(),
]

# 1. System Overview
story += [
    section_header("1. System Overview"),
    HR(),
    sub_header("1.1 Problem Definition"),
    body_text(
        "Modern businesses receive thousands of customer queries daily. Manual handling by support "
        "agents is expensive, inconsistent, and slow. Traditional keyword-based chatbots fail on "
        "nuanced or context-dependent questions. This project addresses these limitations by designing "
        "a Retrieval-Augmented Generation (RAG) system that can accurately answer customer queries by "
        "grounding LLM responses in a trusted knowledge base, while escalating complex cases to human agents."
    ),
    sp(6),
    sub_header("1.2 Scope"),
    body_text("The system is designed to handle the following interactions:"),
    bullet("Answering frequently asked questions (FAQ) from a structured PDF knowledge base"),
    bullet("Detecting user intent: FAQ, complaint, escalation request, or unknown"),
    bullet("Routing low-confidence or escalation queries to Human-in-the-Loop (HITL) handlers"),
    bullet("Maintaining session context and logging all interactions for analysis"),
    bullet("Supporting ingestion of new PDF documents without system restart"),
    sp(8),
]

# 2. Architecture Diagram
story += [
    section_header("2. Architecture Diagram"),
    HR(),
    body_text(
        "The following table describes the high-level data flow across all system layers, "
        "from user input to final response delivery:"
    ),
    sp(8),
]

arch_data = [
    ["Layer", "Component", "Technology", "Responsibility"],
    ["Input", "CLI / Web Interface", "Python CLI / FastAPI", "Accepts user query"],
    ["Ingestion", "Document Loader", "PyPDF + LangChain", "Loads PDF pages"],
    ["Ingestion", "Chunking Engine", "RecursiveCharacterTextSplitter", "Splits text into 500-char chunks"],
    ["Embedding", "Embedding Model", "all-MiniLM-L6-v2 (HuggingFace)", "Converts text to 384-dim vectors"],
    ["Storage", "Vector Database", "ChromaDB (persistent)", "Stores and indexes embeddings"],
    ["Retrieval", "Retrieval Layer", "Chroma similarity search", "Top-k nearest chunk retrieval"],
    ["Processing", "LLM Layer", "Anthropic Claude / Mock", "Answer generation from context"],
    ["Orchestration", "Workflow Engine", "LangGraph StateGraph", "Manages multi-node flow"],
    ["Routing", "Intent Classifier", "Rule-based + keyword NLP", "Routes to answer or HITL"],
    ["Escalation", "HITL Module", "Ticket System + Agent", "Human intervention handler"],
    ["Output", "Response Layer", "Formatted JSON / Text", "Delivers final response"],
]
story.append(color_table(arch_data, [1.1*inch, 1.5*inch, 2.0*inch, 2.3*inch]))
story.append(sp(8))

# Architecture ASCII-style flow
story += [
    sub_header("2.1 System Data Flow"),
    body_text(
        "User query enters the system through the Input Layer and is passed to the "
        "LangGraph orchestrator. The graph executes nodes sequentially: Input → Retrieval → "
        "Intent Routing → (Answer Node OR HITL Node) → Output. State is immutably passed "
        "between nodes as a typed dictionary."
    ),
    sp(4),
    color_table([
        ["Step", "Action", "Output"],
        ["1", "User submits query", "Raw text string"],
        ["2", "Query embedding generated", "384-dim float vector"],
        ["3", "ChromaDB similarity search", "Top-4 relevant chunks with scores"],
        ["4", "Intent detection + confidence check", "Intent label + HITL flag"],
        ["5a", "If HITL=False → LLM generates answer", "Contextual answer string"],
        ["5b", "If HITL=True → Ticket created", "Ticket ID + agent response"],
        ["6", "Response formatted and returned", "Final response to user"],
    ], [0.5*inch, 3.5*inch, 2.4*inch]),
    PageBreak(),
]

# 3. Component Description
story += [
    section_header("3. Component Descriptions"),
    HR(),
    sub_header("3.1 Document Loader"),
    body_text(
        "Uses LangChain's PyPDFLoader to read PDF files page by page. Each page is returned "
        "as a LangChain Document object with page_content and metadata (source, page number). "
        "Supports multiple file formats: PDF, TXT, Markdown."
    ),
    sp(4),
    sub_header("3.2 Chunking Strategy"),
    body_text(
        "RecursiveCharacterTextSplitter is used with chunk_size=500 and chunk_overlap=50. "
        "The separator hierarchy [\\n\\n, \\n, '.', ' '] ensures semantic coherence — "
        "paragraphs are preferred split points. Overlap of 50 characters preserves context "
        "at chunk boundaries and reduces answer fragmentation."
    ),
    sp(4),
    sub_header("3.3 Embedding Model"),
    body_text(
        "all-MiniLM-L6-v2 (Sentence Transformers) generates 384-dimensional dense vectors. "
        "This model achieves strong performance on semantic similarity tasks with low latency "
        "(approx. 14,000 sentences/second on CPU). Embeddings are L2-normalized for consistent "
        "cosine similarity computation."
    ),
    sp(4),
    sub_header("3.4 Vector Store — ChromaDB"),
    body_text(
        "ChromaDB stores embeddings with associated metadata in a persistent SQLite-backed "
        "collection. It supports L2 distance and cosine similarity search. The persistent "
        "directory eliminates re-embedding on each startup. ChromaDB was chosen over FAISS "
        "for its simplicity, Python-first API, and built-in persistence."
    ),
    sp(4),
    sub_header("3.5 Retriever"),
    body_text(
        "similarity_search_with_score() retrieves the top-4 most relevant document chunks. "
        "Scores are converted to confidence values (1 - L2_distance) to normalize into [0,1]. "
        "A confidence threshold of 0.30 determines if the system should escalate to HITL."
    ),
    sp(4),
    sub_header("3.6 LLM Layer"),
    body_text(
        "The LLM Layer is abstracted to support multiple backends. In production, it calls "
        "the Anthropic Claude API (claude-sonnet-4-20250514) with a structured RAG prompt. "
        "A mock mode is available when no API key is configured, returning the retrieved "
        "context directly to allow offline testing."
    ),
    sp(4),
    sub_header("3.7 Graph Workflow Engine — LangGraph"),
    body_text(
        "LangGraph implements the workflow as a StateGraph with 6 nodes. The state object "
        "(SupportState TypedDict) flows immutably through nodes. Conditional edges after "
        "intent_routing_node branch the graph into the 'answer' or 'hitl' path."
    ),
    sp(4),
    sub_header("3.8 Routing Layer"),
    body_text(
        "Intent detection uses a rule-based keyword classifier. Keywords are organized into "
        "priority tiers: escalation keywords take highest priority, followed by complaint signals, "
        "then FAQ patterns. Confidence scoring from retrieval serves as a secondary routing signal."
    ),
    sp(4),
    sub_header("3.9 HITL Module"),
    body_text(
        "The HITLModule creates tickets in a JSON-backed TicketSystem, simulates agent "
        "notification (webhook/Slack in production), and generates or relays human responses. "
        "Each ticket has a priority level (high/medium/low) based on intent, a unique ticket ID, "
        "and full query context for agent review."
    ),
    PageBreak(),
]

# 4. Technology Choices
story += [
    section_header("4. Technology Choices"),
    HR(),
    color_table([
        ["Technology", "Alternative", "Why Chosen"],
        ["ChromaDB", "FAISS / Pinecone / Weaviate",
         "Local persistence, zero-config, Python-native, free for self-hosted use"],
        ["LangGraph", "LangChain LCEL / Airflow",
         "Native state machine support, conditional edges, type-safe state objects"],
        ["Sentence Transformers (MiniLM)", "OpenAI Ada / Cohere",
         "Free, offline, fast inference, strong semantic similarity performance"],
        ["RecursiveCharacterTextSplitter", "TokenTextSplitter / NLTK",
         "Language-aware splitting preserves sentence boundaries naturally"],
        ["Anthropic Claude", "OpenAI GPT-4 / Gemini",
         "Strong instruction following, safety-focused, excellent RAG prompt adherence"],
        ["ReportLab / LangChain", "Haystack / LlamaIndex",
         "Modular design allows component replacement; no vendor lock-in"],
    ], [1.6*inch, 1.8*inch, 3.5*inch]),
    PageBreak(),
]

# 5. Scalability
story += [
    section_header("5. Scalability Considerations"),
    HR(),
    sub_header("5.1 Handling Large Documents"),
    body_text(
        "For documents exceeding 1,000 pages, batch ingestion with async embedding generation "
        "is recommended. ChromaDB supports millions of vectors with HNSW indexing. "
        "Chunk size can be increased to 1,000 tokens with parallel batch processing for "
        "faster throughput during ingestion."
    ),
    sp(6),
    sub_header("5.2 Increasing Query Load"),
    body_text(
        "The retrieval layer is read-only and stateless — it can be horizontally scaled behind a "
        "load balancer. LLM calls are the primary bottleneck; async queueing (Celery / Redis) "
        "should be introduced at >100 RPS. ChromaDB can be replaced with a managed vector "
        "database (Pinecone, Weaviate) for distributed multi-instance deployments."
    ),
    sp(6),
    sub_header("5.3 Latency Optimization"),
    color_table([
        ["Optimization", "Technique", "Expected Gain"],
        ["Embedding cache", "Cache frequent query embeddings in Redis", "40% latency reduction"],
        ["Async LLM calls", "Use async/await with streaming", "Better perceived latency"],
        ["Chunk pre-filtering", "Metadata filters before similarity search", "30% search speedup"],
        ["Response caching", "Cache top-N query-response pairs", "Near-zero latency for repeats"],
    ], [1.8*inch, 2.6*inch, 2.5*inch]),
    sp(10),
    HR(),
    Paragraph("End of High-Level Design Document", caption),
    Paragraph("RAG Customer Support Assistant — Innomatics Research Labs Internship Project", caption),
]

doc.build(story)
print(f"HLD saved to: {OUTPUT}")