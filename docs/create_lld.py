from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
import os

OUTPUT = "/mnt/user-data/outputs/LLD_RAG_Customer_Support.pdf"
doc = SimpleDocTemplate(OUTPUT, pagesize=letter,
    leftMargin=1*inch, rightMargin=1*inch, topMargin=1*inch, bottomMargin=1*inch)
styles = getSampleStyleSheet()

BLUE = colors.HexColor("#1A3A5C")
ACCENT = colors.HexColor("#2E86AB")
GREEN = colors.HexColor("#2D6A4F")
ORANGE = colors.HexColor("#E07B39")
LIGHT_BG = colors.HexColor("#EEF4FA")
CODE_BG = colors.HexColor("#F5F5F5")
WHITE = colors.white

title_style = ParagraphStyle("TitleStyle", parent=styles["Title"],
    fontSize=24, textColor=BLUE, spaceAfter=6, leading=30, alignment=TA_CENTER)
subtitle_style = ParagraphStyle("SubTitle", parent=styles["Normal"],
    fontSize=12, textColor=ACCENT, spaceAfter=4, alignment=TA_CENTER)
h1 = ParagraphStyle("H1", parent=styles["Heading1"],
    fontSize=16, textColor=BLUE, spaceBefore=18, spaceAfter=8, leading=22)
h2 = ParagraphStyle("H2", parent=styles["Heading2"],
    fontSize=13, textColor=ACCENT, spaceBefore=12, spaceAfter=6, leading=18)
h3 = ParagraphStyle("H3", parent=styles["Heading3"],
    fontSize=11, textColor=GREEN, spaceBefore=8, spaceAfter=4, leading=16)
body = ParagraphStyle("Body", parent=styles["Normal"],
    fontSize=10.5, spaceAfter=6, leading=16, alignment=TA_JUSTIFY)
code = ParagraphStyle("Code", parent=styles["Code"],
    fontSize=8.5, fontName="Courier", spaceAfter=4, leading=13,
    leftIndent=20, backColor=CODE_BG, borderPad=4)
bullet_style = ParagraphStyle("Bullet", parent=styles["Normal"],
    fontSize=10.5, spaceAfter=4, leading=16, leftIndent=20)
caption = ParagraphStyle("Caption", parent=styles["Normal"],
    fontSize=9, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=4)

def HR():
    return HRFlowable(width="100%", thickness=1.5, color=ACCENT, spaceAfter=8, spaceBefore=8)
def sp(n=10):
    return Spacer(1, n)
def B(t): return Paragraph(t, body)
def Bul(t): return Paragraph(f"&#x2022; &nbsp;{t}", bullet_style)
def Code(t): return Paragraph(t.replace('\n','<br/>').replace(' ','&nbsp;'), code)

def make_table(data, widths, header_color=BLUE):
    t = Table(data, colWidths=widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0),(-1,0), header_color),
        ("TEXTCOLOR",  (0,0),(-1,0), WHITE),
        ("FONTNAME",   (0,0),(-1,0), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0),(-1,-1), 9),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, LIGHT_BG]),
        ("GRID",       (0,0),(-1,-1), 0.4, colors.HexColor("#BBCCDD")),
        ("VALIGN",     (0,0),(-1,-1), "MIDDLE"),
        ("PADDING",    (0,0),(-1,-1), 6),
        ("TOPPADDING", (0,0),(-1,0), 8),
    ]))
    return t

story = []

# Cover
story += [
    sp(30),
    Paragraph("LOW-LEVEL DESIGN (LLD)", title_style),
    sp(8),
    Paragraph("RAG-Based Customer Support Assistant", subtitle_style),
    Paragraph("Internal Module Design · Data Structures · Workflow · API Specification", subtitle_style),
    sp(10),
    HR(),
    sp(6),
    Paragraph("Internship Final Project &nbsp;|&nbsp; Innomatics Research Labs", caption),
    PageBreak(),
]

# 1. Module-Level Design
story += [
    Paragraph("1. Module-Level Design", h1), HR(),
    B("The system is divided into 8 independent modules, each with a single responsibility. "
      "Modules communicate via well-defined interfaces, enabling substitution of individual "
      "components (e.g., replacing TF-IDF with OpenAI embeddings) without affecting other modules."),
    sp(8),
    make_table([
        ["Module", "File", "Class/Function", "Responsibility"],
        ["Document Processing","ingestion.py","IngestionPipeline.load_file()","Load PDF/TXT to Document objects"],
        ["Chunking","ingestion.py","ChunkingModule.split()","RecursiveCharacterTextSplitter"],
        ["Embedding","ingestion.py","EmbeddingModule","Wraps HuggingFace/TF-IDF models"],
        ["Vector Storage","ingestion.py","VectorStoreModule","ChromaDB CRUD operations"],
        ["Retrieval","rag_app.py","retrieval_node()","similarity_search_with_score()"],
        ["Query Processing","rag_app.py","LLMLayer.generate_answer()","Context-grounded LLM call"],
        ["Graph Execution","rag_app.py","RAGWorkflow._build_graph()","LangGraph StateGraph compile"],
        ["HITL","hitl.py","HITLModule.escalate()","Ticket creation + agent response"],
    ], [1.3*inch, 1.2*inch, 1.8*inch, 2.6*inch]),
    PageBreak(),
]

# 2. Data Structures
story += [
    Paragraph("2. Data Structures", h1), HR(),
    Paragraph("2.1 SupportState — LangGraph State Object", h2),
    B("The SupportState TypedDict is the single source of truth flowing through all graph nodes. "
      "It is immutably updated at each node — no global state is used."),
    sp(6),
    make_table([
        ["Field","Type","Default","Description"],
        ["session_id","str","uuid4()[:8]","Unique session identifier"],
        ["user_query","str","required","Raw user input text"],
        ["intent","str","''","Detected intent: faq/complaint/escalate/unknown"],
        ["retrieved_chunks","List[str]","[]","Top-k relevant text chunks from ChromaDB"],
        ["confidence_score","float","0.0","Average similarity score from retrieval (0–1)"],
        ["hitl_required","bool","False","True if escalation to human is needed"],
        ["generated_answer","str","''","LLM-generated answer (if hitl_required=False)"],
        ["human_response","Optional[str]","None","Agent response (if hitl_required=True)"],
        ["final_response","str","''","Final response returned to user"],
        ["history","List[dict]","[]","Accumulated session log entries"],
    ], [1.4*inch, 1.1*inch, 1.0*inch, 3.4*inch]),
    sp(10),
    Paragraph("2.2 Document Chunk Format", h2),
    make_table([
        ["Field","Type","Example"],
        ["page_content","str","'Returns are accepted within 30 days...'"],
        ["metadata.source","str","'returns_policy.pdf'"],
        ["metadata.page","int","2"],
        ["metadata.chunk_id","str","'doc_0_chunk_4'"],
    ], [1.5*inch, 1.5*inch, 4.0*inch]),
    sp(10),
    Paragraph("2.3 Ticket Object Schema", h2),
    make_table([
        ["Field","Type","Description"],
        ["ticket_id","str","Format: TKT-XXXXXX (unique)"],
        ["session_id","str","Linked RAG session"],
        ["created_at","ISO datetime","Ticket creation timestamp"],
        ["status","str","'open' or 'resolved'"],
        ["priority","str","'high'/'medium'/'low' — derived from intent"],
        ["original_query","str","User's original query text"],
        ["escalation_reason","str","Why HITL was triggered"],
        ["context_provided","List[str]","First 2 retrieved chunks"],
        ["human_response","Optional[str]","Agent's response text"],
        ["resolved_at","Optional[datetime]","Resolution timestamp"],
    ], [1.6*inch, 1.3*inch, 4.0*inch]),
    PageBreak(),
]

# 3. LangGraph Workflow
story += [
    Paragraph("3. LangGraph Workflow Design", h1), HR(),
    Paragraph("3.1 Node Definitions", h2),
    make_table([
        ["Node Name","Function","Input State Fields","Output State Fields"],
        ["input","input_node()","user_query","session_id, hitl_required=False"],
        ["retrieval","retrieval_node()","user_query","retrieved_chunks, confidence_score"],
        ["intent_routing","intent_routing_node()","user_query, confidence_score","intent, hitl_required"],
        ["answer","answer_node()","user_query, retrieved_chunks","generated_answer, final_response"],
        ["hitl","hitl_node()","session_id, user_query, intent","human_response, final_response"],
        ["output","output_node()","all fields","history (appended)"],
    ], [1.1*inch, 1.4*inch, 1.9*inch, 2.5*inch]),
    sp(8),
    Paragraph("3.2 Edge Definitions", h2),
    make_table([
        ["From Node","Edge Type","To Node","Condition"],
        ["input","Direct","retrieval","Always"],
        ["retrieval","Direct","intent_routing","Always"],
        ["intent_routing","Conditional","answer","hitl_required == False"],
        ["intent_routing","Conditional","hitl","hitl_required == True"],
        ["answer","Direct","output","Always"],
        ["hitl","Direct","output","Always"],
        ["output","Direct","END","Always (graph terminates)"],
    ], [1.3*inch, 1.1*inch, 1.3*inch, 3.2*inch]),
    sp(8),
    Paragraph("3.3 State Transition Logic", h2),
    B("The following pseudocode describes the conditional routing function:"),
    sp(4),
    Code("""def route_after_intent(state: SupportState) -> str:
    # Escalation triggers (any one sufficient):
    # 1. User explicitly requested escalation (intent == 'escalate')
    # 2. Low retrieval confidence (score < 0.30)
    # 3. No relevant context found in knowledge base
    if state['hitl_required']:
        return 'hitl'   # → HITL node
    return 'answer'     # → LLM answer node"""),
    PageBreak(),
]

# 4. Conditional Routing Logic
story += [
    Paragraph("4. Conditional Routing Logic", h1), HR(),
    Paragraph("4.1 Intent Detection Algorithm", h2),
    B("Intent detection uses a priority-ordered keyword classifier. The algorithm evaluates "
      "escalation keywords first (highest priority), then complaint signals, then FAQ patterns."),
    sp(6),
    make_table([
        ["Priority","Intent","Trigger Keywords / Conditions","Action"],
        ["1 (Highest)","escalate","manager, supervisor, escalate, furious, unacceptable, lawsuit","→ HITL always"],
        ["2","complaint","broken, not working, failed, error, issue, disappointing","→ Answer (unless high negative)"],
        ["3","faq","how, what, when, where, policy, price, can I","→ Answer node"],
        ["4 (Lowest)","unknown","No keyword match","→ HITL if confidence < 0.30"],
    ], [0.6*inch, 0.8*inch, 3.2*inch, 1.5*inch]),
    sp(10),
    Paragraph("4.2 HITL Escalation Decision Matrix", h2),
    make_table([
        ["Condition","Threshold","Decision","Reason"],
        ["Intent == 'escalate'","N/A","HITL","User explicitly requested human"],
        ["confidence_score","< 0.30","HITL","Retrieved context not reliable enough"],
        ["retrieved_chunks","Empty or trivial","HITL","No knowledge base match found"],
        ["Complaint + high negativity","Keyword match","HITL","Risk of customer churn"],
        ["confidence_score",">= 0.30","Answer","Sufficient context available"],
    ], [1.8*inch, 1.1*inch, 0.8*inch, 3.2*inch]),
    PageBreak(),
]

# 5. HITL Design
story += [
    Paragraph("5. HITL Module Design", h1), HR(),
    Paragraph("5.1 Escalation Flow", h2),
    make_table([
        ["Step","Action","Component","Output"],
        ["1","Escalation triggered","intent_routing_node","hitl_required=True"],
        ["2","Ticket created","TicketSystem.create_ticket()","Ticket ID (TKT-XXXXXX)"],
        ["3","Priority assigned","_get_priority(intent)","high/medium/low"],
        ["4","Agent notified","_notify_agent()","Webhook/Slack/Email"],
        ["5","Human reviews ticket","External agent UI","Agent reads query + context"],
        ["6","Agent submits response","resolve_ticket()","Response text"],
        ["7","Response delivered","hitl_node → output_node","final_response set"],
    ], [0.4*inch, 2.0*inch, 2.0*inch, 2.5*inch]),
    sp(8),
    Paragraph("5.2 Priority Classification", h2),
    make_table([
        ["Intent","Priority","SLA Target","Notification Channel"],
        ["escalate","HIGH","2 business hours","Slack + Email + SMS"],
        ["complaint","MEDIUM","24 hours","Slack + Email"],
        ["faq","LOW","48 hours","Email only"],
        ["unknown","LOW","48 hours","Email only"],
    ], [1.2*inch, 1.0*inch, 1.5*inch, 3.2*inch]),
    PageBreak(),
]

# 6. API / Interface Design
story += [
    Paragraph("6. API and Interface Design", h1), HR(),
    Paragraph("6.1 Core Function Signature", h2),
    Code("""# Main entry point
def run(query: str, session_id: str = None) -> SupportState:
    \"\"\"
    Execute RAG workflow for a user query.
    Returns: Complete SupportState with final_response
    \"\"\"

# Example usage:
workflow = RAGWorkflow(ingestion_pipeline, llm_layer)
result = workflow.run("What is your return policy?")
print(result['final_response'])   # Answer string
print(result['intent'])           # 'faq'
print(result['confidence_score']) # 0.78
print(result['hitl_required'])    # False"""),
    sp(8),
    Paragraph("6.2 Response Object Schema", h2),
    make_table([
        ["Field","Type","Description"],
        ["final_response","str","The answer or escalation message to display to user"],
        ["intent","str","Detected intent: faq / complaint / escalate / unknown"],
        ["confidence_score","float","Retrieval confidence 0.0–1.0"],
        ["hitl_required","bool","Whether human intervention was triggered"],
        ["session_id","str","Session identifier for tracking"],
        ["history","List[dict]","List of all query logs in this session"],
    ], [1.5*inch, 1.0*inch, 4.4*inch]),
    PageBreak(),
]

# 7. Error Handling
story += [
    Paragraph("7. Error Handling", h1), HR(),
    make_table([
        ["Error Scenario","Detection Point","Handling Strategy","User Response"],
        ["PDF file not found","IngestionPipeline.load_file()","FileNotFoundError → log","'Knowledge base unavailable'"],
        ["No relevant chunks","retrieval_node","Empty list detected","Trigger HITL (no context)"],
        ["LLM API timeout","LLMLayer._call_anthropic()","try/except + retry x2","HITL fallback"],
        ["LLM API key missing","LLMLayer.__init__()","Use mock mode","Mock answer returned"],
        ["ChromaDB corruption","VectorStoreModule.load()","Re-ingest triggered","Brief delay + retry"],
        ["Invalid user input","input_node","Strip + length check","'Please provide a valid question'"],
        ["Ticket system failure","TicketSystem._save()","Log error, continue","Response delivered without ticket"],
    ], [1.6*inch, 1.6*inch, 1.8*inch, 1.9*inch]),
    sp(16),
    HR(),
    Paragraph("End of Low-Level Design Document", caption),
    Paragraph("RAG Customer Support Assistant — Innomatics Research Labs Internship Project", caption),
]

doc.build(story)
print(f"LLD saved to: {OUTPUT}")