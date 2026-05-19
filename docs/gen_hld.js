const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
        AlignmentType, HeadingLevel, LevelFormat, BorderStyle, WidthType,
        ShadingType, PageBreak } = require('docx');
const fs = require('fs');

const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };
const headerBorder = { style: BorderStyle.SINGLE, size: 1, color: "1E3A5F" };
const headerBorders = { top: headerBorder, bottom: headerBorder, left: headerBorder, right: headerBorder };

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 360, after: 120 },
    children: [new TextRun({ text, bold: true, size: 32, color: "1E3A5F", font: "Arial" })]
  });
}

function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 240, after: 80 },
    children: [new TextRun({ text, bold: true, size: 26, color: "2E75B6", font: "Arial" })]
  });
}

function h3(text) {
  return new Paragraph({
    spacing: { before: 160, after: 60 },
    children: [new TextRun({ text, bold: true, size: 24, color: "2E75B6", font: "Arial" })]
  });
}

function para(text, opts = {}) {
  return new Paragraph({
    spacing: { before: 60, after: 60 },
    children: [new TextRun({ text, size: 22, font: "Arial", ...opts })]
  });
}

function bullet(text) {
  return new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    spacing: { before: 40, after: 40 },
    children: [new TextRun({ text, size: 22, font: "Arial" })]
  });
}

function tableRow(label, value, isHeader = false) {
  const fill = isHeader ? "1E3A5F" : "FFFFFF";
  const altFill = "EBF3FB";
  return new TableRow({
    children: [
      new TableCell({
        borders,
        width: { size: 3000, type: WidthType.DXA },
        shading: { fill: isHeader ? "1E3A5F" : "EBF3FB", type: ShadingType.CLEAR },
        margins: { top: 80, bottom: 80, left: 120, right: 120 },
        children: [new Paragraph({ children: [new TextRun({ text: label, bold: true, size: 20, color: isHeader ? "FFFFFF" : "1E3A5F", font: "Arial" })] })]
      }),
      new TableCell({
        borders,
        width: { size: 6360, type: WidthType.DXA },
        shading: { fill: isHeader ? "2E75B6" : "FFFFFF", type: ShadingType.CLEAR },
        margins: { top: 80, bottom: 80, left: 120, right: 120 },
        children: [new Paragraph({ children: [new TextRun({ text: value, size: 20, color: isHeader ? "FFFFFF" : "333333", font: "Arial" })] })]
      })
    ]
  });
}

function pageBreak() {
  return new Paragraph({ children: [new PageBreak()] });
}

function divider() {
  return new Paragraph({
    spacing: { before: 120, after: 120 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "2E75B6", space: 1 } },
    children: [new TextRun("")]
  });
}

const doc = new Document({
  numbering: {
    config: [{
      reference: "bullets",
      levels: [{
        level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 360 } } }
      }]
    }]
  },
  styles: {
    default: { document: { run: { font: "Arial", size: 22 } } }
  },
  sections: [{
    properties: {
      page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } }
    },
    children: [
      // TITLE PAGE
      new Paragraph({ spacing: { before: 1440 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "HIGH-LEVEL DESIGN", size: 52, bold: true, color: "1E3A5F", font: "Arial" })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "RAG-Based Customer Support Assistant", size: 36, color: "2E75B6", font: "Arial" })] }),
      new Paragraph({ spacing: { before: 240 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "with LangGraph & Human-in-the-Loop", size: 28, color: "555555", font: "Arial" })] }),
      new Paragraph({ spacing: { before: 480 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Internship Final Project", size: 24, italics: true, color: "777777", font: "Arial" })] }),
      new Paragraph({ spacing: { before: 1200 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "TechFlow Solutions | 2025", size: 22, color: "999999", font: "Arial" })] }),
      divider(),

      // SECTION 1: SYSTEM OVERVIEW
      pageBreak(),
      h1("1. System Overview"),
      h2("1.1 Problem Definition"),
      para("Modern customer support teams are overwhelmed with repetitive queries that could be answered from existing documentation. Manual handling is slow, expensive, and inconsistent. The RAG-Based Customer Support Assistant solves this by automatically retrieving relevant information from a curated knowledge base and generating accurate, context-aware responses using a Large Language Model (LLM)."),
      para("When the AI cannot confidently answer — due to ambiguous queries, missing context, or explicit user request — the system automatically escalates to a human agent via the HITL (Human-in-the-Loop) mechanism."),

      h2("1.2 Scope of the System"),
      bullet("Accept natural language queries from users via CLI or web interface"),
      bullet("Load and index a PDF-based knowledge base"),
      bullet("Retrieve semantically relevant chunks using vector similarity search"),
      bullet("Generate accurate, contextual responses using an LLM"),
      bullet("Classify intent and route queries through a graph-based workflow"),
      bullet("Escalate low-confidence or complex queries to human agents"),
      bullet("Return structured responses with confidence scores and ticket IDs"),

      // SECTION 2: ARCHITECTURE
      pageBreak(),
      h1("2. Architecture Diagram"),
      h2("2.1 System Architecture"),
      para("The system is organized into four main layers: Ingestion, Storage, Processing, and Workflow Orchestration."),
      new Paragraph({ spacing: { before: 200, after: 100 }, children: [new TextRun({ text: "System Architecture (Textual Diagram)", bold: true, size: 22, font: "Arial" })] }),
      new Paragraph({
        spacing: { before: 60, after: 60 },
        shading: { fill: "F0F4F8", type: ShadingType.CLEAR },
        border: { top: border, bottom: border, left: border, right: border },
        children: [new TextRun({ text: "USER (CLI/Web) → [Query Input]", font: "Courier New", size: 20 })]
      }),
      new Paragraph({ children: [new TextRun({ text: "                    ↓", font: "Courier New", size: 20, color: "2E75B6" })] }),
      new Paragraph({ children: [new TextRun({ text: "[LangGraph Workflow Engine]", font: "Courier New", size: 20, bold: true })] }),
      new Paragraph({ children: [new TextRun({ text: "  Node 1: classify_intent", font: "Courier New", size: 20, color: "555555" })] }),
      new Paragraph({ children: [new TextRun({ text: "  Node 2: retrieve_context ← [ChromaDB Vector Store]", font: "Courier New", size: 20, color: "555555" })] }),
      new Paragraph({ children: [new TextRun({ text: "  Node 3: generate_response ← [LLM (Claude/GPT)]", font: "Courier New", size: 20, color: "555555" })] }),
      new Paragraph({ children: [new TextRun({ text: "  Node 4: route_response (conditional edge)", font: "Courier New", size: 20, color: "555555" })] }),
      new Paragraph({ children: [new TextRun({ text: "     ↙ direct_answer     escalate_to_human ↘", font: "Courier New", size: 20, color: "2E75B6" })] }),
      new Paragraph({ children: [new TextRun({ text: "   [User Response]        [Human Agent Portal]", font: "Courier New", size: 20, color: "555555" })] }),
      new Paragraph({ spacing: { before: 200 }, children: [new TextRun({ text: "Document Ingestion Pipeline:", bold: true, size: 22, font: "Arial" })] }),
      new Paragraph({ children: [new TextRun({ text: "PDF File → PyPDF Loader → Text Chunker → SentenceTransformers → ChromaDB", font: "Courier New", size: 20 })] }),

      h2("2.2 Component Overview"),
      new Table({
        width: { size: 9360, type: WidthType.DXA },
        columnWidths: [3000, 6360],
        rows: [
          tableRow("Component", "Description", true),
          tableRow("User Interface", "CLI terminal or web-based chat interface for query submission"),
          tableRow("Document Ingestion", "PDF loading, text extraction, and cleaning pipeline"),
          tableRow("Chunking Module", "Splits documents into overlapping chunks (500 words, 50 overlap)"),
          tableRow("Embedding Engine", "SentenceTransformers (all-MiniLM-L6-v2) — 384-dim vectors"),
          tableRow("ChromaDB", "In-memory/persistent vector database with cosine similarity"),
          tableRow("Retrieval Layer", "Top-3 chunk retrieval with relevance scoring"),
          tableRow("LLM Layer", "Claude Haiku / GPT-3.5 — generates contextual answers"),
          tableRow("LangGraph Engine", "7-node workflow with conditional edges and state management"),
          tableRow("HITL Module", "Escalation ticket creation and human agent integration"),
        ]
      }),

      // SECTION 3: COMPONENT DESCRIPTIONS
      pageBreak(),
      h1("3. Component Descriptions"),
      h2("3.1 Document Loader"),
      para("Uses PyPDF to extract text from PDF files page by page. Handles multi-page documents and concatenates content with newline separators. Falls back to a built-in sample knowledge base if no PDF is provided, enabling zero-setup demos."),

      h2("3.2 Chunking Strategy"),
      para("Text is split using a sliding window approach:"),
      bullet("Chunk size: 500 words — large enough for context, small enough for precision"),
      bullet("Overlap: 50 words — ensures cross-boundary information is not lost"),
      bullet("Each chunk stores metadata: chunk_id, word_start, word_end, word_count"),
      para("The sliding window approach was chosen over sentence-based chunking for predictable chunk sizes and simpler implementation without NLP sentence tokenizers."),

      h2("3.3 Embedding Model"),
      para("SentenceTransformers 'all-MiniLM-L6-v2' is used for semantic embedding generation. This model produces 384-dimensional dense vectors that capture semantic meaning. It runs locally without requiring API keys, making it cost-effective and privacy-preserving. A hash-based fallback embedding is available for offline environments."),

      h2("3.4 Vector Store (ChromaDB)"),
      para("ChromaDB is used for vector storage and retrieval. It supports cosine similarity search, which is appropriate for normalized embedding vectors. The system creates a named collection per knowledge base, supporting potential multi-KB scenarios."),

      h2("3.5 Retriever"),
      para("Retrieves top-3 most relevant chunks using cosine distance queries. Returns chunks sorted by relevance score (1 - cosine_distance). Relevance scores are used downstream for confidence-based routing decisions."),

      h2("3.6 LLM (Claude Haiku)"),
      para("The LLM receives a structured prompt containing: (1) retrieved context chunks, (2) the user query, and (3) behavioral instructions. It generates a concise, context-grounded answer. If the Anthropic API key is unavailable, a rule-based fallback extracts the most relevant sentences from the top chunk."),

      h2("3.7 Graph Workflow Engine (LangGraph)"),
      para("LangGraph orchestrates the 7-node processing pipeline. Each node is a pure function that receives the full state object and returns an updated state. Conditional edges enable dynamic routing based on confidence scores and intent classification."),

      h2("3.8 Routing Layer"),
      para("The route_response node implements escalation logic:"),
      bullet("Confidence < 0.35 → escalate"),
      bullet("Intent = 'escalation_request' → escalate"),
      bullet("Empty retrieval results → escalate"),
      bullet("LLM suggests escalation in response → escalate"),
      bullet("Processing error → escalate"),

      h2("3.9 HITL Module"),
      para("When escalation is triggered, the system: (1) generates a unique ticket ID (ESC-XXXXXXXX), (2) records the query, intent, confidence, and partial answer, (3) displays a waiting message to the user, and (4) pauses the graph for human agent input. In production, this would integrate with a ticketing system like Jira or Zendesk."),

      // SECTION 4: DATA FLOW
      pageBreak(),
      h1("4. Data Flow"),
      h2("4.1 Document Ingestion Flow"),
      para("PDF/Text File → load_pdf_text() → raw text string → chunk_text() → list of chunk dicts → get_embedding_function() → embed chunks → build_vector_store() → ChromaDB collection ready for queries"),

      h2("4.2 Query Lifecycle"),
      para("1. User submits a natural language query via CLI or web interface"),
      para("2. LangGraph initializes a SupportState object with the query and session UUID"),
      para("3. classify_intent_node scans for keyword patterns and assigns an intent category"),
      para("4. retrieve_context_node embeds the query and queries ChromaDB for top-3 chunks"),
      para("5. generate_response_node constructs a context-aware prompt and calls the LLM"),
      para("6. route_response_node evaluates confidence score and intent to decide routing"),
      para("7a. [Direct path] direct_answer_node formats the response and returns it to the user"),
      para("7b. [Escalation path] escalate_to_human_node creates a ticket, human_review_node awaits agent input"),

      // SECTION 5: TECHNOLOGY CHOICES
      pageBreak(),
      h1("5. Technology Choices"),
      h2("5.1 Why ChromaDB"),
      bullet("Open-source, lightweight, no external server required"),
      bullet("Native Python API — no REST overhead"),
      bullet("HNSW index for fast approximate nearest-neighbor search"),
      bullet("Supports both in-memory (dev) and persistent (prod) modes"),
      bullet("Built-in cosine/L2/IP distance metrics"),

      h2("5.2 Why LangGraph"),
      bullet("Explicit state machine — each node is a pure function, easy to test"),
      bullet("Conditional edges enable dynamic routing without complex if-else trees"),
      bullet("Native HITL support — graphs can be interrupted and resumed"),
      bullet("First-class streaming and observability support"),
      bullet("Seamlessly integrates with LangChain components"),

      h2("5.3 LLM Choice (Claude Haiku)"),
      bullet("Fast response time (< 1s typical latency)"),
      bullet("Cost-effective — lowest cost per token in Claude family"),
      bullet("Strong instruction following for customer support prompts"),
      bullet("Fallback: rule-based extraction when API is unavailable"),

      h2("5.4 SentenceTransformers"),
      bullet("Runs locally — no API costs for embeddings"),
      bullet("all-MiniLM-L6-v2: best speed/quality tradeoff at 384 dimensions"),
      bullet("Multilingual variants available for global support teams"),

      // SECTION 6: SCALABILITY
      pageBreak(),
      h1("6. Scalability Considerations"),
      h2("6.1 Handling Large Documents"),
      para("For PDFs with thousands of pages, chunk size and overlap parameters can be tuned. ChromaDB supports persistent disk storage and external server mode for multi-gigabyte knowledge bases. Batch embedding processing handles large document sets efficiently."),

      h2("6.2 Increasing Query Load"),
      para("The current architecture uses in-memory ChromaDB suitable for development. For production at scale: (1) deploy ChromaDB as a standalone server, (2) implement connection pooling, (3) add Redis caching for frequent queries, (4) horizontally scale the LangGraph execution layer using async workers."),

      h2("6.3 Latency Concerns"),
      para("Main latency bottlenecks in order: (1) LLM API call ~500-1500ms, (2) Embedding generation ~50-200ms locally, (3) ChromaDB query ~5-20ms. Mitigation strategies include: response streaming, embedding caching, pre-warming popular queries, and async processing with webhooks for async notification."),

      new Table({
        width: { size: 9360, type: WidthType.DXA },
        columnWidths: [3000, 3000, 3360],
        rows: [
          new TableRow({ children: [
            new TableCell({ borders, width: {size:3000,type:WidthType.DXA}, shading: {fill:"1E3A5F",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children: [new Paragraph({children:[new TextRun({text:"Scale Level",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
            new TableCell({ borders, width: {size:3000,type:WidthType.DXA}, shading: {fill:"1E3A5F",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children: [new Paragraph({children:[new TextRun({text:"ChromaDB Mode",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
            new TableCell({ borders, width: {size:3360,type:WidthType.DXA}, shading: {fill:"1E3A5F",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children: [new Paragraph({children:[new TextRun({text:"Expected QPS",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
          ]}),
          new TableRow({ children: [
            new TableCell({ borders, width: {size:3000,type:WidthType.DXA}, shading:{fill:"EBF3FB",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children:[new Paragraph({children:[new TextRun({text:"Development",size:20,font:"Arial"})]})] }),
            new TableCell({ borders, width: {size:3000,type:WidthType.DXA}, shading:{fill:"FFFFFF",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children:[new Paragraph({children:[new TextRun({text:"In-memory",size:20,font:"Arial"})]})] }),
            new TableCell({ borders, width: {size:3360,type:WidthType.DXA}, shading:{fill:"FFFFFF",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children:[new Paragraph({children:[new TextRun({text:"1-5 QPS",size:20,font:"Arial"})]})] }),
          ]}),
          new TableRow({ children: [
            new TableCell({ borders, width: {size:3000,type:WidthType.DXA}, shading:{fill:"EBF3FB",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children:[new Paragraph({children:[new TextRun({text:"Small Production",size:20,font:"Arial"})]})] }),
            new TableCell({ borders, width: {size:3000,type:WidthType.DXA}, shading:{fill:"FFFFFF",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children:[new Paragraph({children:[new TextRun({text:"Persistent disk",size:20,font:"Arial"})]})] }),
            new TableCell({ borders, width: {size:3360,type:WidthType.DXA}, shading:{fill:"FFFFFF",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children:[new Paragraph({children:[new TextRun({text:"10-50 QPS",size:20,font:"Arial"})]})] }),
          ]}),
          new TableRow({ children: [
            new TableCell({ borders, width: {size:3000,type:WidthType.DXA}, shading:{fill:"EBF3FB",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children:[new Paragraph({children:[new TextRun({text:"Enterprise",size:20,font:"Arial"})]})] }),
            new TableCell({ borders, width: {size:3000,type:WidthType.DXA}, shading:{fill:"FFFFFF",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children:[new Paragraph({children:[new TextRun({text:"ChromaDB Server",size:20,font:"Arial"})]})] }),
            new TableCell({ borders, width: {size:3360,type:WidthType.DXA}, shading:{fill:"FFFFFF",type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120}, children:[new Paragraph({children:[new TextRun({text:"100+ QPS",size:20,font:"Arial"})]})] }),
          ]}),
        ]
      }),
    ]
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('/home/claude/rag_project/docs/HLD.docx', buf);
  console.log('HLD.docx created');
});