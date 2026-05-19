const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
        AlignmentType, HeadingLevel, LevelFormat, BorderStyle, WidthType,
        ShadingType, PageBreak } = require('docx');
const fs = require('fs');

const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 360, after: 120 },
    children: [new TextRun({ text, bold: true, size: 32, color: "1A3C5E", font: "Arial" })]
  });
}
function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 200, after: 80 },
    children: [new TextRun({ text, bold: true, size: 26, color: "2860A0", font: "Arial" })]
  });
}
function h3(text) {
  return new Paragraph({
    spacing: { before: 140, after: 60 },
    children: [new TextRun({ text, bold: true, size: 24, color: "2860A0", font: "Arial" })]
  });
}
function para(text) {
  return new Paragraph({ spacing: { before: 60, after: 60 }, children: [new TextRun({ text, size: 22, font: "Arial" })] });
}
function bullet(text) {
  return new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    spacing: { before: 30, after: 30 },
    children: [new TextRun({ text, size: 22, font: "Arial" })]
  });
}
function code(text) {
  return new Paragraph({
    spacing: { before: 40, after: 40 },
    shading: { fill: "F0F4F8", type: ShadingType.CLEAR },
    children: [new TextRun({ text, size: 18, font: "Courier New", color: "1A3C5E" })]
  });
}
function pageBreak() { return new Paragraph({ children: [new PageBreak()] }); }
function divider() {
  return new Paragraph({
    spacing: { before: 100, after: 100 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "2860A0", space: 1 } },
    children: [new TextRun("")]
  });
}

function twoColRow(c1, c2, header=false) {
  const bg = header ? "1A3C5E" : "FFFFFF";
  const altBg = header ? "2860A0" : "EBF3FB";
  return new TableRow({
    children: [
      new TableCell({ borders, width:{size:3500,type:WidthType.DXA}, shading:{fill:altBg,type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120},
        children:[new Paragraph({children:[new TextRun({text:c1,bold:header,size:20,color:header?"FFFFFF":"1A3C5E",font:"Arial"})]})] }),
      new TableCell({ borders, width:{size:5860,type:WidthType.DXA}, shading:{fill:bg,type:ShadingType.CLEAR}, margins:{top:80,bottom:80,left:120,right:120},
        children:[new Paragraph({children:[new TextRun({text:c2,size:20,color:header?"FFFFFF":"333333",font:"Arial"})]})] }),
    ]
  });
}

const doc = new Document({
  numbering: {
    config: [{
      reference: "bullets",
      levels: [{ level:0, format:LevelFormat.BULLET, text:"\u2022", alignment:AlignmentType.LEFT,
        style:{paragraph:{indent:{left:720,hanging:360}}} }]
    }, {
      reference: "numbers",
      levels: [{ level:0, format:LevelFormat.DECIMAL, text:"%1.", alignment:AlignmentType.LEFT,
        style:{paragraph:{indent:{left:720,hanging:360}}} }]
    }]
  },
  styles: { default: { document: { run: { font: "Arial", size: 22 } } } },
  sections: [{
    properties: {
      page: { size:{width:12240,height:15840}, margin:{top:1440,right:1440,bottom:1440,left:1440} }
    },
    children: [
      // TITLE
      new Paragraph({ spacing:{before:1440}, alignment:AlignmentType.CENTER, children:[new TextRun({text:"LOW-LEVEL DESIGN",size:52,bold:true,color:"1A3C5E",font:"Arial"})] }),
      new Paragraph({ alignment:AlignmentType.CENTER, children:[new TextRun({text:"RAG-Based Customer Support Assistant",size:36,color:"2860A0",font:"Arial"})] }),
      new Paragraph({ spacing:{before:240}, alignment:AlignmentType.CENTER, children:[new TextRun({text:"Implementation Architecture & Data Structures",size:26,italics:true,color:"666666",font:"Arial"})] }),
      new Paragraph({ spacing:{before:1200}, alignment:AlignmentType.CENTER, children:[new TextRun({text:"Version 1.0 | Internship Final Project | 2025",size:22,color:"999999",font:"Arial"})] }),
      divider(),

      // SECTION 1: MODULE-LEVEL DESIGN
      pageBreak(),
      h1("1. Module-Level Design"),

      h2("1.1 Document Processing Module (rag_pipeline.py)"),
      para("Responsible for loading raw text from PDF files. Uses PyPDF's PdfReader to iterate pages and concatenate text. Returns a single cleaned string for downstream processing."),
      code("load_pdf_text(pdf_path: str) -> str"),
      bullet("Input: Absolute path to PDF file"),
      bullet("Output: Raw concatenated text string"),
      bullet("Error handling: Returns empty string on failure, logs error"),
      bullet("Fallback: load_sample_knowledge_base() returns hardcoded demo KB"),

      h2("1.2 Chunking Module"),
      para("Implements sliding window chunking over word tokens. Produces overlapping chunks to ensure cross-boundary context is preserved."),
      code("chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[dict]"),
      para("Each chunk dict has structure:"),
      code('{ "id": "chunk_0", "text": "...", "metadata": { "chunk_index": 0, "word_start": 0, "word_end": 500, "word_count": 500 } }'),
      bullet("Chunk size 500 words: ~375 tokens (within 512 token model limit)"),
      bullet("Overlap 50 words (10%): minimal context loss at boundaries"),
      bullet("IDs are sequential strings: chunk_0, chunk_1, ..., chunk_n"),

      h2("1.3 Embedding Module"),
      para("Generates dense vector representations of text. Primary: SentenceTransformers all-MiniLM-L6-v2 (384 dimensions). Fallback: deterministic MD5 hash-based 384-dim embedding."),
      code("get_embedding_function() -> Callable[[list[str]], list[list[float]]]"),
      bullet("Returns a callable that accepts a list of texts and returns list of embedding vectors"),
      bullet("Primary model downloaded on first run, cached in ~/.cache/sentence-transformers/"),
      bullet("Batch processing: entire chunk list embedded in one call for efficiency"),

      h2("1.4 Vector Storage Module"),
      para("Manages ChromaDB collection lifecycle: creation, deletion (for re-indexing), and batch upsert."),
      code("build_vector_store(chunks, embed_fn, collection_name) -> (Collection, embed_fn)"),
      bullet("Creates cosine-distance HNSW collection"),
      bullet("Deletes and recreates if collection already exists (idempotent)"),
      bullet("Returns both collection and embed_fn for use in retrieval"),

      h2("1.5 Retrieval Module"),
      para("Executes semantic search against ChromaDB using query embedding."),
      code("retrieve_relevant_chunks(query, collection, embed_fn, top_k=3) -> list[dict]"),
      para("Returns list of result dicts:"),
      code('{ "text": "...", "distance": 0.12, "relevance_score": 0.88, "metadata": {...} }'),
      bullet("relevance_score = 1 - cosine_distance (higher = more relevant)"),
      bullet("Results are sorted by ChromaDB in ascending distance order"),
      bullet("top_k defaults to 3; configurable per deployment"),

      h2("1.6 Query Processing Module"),
      para("Orchestrates the LLM interaction. Constructs a structured prompt with retrieved context, sends to Claude Haiku via Anthropic API, returns answer with confidence metadata."),
      code("generate_answer(query, context_chunks) -> { answer, confidence, sources_used }"),
      bullet("Prompt includes: system instruction + context chunks labeled [Source 1..n] + user question"),
      bullet("LLM instructed to ground answers in context only"),
      bullet("Confidence = average relevance score of retrieved chunks"),

      h2("1.7 Graph Execution Module (graph_workflow.py)"),
      para("Defines and compiles the LangGraph StateGraph. Each node function follows the signature: (state: SupportState) -> SupportState."),
      code("build_support_graph(collection, embed_fn) -> CompiledGraph"),
      bullet("7 nodes total: classify_intent, retrieve_context, generate_response, route_response, direct_answer, escalate_to_human, human_review"),
      bullet("1 conditional edge: route_response → {direct_answer, escalate_to_human}"),
      bullet("Collection and embed_fn bound via closure for dependency injection"),

      h2("1.8 HITL Module"),
      para("Implements the Human-in-the-Loop escalation flow within the graph."),
      bullet("escalate_to_human_node: Creates ticket ID, formats escalation message"),
      bullet("human_review_node: Acts as interrupt point; checks for human_response in state"),
      bullet("In production: graph.stream() with interrupt_before=['human_review'] enables real pause"),
      bullet("Ticket ID format: ESC-{first 8 chars of session UUID uppercase}"),

      // SECTION 2: DATA STRUCTURES
      pageBreak(),
      h1("2. Data Structures"),

      h2("2.1 SupportState (TypedDict)"),
      para("The central state object flowing through all LangGraph nodes:"),
      new Table({
        width:{size:9360,type:WidthType.DXA}, columnWidths:[2000,2000,5360],
        rows: [
          new TableRow({children:[
            new TableCell({borders,width:{size:2000,type:WidthType.DXA},shading:{fill:"1A3C5E",type:ShadingType.CLEAR},margins:{top:80,bottom:80,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:"Field",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
            new TableCell({borders,width:{size:2000,type:WidthType.DXA},shading:{fill:"2860A0",type:ShadingType.CLEAR},margins:{top:80,bottom:80,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:"Type",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
            new TableCell({borders,width:{size:5360,type:WidthType.DXA},shading:{fill:"2860A0",type:ShadingType.CLEAR},margins:{top:80,bottom:80,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:"Description",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
          ]}),
          ...([
            ["user_query","str","Raw user input text"],
            ["session_id","str","UUID4 unique per conversation"],
            ["intent","str","billing|technical|account|shipping|general|escalation_request"],
            ["retrieved_chunks","list[dict]","Top-k chunks with text, distance, relevance_score, metadata"],
            ["raw_answer","str","LLM-generated answer before formatting"],
            ["confidence","float","Average retrieval relevance score (0.0-1.0)"],
            ["route","Literal","'direct' or 'escalate' — set by route_response node"],
            ["final_response","str","Formatted response delivered to user"],
            ["escalated","bool","True if HITL triggered"],
            ["human_response","Optional[str]","Human agent's reply (None until provided)"],
            ["error","Optional[str]","Error message if any node fails"],
          ].map(([f,t,d],i) => new TableRow({children:[
            new TableCell({borders,width:{size:2000,type:WidthType.DXA},shading:{fill:i%2?"EBF3FB":"FFFFFF",type:ShadingType.CLEAR},margins:{top:60,bottom:60,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:f,size:18,font:"Courier New",color:"1A3C5E"})]})] }),
            new TableCell({borders,width:{size:2000,type:WidthType.DXA},shading:{fill:i%2?"F5F5F5":"FFFFFF",type:ShadingType.CLEAR},margins:{top:60,bottom:60,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:t,size:18,font:"Courier New",color:"666666"})]})] }),
            new TableCell({borders,width:{size:5360,type:WidthType.DXA},shading:{fill:i%2?"F5F5F5":"FFFFFF",type:ShadingType.CLEAR},margins:{top:60,bottom:60,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:d,size:18,font:"Arial"})]})] }),
          ]})))
        ]
      }),

      // SECTION 3: WORKFLOW DESIGN
      pageBreak(),
      h1("3. Workflow Design (LangGraph)"),

      h2("3.1 Node Definitions"),
      new Table({
        width:{size:9360,type:WidthType.DXA}, columnWidths:[2800,2000,4560],
        rows: [
          new TableRow({children:[
            new TableCell({borders,width:{size:2800,type:WidthType.DXA},shading:{fill:"1A3C5E",type:ShadingType.CLEAR},margins:{top:80,bottom:80,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:"Node",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
            new TableCell({borders,width:{size:2000,type:WidthType.DXA},shading:{fill:"2860A0",type:ShadingType.CLEAR},margins:{top:80,bottom:80,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:"Type",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
            new TableCell({borders,width:{size:4560,type:WidthType.DXA},shading:{fill:"2860A0",type:ShadingType.CLEAR},margins:{top:80,bottom:80,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:"Responsibility",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
          ]}),
          ...([
            ["classify_intent","Processing","Keyword-based intent classification; sets state.intent"],
            ["retrieve_context","Processing","Embeds query, queries ChromaDB; sets state.retrieved_chunks, state.confidence"],
            ["generate_response","Processing","Builds prompt, calls LLM; sets state.raw_answer"],
            ["route_response","Router","Evaluates escalation criteria; sets state.route"],
            ["direct_answer","Output","Formats response with metadata; sets state.final_response"],
            ["escalate_to_human","HITL","Creates ticket, formats escalation msg; sets state.escalated=True"],
            ["human_review","HITL","Interrupt point; integrates human_response if available"],
          ].map(([n,t,r],i) => new TableRow({children:[
            new TableCell({borders,width:{size:2800,type:WidthType.DXA},shading:{fill:i%2?"EBF3FB":"FFFFFF",type:ShadingType.CLEAR},margins:{top:60,bottom:60,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:n,size:18,font:"Courier New",color:"1A3C5E"})]})] }),
            new TableCell({borders,width:{size:2000,type:WidthType.DXA},shading:{fill:i%2?"F5F5F5":"FFFFFF",type:ShadingType.CLEAR},margins:{top:60,bottom:60,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:t,size:18,font:"Arial"})]})] }),
            new TableCell({borders,width:{size:4560,type:WidthType.DXA},shading:{fill:i%2?"F5F5F5":"FFFFFF",type:ShadingType.CLEAR},margins:{top:60,bottom:60,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:r,size:18,font:"Arial"})]})] }),
          ]})))
        ]
      }),

      h2("3.2 Graph Edges"),
      para("Linear edges (always execute):"),
      code("START → classify_intent → retrieve_context → generate_response → route_response"),
      code("direct_answer → END"),
      code("escalate_to_human → human_review → END"),
      para("Conditional edge (dynamic routing):"),
      code("route_response --[should_escalate()]-> { 'direct_answer', 'escalate_to_human' }"),

      h2("3.3 State Flow"),
      para("State is immutable between nodes — each node returns a new dict using {**state, updated_keys}. This prevents side effects and enables easy debugging by logging the complete state at each step."),

      // SECTION 4: CONDITIONAL ROUTING
      pageBreak(),
      h1("4. Conditional Routing Logic"),
      h2("4.1 Escalation Decision Tree"),
      para("The route_response node evaluates conditions in priority order:"),
      new Paragraph({ numbering:{reference:"numbers",level:0}, spacing:{before:40,after:40}, children:[new TextRun({text:"Processing error exists (state.error is not None) → ESCALATE",size:22,font:"Arial"})] }),
      new Paragraph({ numbering:{reference:"numbers",level:0}, spacing:{before:40,after:40}, children:[new TextRun({text:"Intent == 'escalation_request' → ESCALATE (regardless of confidence)",size:22,font:"Arial"})] }),
      new Paragraph({ numbering:{reference:"numbers",level:0}, spacing:{before:40,after:40}, children:[new TextRun({text:"No retrieved chunks (empty list) → ESCALATE",size:22,font:"Arial"})] }),
      new Paragraph({ numbering:{reference:"numbers",level:0}, spacing:{before:40,after:40}, children:[new TextRun({text:"Confidence score < 0.35 → ESCALATE",size:22,font:"Arial"})] }),
      new Paragraph({ numbering:{reference:"numbers",level:0}, spacing:{before:40,after:40}, children:[new TextRun({text:"LLM answer contains 'escalate' or 'human agent' → ESCALATE",size:22,font:"Arial"})] }),
      new Paragraph({ numbering:{reference:"numbers",level:0}, spacing:{before:40,after:40}, children:[new TextRun({text:"All conditions false → DIRECT ANSWER",size:22,font:"Arial"})] }),

      h2("4.2 Confidence Threshold Rationale"),
      para("The 0.35 threshold was calibrated empirically on the sample knowledge base. Relevance scores range from 0.0 (no overlap) to 1.0 (perfect match). Scores below 0.35 indicate the query topics are not represented in the knowledge base. This threshold can be tuned per deployment based on observed accuracy."),

      // SECTION 5: HITL DESIGN
      pageBreak(),
      h1("5. HITL Design"),

      h2("5.1 Escalation Trigger"),
      para("Escalation is triggered by the route_response node when any of the escalation criteria are met. The escalate_to_human node then executes to create a structured ticket."),

      h2("5.2 Ticket Structure"),
      code('{ "ticket_id": "ESC-A1B2C3D4", "query": "...", "intent": "technical",'),
      code('  "confidence": 0.22, "partial_answer": "...", "reason": "Low confidence" }'),

      h2("5.3 After Escalation"),
      para("In the current implementation: the user sees the escalation message with ticket ID. The graph reaches human_review node which checks for state.human_response. If None (typical in first call), the graph ends with the escalation message still displayed."),
      para("In production HITL: the graph would be compiled with interrupt_before=['human_review'], allowing the graph execution to pause. When a human agent responds via the support portal, graph.invoke() is called again with the updated state including human_response. The human_review node then formats and delivers the agent's response."),

      h2("5.4 Human Response Integration"),
      code("# Production HITL pattern:"),
      code("graph = build_support_graph(collection, embed_fn)"),
      code("# First call - escalation triggers, graph pauses"),
      code("result = graph.invoke(initial_state)"),
      code("# Human agent provides response via portal"),
      code("result['human_response'] = 'Your account has been manually reviewed...'"),
      code("# Resume graph with human input"),
      code("final = graph.invoke(result)"),

      // SECTION 6: API DESIGN
      pageBreak(),
      h1("6. API / Interface Design"),
      h2("6.1 Input Format"),
      code('{ "query": "How do I reset my password?", "session_id": "uuid4-optional" }'),

      h2("6.2 Output Format (Direct Answer)"),
      code('{ "final_response": "...", "intent": "account", "confidence": 0.82,'),
      code('  "escalated": false, "session_id": "abc123", "sources_used": 3 }'),

      h2("6.3 Output Format (Escalated)"),
      code('{ "final_response": "Ticket ESC-ABC12345 created...", "intent": "technical",'),
      code('  "confidence": 0.21, "escalated": true, "human_response": null }'),

      h2("6.4 CLI Interaction Flow"),
      bullet("User types query at 'You:' prompt"),
      bullet("System prints processing logs (intent, retrieval, routing)"),
      bullet("Assistant response displayed with confidence and route info"),
      bullet("User can type 'demo' for sample queries or 'quit' to exit"),

      // SECTION 7: ERROR HANDLING
      pageBreak(),
      h1("7. Error Handling"),
      new Table({
        width:{size:9360,type:WidthType.DXA}, columnWidths:[3000,3000,3360],
        rows: [
          new TableRow({children:[
            new TableCell({borders,width:{size:3000,type:WidthType.DXA},shading:{fill:"1A3C5E",type:ShadingType.CLEAR},margins:{top:80,bottom:80,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:"Error Scenario",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
            new TableCell({borders,width:{size:3000,type:WidthType.DXA},shading:{fill:"2860A0",type:ShadingType.CLEAR},margins:{top:80,bottom:80,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:"Detection",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
            new TableCell({borders,width:{size:3360,type:WidthType.DXA},shading:{fill:"2860A0",type:ShadingType.CLEAR},margins:{top:80,bottom:80,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:"Handling",bold:true,size:20,color:"FFFFFF",font:"Arial"})]})] }),
          ]}),
          ...([
            ["PDF load failure","Exception in load_pdf_text()","Return empty string, use sample KB"],
            ["No relevant chunks","len(retrieved_chunks) == 0","Escalate to human agent"],
            ["LLM API failure","HTTP exception in generate_answer()","Use rule-based fallback answer"],
            ["Low confidence","confidence < 0.35","Trigger HITL escalation"],
            ["Node crash","Any unhandled exception","state.error set, route_response escalates"],
            ["API key missing","os.environ.get() returns None","Use fallback answer generator"],
          ].map(([e,d,h],i) => new TableRow({children:[
            new TableCell({borders,width:{size:3000,type:WidthType.DXA},shading:{fill:i%2?"EBF3FB":"FFFFFF",type:ShadingType.CLEAR},margins:{top:60,bottom:60,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:e,size:18,font:"Arial"})]})] }),
            new TableCell({borders,width:{size:3000,type:WidthType.DXA},shading:{fill:i%2?"F5F5F5":"FFFFFF",type:ShadingType.CLEAR},margins:{top:60,bottom:60,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:d,size:18,font:"Courier New"})]})] }),
            new TableCell({borders,width:{size:3360,type:WidthType.DXA},shading:{fill:i%2?"F5F5F5":"FFFFFF",type:ShadingType.CLEAR},margins:{top:60,bottom:60,left:120,right:120},children:[new Paragraph({children:[new TextRun({text:h,size:18,font:"Arial"})]})] }),
          ]})))
        ]
      }),
    ]
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('/home/claude/rag_project/docs/LLD.docx', buf);
  console.log('LLD.docx created');
});