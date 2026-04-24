import os
import pickle
from langdetect import detect

from llama_index.core                        import VectorStoreIndex, Document, Settings
from llama_index.core.retrievers             import VectorIndexRetriever
from llama_index.embeddings.huggingface      import HuggingFaceEmbedding
from llama_index.llms.openai_like            import OpenAILike
from llama_index.core.node_parser            import SimpleNodeParser

from document_processor import load_all_documents, load_uploaded_pdf
from config import (
    AIGRID_API_KEY_GPT, AIGRID_API_KEY_GEMMA, AIGRID_API_BASE, 
    OPENROUTER_API_KEY, OPENROUTER_API_BASE,
    LLM_MODEL, EMBEDDING_MODEL,
    LLM_TEMPERATURE, MAX_TOKENS, TOP_K, SIMILARITY_CUTOFF,
    FAISS_INDEX_PATH,
)

# ─────────────────────────────────────────────────────────────────────────────
# Global state
# ─────────────────────────────────────────────────────────────────────────────
_index     = None      # LlamaIndex VectorStoreIndex
_retriever = None      # Retriever object


# ─────────────────────────────────────────────────────────────────────────────
# LLM Factory
# ─────────────────────────────────────────────────────────────────────────────
def get_llm(model_id: str):
    if model_id == "gpt-oss-120b":
        return OpenAILike(
            model       = model_id,
            api_key     = AIGRID_API_KEY_GPT,
            api_base    = AIGRID_API_BASE,
            temperature = LLM_TEMPERATURE,
            max_tokens  = MAX_TOKENS,
            is_chat_model=True,
        )
    elif model_id == "google/gemma-4-31B":
        return OpenAILike(
            model       = model_id,
            api_key     = AIGRID_API_KEY_GEMMA,
            api_base    = AIGRID_API_BASE,
            temperature = LLM_TEMPERATURE,
            max_tokens  = MAX_TOKENS,
            is_chat_model=True,
        )
    else:
        # Assume it's an OpenRouter model
        return OpenAILike(
            model       = model_id,
            api_key     = OPENROUTER_API_KEY,
            api_base    = OPENROUTER_API_BASE,
            temperature = LLM_TEMPERATURE,
            max_tokens  = MAX_TOKENS,
            is_chat_model=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Initialise models
# ─────────────────────────────────────────────────────────────────────────────
def _init_models():
    embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
    
    # We use a default LLM for any global index operations if necessary
    default_llm = get_llm(LLM_MODEL)

    # Apply globally to LlamaIndex
    Settings.embed_model = embed_model
    Settings.llm         = default_llm
    Settings.chunk_size  = 512       # internal safety

    print("[INFO] Models initialised.")


# ─────────────────────────────────────────────────────────────────────────────
# Build index from chunk dicts
# ─────────────────────────────────────────────────────────────────────────────
def _build_index(chunks: list[dict]) -> VectorStoreIndex:
    documents = []
    for chunk in chunks:
        doc = Document(
            text     = chunk["text"],
            metadata = {
                "source"     : chunk["source"],
                "page_number": chunk["page_number"],
                "language"   : chunk["language"],
            },
        )
        documents.append(doc)

    index = VectorStoreIndex.from_documents(
        documents,
        show_progress=True,
    )
    return index


# ─────────────────────────────────────────────────────────────────────────────
# Public: initialise everything at startup
# ─────────────────────────────────────────────────────────────────────────────
def initialise_pipeline():
    global _index, _retriever

    _init_models()

    chunks = load_all_documents()

    if not chunks:
        print("[WARN] No documents loaded — index will be empty.")
        chunks = [{"text": "placeholder", "page_number": 1,
                   "source": "none", "language": "en"}]

    _index     = _build_index(chunks)
    _retriever = VectorIndexRetriever(index=_index, similarity_top_k=TOP_K)

    print("[INFO] Pipeline ready.")


# ─────────────────────────────────────────────────────────────────────────────
# Public: add a new uploaded PDF to the existing index
# ─────────────────────────────────────────────────────────────────────────────
def add_pdf_to_index(pdf_path: str) -> str:
    global _index, _retriever

    if _index is None:
        return "❌ Pipeline not initialised yet."

    new_chunks = load_uploaded_pdf(pdf_path)

    if not new_chunks:
        return "❌ Could not extract text from this PDF."

    for chunk in new_chunks:
        doc = Document(
            text     = chunk["text"],
            metadata = {
                "source"     : chunk["source"],
                "page_number": chunk["page_number"],
                "language"   : chunk["language"],
            },
        )
        _index.insert(doc)

    _retriever = VectorIndexRetriever(index=_index, similarity_top_k=TOP_K)

    return (
        f"✅ PDF indexed successfully!\n"
        f"📄 {len(new_chunks)} chunks added.\n"
        f"🔍 Ready to query!"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Internal: retrieve relevant nodes
# ─────────────────────────────────────────────────────────────────────────────
def _retrieve(query: str):
    if _retriever is None:
        return []
    nodes = _retriever.retrieve(query)
    return nodes


# ─────────────────────────────────────────────────────────────────────────────
# Internal: detect query language
# ─────────────────────────────────────────────────────────────────────────────
def _detect_lang(text: str) -> str:
    try:
        lang = detect(text[:500])
        return "ar" if lang == "ar" else "en"
    except Exception:
        return "en"


# ─────────────────────────────────────────────────────────────────────────────
# Internal: build answer prompt
# ─────────────────────────────────────────────────────────────────────────────
def _build_prompt(query: str, nodes, lang: str) -> str:
    context_parts = []
    for i, node in enumerate(nodes):
        meta   = node.metadata
        source = meta.get("source", "Unknown")
        page   = meta.get("page_number", "?")
        text   = node.get_content()
        context_parts.append(f"[{i+1}] Source: {source} | Page: {page}\n{text}")

    context = "\n\n".join(context_parts)

    if lang == "ar":
        instruction = (
            "أنت مساعد متخصص في الوثائق الفلسطينية.\n"
            "القواعد الصارمة:\n"
            "1. أجب فقط بناءً على الوثائق المسترجعة\n"
            "2. اذكر دائماً: اسم الوثيقة + رقم الصفحة\n"
            "3. إذا لم تجد الإجابة، قل: 'لم يتم العثور على هذه المعلومات في الوثائق المتاحة'\n"
            "4. لا تستخدم معرفتك الخارجية أبداً\n"
        )
    else:
        instruction = (
            "You are a document-based assistant specialising in Palestinian documents.\n"
            "STRICT RULES:\n"
            "1. Answer ONLY from the retrieved document chunks below\n"
            "2. ALWAYS cite: Document Title + Page Number\n"
            "3. If the answer is NOT in the documents, say exactly: "
            "'This information was not found in the provided documents.'\n"
            "4. NEVER use external knowledge\n"
            "5. Respond in the SAME language as the question\n"
        )

    prompt = (
        f"{instruction}\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Question: {query}\n"
        f"Answer:"
    )
    return prompt


# ─────────────────────────────────────────────────────────────────────────────
# Public: main query function
# ─────────────────────────────────────────────────────────────────────────────
def query_rag(question: str, model_id: str = "gpt-oss-120b") -> tuple[str, list[dict]]:
    """
    Returns (answer_text, list_of_source_dicts)
    """
    if not question.strip():
        return "Please enter a question.", []

    lang  = _detect_lang(question)
    nodes = _retrieve(question)

    # ── Anti-hallucination gate ───────────────────────────────────────────────
    if not nodes:
        if lang == "ar":
            return "لم يتم العثور على هذه المعلومات في الوثائق المتاحة.", []
        return "This information was not found in the provided documents.", []

    # Check similarity scores
    top_score = max((n.score for n in nodes if n.score is not None), default=0)
    if top_score < SIMILARITY_CUTOFF:
        if lang == "ar":
            return "لم يتم العثور على هذه المعلومات في الوثائق المتاحة.", []
        return "This information was not found in the provided documents.", []

    # ── Build prompt & call LLM ───────────────────────────────────────────────
    prompt = _build_prompt(question, nodes, lang)
    llm = get_llm(model_id)

    try:
        response = llm.complete(prompt)
        answer   = str(response)
    except Exception as e:
        return f"❌ LLM error: {e}", []

    # ── Build sources list ────────────────────────────────────────────────────
    sources = []
    seen    = set()
    for node in nodes:
        meta = node.metadata
        key  = (meta.get("source", ""), meta.get("page_number", ""))
        if key not in seen:
            seen.add(key)
            sources.append({
                "source"  : meta.get("source", "Unknown"),
                "page"    : meta.get("page_number", "?"),
                "language": meta.get("language", "en"),
                "score"   : round(node.score, 3) if node.score else 0,
                "snippet" : node.get_content()[:200] + "...",
            })

    return answer, sources


# ─────────────────────────────────────────────────────────────────────────────
# Public: summarise a specific document
# ─────────────────────────────────────────────────────────────────────────────
def summarise_document(doc_name: str, model_id: str = "gpt-oss-120b") -> str:
    if _retriever is None:
        return "Pipeline not ready."

    query = f"summarize the document {doc_name}"
    nodes = _retriever.retrieve(query)

    if not nodes:
        return f"No content found for '{doc_name}'."

    context = "\n\n".join(
        [n.get_content()[:300] for n in nodes[:5]]
    )

    prompt = (
        f"Summarise the following excerpts from the document '{doc_name}' "
        f"in 5–7 bullet points. Be concise and factual.\n\n"
        f"Content:\n{context}\n\nSummary:"
    )

    llm = get_llm(model_id)
    try:
        response = llm.complete(prompt)
        return str(response)
    except Exception as e:
        return f"❌ Error: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# Public: compare two documents
# ─────────────────────────────────────────────────────────────────────────────
def compare_documents(doc1: str, doc2: str, aspect: str = "main themes", model_id: str = "gpt-oss-120b") -> str:
    if _retriever is None:
        return "Pipeline not ready."

    nodes1 = _retriever.retrieve(f"content of {doc1}")
    nodes2 = _retriever.retrieve(f"content of {doc2}")

    ctx1 = "\n".join([n.get_content()[:200] for n in nodes1[:3]])
    ctx2 = "\n".join([n.get_content()[:200] for n in nodes2[:3]])

    prompt = (
        f"Compare these two documents regarding '{aspect}'.\n\n"
        f"Document 1 — {doc1}:\n{ctx1}\n\n"
        f"Document 2 — {doc2}:\n{ctx2}\n\n"
        f"Provide a structured comparison with:\n"
        f"- Similarities\n"
        f"- Differences\n"
        f"- Key Takeaways\n"
        f"Comparison:"
    )

    llm = get_llm(model_id)
    try:
        response = llm.complete(prompt)
        return str(response)
    except Exception as e:
        return f"❌ Error: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# Public: discourse / bias analysis
# ─────────────────────────────────────────────────────────────────────────────
def analyse_discourse(query: str, model_id: str = "gpt-oss-120b") -> str:
    if _retriever is None:
        return "Pipeline not ready."

    nodes = _retriever.retrieve(query)

    if not nodes:
        return "No relevant content found."

    context = "\n\n".join([n.get_content()[:300] for n in nodes[:4]])

    prompt = (
        f"Perform a discourse analysis on the following text from Palestinian documents.\n"
        f"Identify:\n"
        f"1. 🏷️ Key Terminology & Framing\n"
        f"2. ⚖️ Bias indicators (if any)\n"
        f"3. 🔁 Repeated Narratives\n"
        f"4. 💬 Tone & Language\n"
        f"5. 🎯 Apparent Purpose/Agenda\n\n"
        f"Topic/Query: {query}\n\n"
        f"Text:\n{context}\n\n"
        f"Analysis:"
    )

    llm = get_llm(model_id)
    try:
        response = llm.complete(prompt)
        return str(response)
    except Exception as e:
        return f"❌ Error: {e}"
