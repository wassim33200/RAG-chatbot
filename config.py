import os

# ── API Keys ──────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your_groq_api_key_here")

# ── Model Settings ────────────────────────────────────────
LLM_MODEL         = "llama3-8b-8192"        # Groq free model
EMBEDDING_MODEL   = "intfloat/multilingual-e5-base"
LLM_TEMPERATURE   = 0.1                     # Low = less hallucination
MAX_TOKENS        = 1024

# ── Chunking Settings ─────────────────────────────────────
CHUNK_SIZE        = 500
CHUNK_OVERLAP     = 100

# ── Retrieval Settings ────────────────────────────────────
TOP_K             = 5
SIMILARITY_CUTOFF = 0.3                     # Below this = "not found"

# ── Paths ─────────────────────────────────────────────────
DOCUMENTS_DIR     = "./documents"
FAISS_INDEX_PATH  = "./faiss_index"
