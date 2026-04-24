import os

# ── API Keys ──────────────────────────────────────────────
AIGRID_API_KEY = os.getenv("AIGRID_API_KEY", "sk-eQYZ67KgWjIMcPZb6SwwKg")

# ── Model Settings ────────────────────────────────────────
LLM_MODEL         = "google/gemma-4-31B"        # AI Grid model
AIGRID_API_BASE   = "http://app.ai-grid.io:4000/v1"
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
FAISS_INDEX_PATH  = "/data/faiss_index"
