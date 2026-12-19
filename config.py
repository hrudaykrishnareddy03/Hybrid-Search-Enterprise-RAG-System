import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Directories
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"
EVAL_DATASET_PATH = BASE_DIR / "evaluation" / "eval_dataset.json"

# ChromaDB
COLLECTION_NAME = "finance_docs"

# Models
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Chunking
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# Retrieval
DENSE_K = 10
SPARSE_K = 10
RRF_K = 60
RERANK_CANDIDATES = 20   # was 10: dense 10 + sparse 10, so nothing is cut before reranking
FINAL_K = 5              # was 4   # how many fused results go into the reranker             # how many chunks go to the LLM

# LLM (Groq primary, Gemini fallback). Override model names in .env if needed.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# PDF sources
PDF_SOURCES = [
    "https://investor.sebi.gov.in/pdf/downloadable-documents/Financial%20Education%20Booklet%20-%20English.pdf",
    "https://a2ztaxcorp.net/wp-content/uploads/2025/09/CBIC-GST-Ready-Reckoner-indicating-updated-Central-Goods-and-Services-Tax-CGST-rates-on-goods.pdf",
]

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FINAL_K = 6