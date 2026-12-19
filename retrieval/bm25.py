import re

from rank_bm25 import BM25Okapi

from config import SPARSE_K

_retriever = None
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
    "what", "when", "where", "which", "who", "why", "will", "with", "applies",
    "apply", "applicable",
}


def tokenize(text):
    words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    return [w for w in words if w not in STOPWORDS]

class BM25Retriever:
    def __init__(self, chunks):
        if not chunks:
            raise RuntimeError("No documents indexed. Run: python main.py ingest")
        self.chunks = chunks
        self.index = BM25Okapi([tokenize(c.page_content) for c in chunks])

    def search(self, query, k=SPARSE_K):
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i] for i in ranked[:k] if scores[i] > 0]


def get_bm25():
    global _retriever
    if _retriever is None:
        from retrieval.vector_store import load_all_chunks  # lazy: keeps tests light
        _retriever = BM25Retriever(load_all_chunks())
    return _retriever


def reset_bm25():
    global _retriever
    _retriever = None


def sparse_search(query, k=SPARSE_K):
    return get_bm25().search(query, k)