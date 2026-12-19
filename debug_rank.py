import sys

from sentence_transformers import CrossEncoder

from config import DENSE_K, SPARSE_K, RERANK_CANDIDATES
from retrieval.vector_store import dense_search
from retrieval.bm25 import sparse_search
from retrieval.fusion import reciprocal_rank_fusion

term = sys.argv[1] if len(sys.argv) > 1 else "portland"
query = sys.argv[2] if len(sys.argv) > 2 else "What GST rate applies to cement?"


def has(doc):
    return term.lower() in doc.page_content.lower()


def position(docs):
    return next((i for i, d in enumerate(docs, 1) if has(d)), "not present")


fused = reciprocal_rank_fusion(
    [dense_search(query, DENSE_K), sparse_search(query, SPARSE_K)],
    top_n=RERANK_CANDIDATES,
)
print(f"\nCandidates after RRF: {len(fused)}")
print(f"Target position after RRF: {position(fused)}")

for name in ["cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base"]:
    model = CrossEncoder(name)
    scores = model.predict([(query, d.page_content) for d in fused])
    ranked = [d for d, _ in sorted(zip(fused, scores), key=lambda x: x[1], reverse=True)]
    print(f"{name}: target position = {position(ranked)}")