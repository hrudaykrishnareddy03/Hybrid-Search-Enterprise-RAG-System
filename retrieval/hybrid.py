from config import DENSE_K, SPARSE_K, RERANK_CANDIDATES, FINAL_K
from retrieval.vector_store import dense_search
from retrieval.bm25 import sparse_search
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import rerank


def hybrid_search(query, mode="hybrid", use_rerank=True, final_k=FINAL_K):
    """mode: 'dense' | 'sparse' | 'hybrid'. Reranking is optional in every mode."""
    if mode == "dense":
        candidates = dense_search(query, DENSE_K)
    elif mode == "sparse":
        candidates = sparse_search(query, SPARSE_K)
    elif mode == "hybrid":
        dense = dense_search(query, DENSE_K)
        sparse = sparse_search(query, SPARSE_K)
        candidates = reciprocal_rank_fusion([dense, sparse], top_n=RERANK_CANDIDATES)
    else:
        raise ValueError(f"Unknown retrieval mode: {mode}")

    if not use_rerank:
        return candidates[:final_k]

    # Score every candidate, then blend the retrieval order with the reranker order
    # so one weak reranker verdict cannot remove a chunk the retrieval stage ranked well.
    reranked = rerank(query, candidates, top_k=len(candidates))
    return reciprocal_rank_fusion([candidates, reranked], top_n=final_k)