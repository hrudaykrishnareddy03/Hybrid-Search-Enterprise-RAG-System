import hashlib

from config import RRF_K


def doc_key(doc):
    chunk_id = doc.metadata.get("_chunk_id")
    if chunk_id:
        return chunk_id
    raw = f"{doc.metadata.get('source', '')}|{doc.metadata.get('page', '')}|{doc.page_content}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def reciprocal_rank_fusion(result_lists, k=RRF_K, top_n=None):
    """Merge several ranked lists. score(d) = sum over lists of 1 / (k + rank)."""
    scores, docs = {}, {}

    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            key = doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            docs.setdefault(key, doc)

    ordered = sorted(scores, key=scores.get, reverse=True)
    fused = []
    for key in ordered:
        doc = docs[key]
        doc.metadata["rrf_score"] = scores[key]
        fused.append(doc)

    return fused[:top_n] if top_n else fused