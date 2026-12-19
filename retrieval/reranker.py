from sentence_transformers import CrossEncoder

from config import RERANKER_MODEL

_model = None


def get_reranker():
    global _model
    if _model is None:
        _model = CrossEncoder(RERANKER_MODEL)
    return _model


def rerank(query, docs, top_k):
    if not docs:
        return []

    pairs = [(query, d.page_content) for d in docs]
    scores = get_reranker().predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    results = []
    for doc, score in ranked[:top_k]:
        doc.metadata["rerank_score"] = float(score)
        results.append(doc)
    return results