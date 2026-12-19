import json

from config import EVAL_DATASET_PATH
from retrieval.hybrid import hybrid_search

K = 5

CONFIGS = {
    "dense only":     {"mode": "dense",  "use_rerank": False},
    "sparse only":    {"mode": "sparse", "use_rerank": False},
    "hybrid (RRF)":   {"mode": "hybrid", "use_rerank": False},
    "hybrid+rerank":  {"mode": "hybrid", "use_rerank": True},
}


def is_relevant(doc, keywords):
    text = doc.page_content.lower()
    return all(k.lower() in text for k in keywords)


def evaluate_config(dataset, mode, use_rerank, k=K):
    hits, reciprocal_ranks = 0, 0.0

    for item in dataset:
        docs = hybrid_search(item["question"], mode=mode, use_rerank=use_rerank, final_k=k)
        rank = next((i for i, d in enumerate(docs, 1) if is_relevant(d, item["keywords"])), None)
        if rank:
            hits += 1
            reciprocal_ranks += 1.0 / rank

    n = len(dataset)
    return {"hit_rate": hits / n, "mrr": reciprocal_ranks / n}


def run_retrieval_eval():
    with open(EVAL_DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"\nRetrieval evaluation on {len(dataset)} questions (k={K})\n")
    print(f"{'Config':<16} {'Hit@' + str(K):<8} {'MRR':<6}")
    print("-" * 32)

    results = {}
    for name, cfg in CONFIGS.items():
        scores = evaluate_config(dataset, **cfg)
        results[name] = scores
        print(f"{name:<16} {scores['hit_rate']:<8.2f} {scores['mrr']:<6.2f}")

    return results


if __name__ == "__main__":
    run_retrieval_eval()