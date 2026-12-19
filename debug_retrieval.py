import sys

from config import FINAL_K
from retrieval.vector_store import load_all_chunks
from retrieval.hybrid import hybrid_search

term = sys.argv[1] if len(sys.argv) > 1 else "portland"
query = sys.argv[2] if len(sys.argv) > 2 else "What GST rate applies to cement?"


def page_of(doc):
    page = doc.metadata.get("page")
    return page + 1 if isinstance(page, int) else "?"


chunks = load_all_chunks()
hits = [c for c in chunks if term.lower() in c.page_content.lower()]
print(f"{len(hits)} of {len(chunks)} stored chunks contain '{term}' (pages: {[page_of(c) for c in hits]})")

for mode, rerank in [("dense", False), ("sparse", False), ("hybrid", False), ("hybrid", True)]:
    docs = hybrid_search(query, mode=mode, use_rerank=rerank, final_k=FINAL_K)
    found = any(term.lower() in d.page_content.lower() for d in docs)
    print(f"\n=== mode={mode}, rerank={rerank}  ->  target found: {found} ===")
    for d in docs:
        print(f"  page {page_of(d)} | contains '{term}': {term.lower() in d.page_content.lower()}")