from config import FINAL_K
from generation.llm import get_llm
from generation.prompts import RAG_PROMPT
from retrieval.hybrid import hybrid_search
import re

NOT_FOUND = "I couldn't find this in the provided documents."


def format_context(docs):
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_label = f", page {page + 1}" if isinstance(page, int) else ""
        blocks.append(f"[{i}] ({source}{page_label})\n{doc.page_content}")
    return "\n\n".join(blocks)


def build_sources(docs):
    sources = []
    for i, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page")
        sources.append({
            "id": i,
            "source": doc.metadata.get("source", "unknown"),
            "page": page + 1 if isinstance(page, int) else None,
            "snippet": doc.page_content,
            "rerank_score": doc.metadata.get("rerank_score"),
        })
    return sources

def clean_answer(text):
    """Convert model-native citations like 【4†L1-L3】 into [4]."""
    text = re.sub(r"【\s*(\d+)[^】]*】", r"[\1]", text)
    return re.sub(r"【[^】]*】", "", text).strip()

def answer_question(question, mode="hybrid", use_rerank=True, final_k=FINAL_K):
    docs = hybrid_search(question, mode=mode, use_rerank=use_rerank, final_k=final_k)

    if not docs:
        return {"answer": NOT_FOUND, "sources": [], "contexts": []}

    messages = RAG_PROMPT.format_messages(context=format_context(docs), question=question)
    response = get_llm().invoke(messages)

    return {
        "answer": clean_answer(response.content),
        "sources": build_sources(docs),
        "contexts": [d.page_content for d in docs],
    }