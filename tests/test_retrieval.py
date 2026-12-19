import pytest
from langchain_core.documents import Document

from retrieval.bm25 import BM25Retriever, tokenize


def test_tokenize_lowercases_and_splits():
    assert tokenize("GST Rate: 18%!") == ["gst", "rate", "18"]


def test_bm25_finds_keyword_match():
    chunks = [
        Document(page_content="Mutual funds pool money from many investors."),
        Document(page_content="GST on cement is 28 percent."),
        Document(page_content="Inflation reduces purchasing power."),
    ]
    results = BM25Retriever(chunks).search("cement GST", k=2)
    assert "cement" in results[0].page_content


def test_bm25_ignores_zero_score_docs():
    chunks = [Document(page_content="alpha beta"), Document(page_content="gamma delta")]
    assert BM25Retriever(chunks).search("zzz", k=2) == []


def test_empty_corpus_raises():
    with pytest.raises(RuntimeError):
        BM25Retriever([])