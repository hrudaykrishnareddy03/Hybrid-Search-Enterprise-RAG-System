from langchain_core.documents import Document

from config import CHUNK_SIZE
from ingestion.splitter import split_documents


def test_long_document_is_split_within_size_limit():
    doc = Document(page_content="Sentence about finance. " * 500, metadata={"source": "t.pdf", "page": 0})
    chunks = split_documents([doc])
    assert len(chunks) > 1
    assert all(len(c.page_content) <= CHUNK_SIZE for c in chunks)


def test_metadata_preserved_and_start_index_added():
    doc = Document(page_content="Hello world. " * 300, metadata={"source": "t.pdf", "page": 2})
    chunks = split_documents([doc])
    assert all(c.metadata["source"] == "t.pdf" and c.metadata["page"] == 2 for c in chunks)
    assert all("start_index" in c.metadata for c in chunks)