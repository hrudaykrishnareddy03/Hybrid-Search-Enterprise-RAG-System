import hashlib

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import CHROMA_DIR, COLLECTION_NAME
from retrieval.embeddings import get_embedding_model

BATCH_SIZE = 500
_vector_store = None


def get_vector_store():
    """Create the Chroma store lazily so importing this module stays cheap."""
    global _vector_store
    if _vector_store is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embedding_model(),
            persist_directory=str(CHROMA_DIR),
        )
    return _vector_store


def prepare_chunks(chunks):
    """Attach a stable content-hash ID to each chunk and drop exact duplicates."""
    unique_chunks, ids, seen = [], [], set()

    for chunk in chunks:
        source = chunk.metadata.get("source", "")
        page = chunk.metadata.get("page", 0)
        start = chunk.metadata.get("start_index", 0)
        raw = f"{source}|{page}|{start}|{chunk.page_content}"
        chunk_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()

        if chunk_id in seen:
            continue
        seen.add(chunk_id)

        chunk.metadata["_chunk_id"] = chunk_id
        unique_chunks.append(chunk)
        ids.append(chunk_id)

    return unique_chunks, ids


def index_chunks(chunks):
    """Replace all stored chunks from these sources with the new ones."""
    store = get_vector_store()
    chunks, ids = prepare_chunks(chunks)

    sources = list({c.metadata.get("source") for c in chunks})
    existing = store.get(where={"source": {"$in": sources}})
    if existing["ids"]:
        store.delete(ids=existing["ids"])
        print(f"Removed {len(existing['ids'])} old chunks")

    for i in range(0, len(chunks), BATCH_SIZE):
        store.add_documents(documents=chunks[i:i + BATCH_SIZE], ids=ids[i:i + BATCH_SIZE])

    total = store.get(include=[])["ids"]
    print(f"Indexed {len(chunks)} chunks (collection now holds {len(total)})")
    return len(chunks)


def load_all_chunks():
    """Return every stored chunk as a Document (used to build the BM25 index)."""
    data = get_vector_store().get(include=["documents", "metadatas"])
    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(data["documents"], data["metadatas"])
    ]


def dense_search(query, k):
    return get_vector_store().similarity_search(query, k=k)