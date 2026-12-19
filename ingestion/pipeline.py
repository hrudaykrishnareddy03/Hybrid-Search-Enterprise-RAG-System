from ingestion.loader import load_pdf_documents
from ingestion.splitter import split_documents
from retrieval.vector_store import index_chunks, get_vector_store
from retrieval.bm25 import reset_bm25


def run_ingestion():
    print("\nStarting ingestion pipeline...")

    documents = load_pdf_documents()
    chunks = split_documents(documents)
    stored = index_chunks(chunks)

    reset_bm25()  # force the keyword index to rebuild from the new data

    print("\nIngestion completed successfully!")
    print(f"Pages: {len(documents)} | Chunks stored: {stored}")
    return chunks


def ensure_index():
    """Ingest only if the vector store is empty (always true after a Space restart)."""
    count = len(get_vector_store().get(include=[])["ids"])
    if count == 0:
        print("Index is empty, running ingestion...")
        run_ingestion()
    else:
        print(f"Index ready with {count} chunks.")


if __name__ == "__main__":
    run_ingestion()