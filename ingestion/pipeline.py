
from ingestion.loader import load_pdf_documents
from ingestion.splitter import split_documents

def run_ingestion():

    print("\nStarting ingestion pipeline...")

    documents = load_pdf_documents()

    chunks = split_documents(documents)

    print("\nIngestion completed successfully!")
    print(f"Pages: {len(documents)}")
    print(f"Chunks: {len(chunks)}")

    return chunks

if __name__ == "__main__":
    run_ingestion()