
import re
import hashlib
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from sentence_transformers import CrossEncoder

from rank_bm25 import BM25Okapi


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

PERSIST_DIRECTORY = str(PROJECT_ROOT / "chroma_langchain_db")

COLLECTION_NAME = "finance_docs"

PDF_URLS = [
    "https://investor.sebi.gov.in/pdf/downloadable-documents/Financial%20Education%20Booklet%20-%20English.pdf",

    "https://a2ztaxcorp.net/wp-content/uploads/2025/09/CBIC-GST-Ready-Reckoner-indicating-updated-Central-Goods-and-Services-Tax-CGST-rates-on-goods.pdf"
]

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

DENSE_K = 10
SPARSE_K = 10
FINAL_K = 5

RRF_K = 60

# Set True when you want to rebuild the entire knowledge base.
FORCE_REINGEST = False


# ==========================================
# 2. DOCUMENT LOADING
# ==========================================

def load_documents():

    all_documents = []

    for url in PDF_URLS:

        print(f"\nLoading: {url}")

        loader = PyPDFLoader(url)

        documents = loader.load()

        print(f"Loaded {len(documents)} pages")

        all_documents.extend(documents)

    print("\nTotal pages:", len(all_documents))

    return all_documents


# ==========================================
# 3. DOCUMENT CHUNKING
# ==========================================

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True
    )

    chunks = text_splitter.split_documents(documents)

    print("Total chunks:", len(chunks))

    return chunks


# ==========================================
# 4. GENERATE STABLE DOCUMENT IDS
# ==========================================

def generate_ids(chunks):

    ids = []

    for chunk in chunks:

        source = chunk.metadata.get("source", "")
        page = chunk.metadata.get("page", 0)
        start_index = chunk.metadata.get("start_index", 0)

        unique_text = (
            f"{source}|{page}|{start_index}|{chunk.page_content}"
        )

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

        chunk.metadata["_chunk_id"] = chunk_id

    return ids


# ==========================================
# 5. INITIALIZE EMBEDDINGS
# ==========================================

print("\nInitializing embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# ==========================================
# 6. INITIALIZE CHROMADB
# ==========================================

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=PERSIST_DIRECTORY
)

print("ChromaDB initialized.")


# ==========================================
# 7. DOCUMENT INGESTION
# ==========================================

def ingest_documents():

    print("\nStarting document ingestion...")

    documents = load_documents()

    chunks = split_documents(documents)

    ids = generate_ids(chunks)

    # Remove existing chunks from the configured sources
    existing = vector_store._collection.get(
        include=["metadatas"]
    )

    old_ids = [
        doc_id
        for doc_id, metadata in zip(
            existing["ids"],
            existing["metadatas"]
        )
        if metadata and metadata.get("source") in PDF_URLS
    ]

    if old_ids:

        vector_store.delete(ids=old_ids)

        print(f"Removed {len(old_ids)} old chunks.")

    # Insert new chunks
    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    print("\nIngestion completed!")

    print(
        "Stored chunks:",
        vector_store._collection.count()
    )


# ==========================================
# 8. LOAD EXISTING DOCUMENTS
# ==========================================

def load_existing_chunks():

    result = vector_store._collection.get(
        include=["documents", "metadatas"]
    )

    documents = []

    for doc_id, content, metadata in zip(
        result["ids"],
        result["documents"],
        result["metadatas"]
    ):

        if content:

            metadata = metadata or {}

            metadata["_chunk_id"] = doc_id

            documents.append(
                Document(
                    page_content=content,
                    metadata=metadata
                )
            )

    print(
        f"\nLoaded {len(documents)} existing chunks from ChromaDB."
    )

    return documents


# ==========================================
# 9. INITIALIZE KNOWLEDGE BASE
# ==========================================

if FORCE_REINGEST or vector_store._collection.count() == 0:

    ingest_documents()

else:

    print("\nExisting knowledge base found.")

    print(
        "Stored chunks:",
        vector_store._collection.count()
    )


# Load all documents for sparse retrieval
all_chunks = load_existing_chunks()


# ==========================================
# 10. BM25 SPARSE RETRIEVAL
# ==========================================

def tokenize(text):

    return re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )


print("\nBuilding BM25 index...")

tokenized_corpus = [
    tokenize(doc.page_content)
    for doc in all_chunks
]

bm25 = BM25Okapi(tokenized_corpus)

print("BM25 index ready!")


def sparse_search(query, k=SPARSE_K):

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    results = []

    for index in ranked_indices[:k]:

        if scores[index] > 0:

            results.append(all_chunks[index])

    return results

# ==========================================
# CROSS-ENCODER RERANKER
# ==========================================

print("\nLoading Cross-Encoder...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

print("Cross-Encoder ready!")

def rerank_documents(query, documents, top_k=3):

    if not documents:
        return []

    pairs = [
        (query, doc.page_content)
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    ranked_results = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    print("\nRERANKING RESULTS")

    final_results = []

    for doc, score in ranked_results[:top_k]:

        print(f"\nRelevance score: {float(score):.4f}")
        print(f"Source: {doc.metadata.get('source')}")
        print(f"Page: {doc.metadata.get('page', 'N/A')}")
        print(f"Content: {doc.page_content[:300]}...")

        final_results.append(doc)

    return final_results
    
# ==========================================
# 11. DENSE SEMANTIC RETRIEVAL
# ==========================================

def dense_search(query, k=DENSE_K):

    results = vector_store.similarity_search(
        query,
        k=k
    )

    return results


# ==========================================
# 12. RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    k=RRF_K
):

    fused_scores = {}

    documents = {}

    # Dense ranking
    for rank, doc in enumerate(dense_results, start=1):

        doc_id = doc.metadata["_chunk_id"]

        fused_scores[doc_id] = (
            fused_scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

        documents[doc_id] = doc

    # Sparse ranking
    for rank, doc in enumerate(sparse_results, start=1):

        doc_id = doc.metadata["_chunk_id"]

        fused_scores[doc_id] = (
            fused_scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

        documents[doc_id] = doc

    ranked_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    final_results = []

    for doc_id in ranked_ids[:FINAL_K]:

        doc = documents[doc_id]

        final_results.append(doc)

    return final_results


# ==========================================
# 13. HYBRID SEARCH
# ==========================================
def hybrid_search(query):

    print("\nPerforming dense retrieval...")

    dense_results = dense_search(query)

    print("Dense results:", len(dense_results))

    print("\nPerforming sparse retrieval...")

    sparse_results = sparse_search(query)

    print("Sparse results:", len(sparse_results))

    print("\nPerforming RRF fusion...")

    fused_results = reciprocal_rank_fusion(
        dense_results,
        sparse_results
    )

    print("Fused results:", len(fused_results))

    print("\nPerforming cross-encoder reranking...")

    reranked_results = rerank_documents(
        query,
        fused_results,
        top_k=3
    )

    print("\nFinal results:", len(reranked_results))

    return reranked_results

# ==========================================
# 14. RETRIEVAL OUTPUT
# ==========================================

def format_results(results):

    if not results:

        return "No relevant information found."

    context = ""

    for index, doc in enumerate(results, start=1):

        source = doc.metadata.get(
            "source",
            "Unknown"
        )

        page = doc.metadata.get(
            "page",
            "N/A"
        )

        if isinstance(page, int):
            page = page + 1

        context += f"\n--- Result {index} ---\n"

        context += f"Source: {source}\n"

        context += f"Page: {page}\n"

        context += f"Content:\n{doc.page_content}\n"

    return context


# ==========================================
# 15. LANGCHAIN SEARCH TOOL
# ==========================================

@tool
def search_finance_docs(question: str) -> str:
    """
    Search financial and GST documents using hybrid retrieval.

    Retrieves relevant information using semantic search,
    BM25 keyword search, and Reciprocal Rank Fusion.
    """

    results = hybrid_search(question)

    return format_results(results)


# ==========================================
# 16. MANUAL TESTING
# ==========================================

if __name__ == "__main__":

    print("\n" + "=" * 50)

    print("HYBRID SEARCH ENTERPRISE RAG SYSTEM")

    print("=" * 50)

    while True:

        question = input(
            "\nEnter your question (or 'exit'): "
        )

        if question.lower().strip() == "exit":

            print("Exiting RAG system...")

            break

        results = search_finance_docs.invoke(
            {"question": question}
        )

        print("\nRETRIEVED CONTEXT:")

        print(results)

        print("\n" + "=" * 50)
