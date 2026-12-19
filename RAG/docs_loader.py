
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.tools import tool


# PDF sources
pdf_urls = [
    "https://investor.sebi.gov.in/pdf/downloadable-documents/Financial%20Education%20Booklet%20-%20English.pdf",
    "https://a2ztaxcorp.net/wp-content/uploads/2025/09/CBIC-GST-Ready-Reckoner-indicating-updated-Central-Goods-and-Services-Tax-CGST-rates-on-goods.pdf"
]

# Load documents
all_documents = []

for url in pdf_urls:
    loader = PyPDFLoader(url)
    documents = loader.load()

    print(f"Loaded {len(documents)} pages")
    all_documents.extend(documents)

print("Total pages:", len(all_documents))

# Split documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(all_documents)

print("Total chunks:", len(chunks))

# Initialize embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

# Initialize ChromaDB
vector_store = Chroma(
    collection_name="finance_docs",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db"
)

# Generate deterministic IDs
ids = [
    f"chunk_{i}" for i in range(len(chunks))
]

# Insert documents
vector_store.add_documents(
    documents=chunks,
    ids=ids
)

print("Knowledge base ready!")
print("Stored documents:", vector_store._collection.count())

@tool
def search_finance_docs(question: str) -> str:
    """Search official Indian government financial documents for rules, regulations, tax rates, investment guidance, and financial education content."""
    results = vector_store.similarity_search(question, k=3)
    if not results:
        return "No relevant information found in the knowledge base."
    context = ""
    for doc in results:
        source = doc.metadata.get('source', 'Unknown')
        page = doc.metadata.get('page', 'N/A')
        context += f"Source: {source} (Page {page + 1})\n"
        context += f"Content: {doc.page_content}\n\n"
    return context