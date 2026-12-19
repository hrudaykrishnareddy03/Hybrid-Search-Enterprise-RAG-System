
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from config import PDF_SOURCES

def load_pdf_documents(sources=None):

    if sources is None:
        sources = PDF_SOURCES

    all_documents = []

    for source in sources:

        print(f"Loading document: {source}")

        try:
            loader = PyPDFLoader(source)
            documents = loader.load()

            print(f"Loaded {len(documents)} pages")

            all_documents.extend(documents)

        except Exception as error:
            raise RuntimeError(
                f"Failed to load PDF: {source}"
            ) from error

    print(f"Total pages loaded: {len(all_documents)}")

    return all_documents