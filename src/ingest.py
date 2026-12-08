"""
ingest.py - build the vector store that rag.py searches.

Ingestion pipeline:
    load the PDF -> split it into chunks -> embed each chunk -> store in Chroma

Run it once, and again whenever the source document changes:
    python ingest.py
"""

import os

from langchain_chroma import Chroma
# PyPDFLoader still lives in langchain_community, which prints a deprecation
# warning on import. It is harmless for now.
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Configuration -----------------------------------------------------------

# Paths are built relative to this file (<project>/src/ingest.py), so the
# project runs from any folder and on any machine.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_PATH = os.path.join(BASE_DIR, "data", "fake_resume.pdf")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")

# These two must match rag.py. Vectors from different embedding models can't
# be compared, and a different collection name would silently open an empty
# store instead of raising an error.
COLLECTION_NAME = "docqa"
EMBEDDING_MODEL = "nomic-embed-text"

# ~500 characters is a few bullet points: small enough for focused retrieval,
# large enough to keep some context. The overlap is a maximum, not a fixed
# amount: the splitter prefers to cut at line and sentence breaks.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 40


def main():
    # 1. Load: one Document per PDF page, holding the text and page metadata.
    docs = PyPDFLoader(PDF_PATH).load()

    # 2. Chunk: split each page into smaller pieces so retrieval can return
    #    just the relevant part instead of a whole page.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    print(f"Loaded {len(docs)} page(s), split into {len(chunks)} chunks.")

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    # 3. Reset the collection first. Chroma.from_documents appends, so without
    #    this every re-run would add the same chunks again (duplicates).
    Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    ).delete_collection()

    # 4. Embed every chunk and store the text + vector in Chroma on disk.
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=CHROMA_DIR,
    )
    print(f"Stored {vectorstore._collection.count()} chunks in {CHROMA_DIR}")


# Only runs with `python ingest.py`, not when another file imports this module.
if __name__ == "__main__":
    main()