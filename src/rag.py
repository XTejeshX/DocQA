"""
rag.py - retrieval and answer generation for DocQA.

Query-time pipeline:
    question -> embed it -> find the closest chunks in Chroma ->
    put those chunks + the question into a prompt -> local LLM (Ollama) answers.

Run ingest.py first: it builds the Chroma store that this module reads.
"""

import os

from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

# --- Configuration -----------------------------------------------------------

# Paths are built relative to this file so the project runs on any machine.
# This file lives in <project>/src/, so the project root is one level up.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")

# These two must match what ingest.py used. Vectors from different embedding
# models can't be compared, and a different collection name would silently
# open an empty store instead of raising an error.
COLLECTION_NAME = "docqa"
EMBEDDING_MODEL = "nomic-embed-text"

LLM_MODEL = "qwen2.5:7b-instruct"

# The exact reply the model must give when the retrieved text has no answer.
# Kept as a constant so other code (e.g. the UI) can detect a refusal.
NOT_FOUND_MESSAGE = "I could not find that information in the provided document."

# --- Setup (runs once, when this module is imported) -------------------------

embedding_obj = OllamaEmbeddings(model=EMBEDDING_MODEL)

# Open the existing store. We use Chroma(...) here, not Chroma.from_documents,
# because the chunks were already added by ingest.py.
vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embedding_obj,
    persist_directory=CHROMA_DIR,
)

# temperature=0 keeps output as predictable as possible, which suits question
# answering over documents. Wording can still vary slightly between runs.
llm = ChatOllama(model=LLM_MODEL, temperature=0)


# --- Core functions ----------------------------------------------------------

def retrieve(question, k=3):
    """Return the k chunks (LangChain Documents) closest in meaning to the question.

    Documents are returned as-is rather than as plain text, so callers can read
    both the text (.page_content) and the metadata (.metadata).

    Note: Chroma always returns the k nearest chunks, even if none are relevant.
    """
    return vectorstore.similarity_search(question, k=k)


def answer(question):
    """Answer a question using only the retrieved chunks.

    Returns a dict:
        {"answer": str, "sources": [{"file": ..., "page": ..., "preview": ...}]}

    "sources" lists what was retrieved, not proof that the answer used it, so it
    is also filled when the answer is a refusal.
    """
    docs = retrieve(question)

    # Join the chunk texts into one context block for the prompt.
    texts = []
    for doc in docs:
        texts.append(doc.page_content)
    context = "\n\n".join(texts)

    # Collect source info so a user can check where the answer came from.
    sources = []
    for doc in docs:
        sources.append({
            "file": os.path.basename(doc.metadata["source"]),
            "page": doc.metadata["page_label"],
            # Flatten newlines so the preview prints on one line.
            "preview": doc.page_content[:100].replace("\n", " "),
        })

    # The prompt restricts the model to the retrieved text and gives it a fixed
    # refusal sentence, since retrieval alone can't tell "relevant" from "nearest".
    prompt = f"""You are a precise document Q&A assistant.
Answer the question using ONLY the facts provided in the Context below.
- Do not make assumptions or use external knowledge.
- If the Context does not contain enough information to answer the question, reply strictly with: "{NOT_FOUND_MESSAGE}"

Context:
{context}

Question:{question}

Answer :"""

    reply = llm.invoke(prompt)  # returns an AIMessage; .content holds the text
    return {"answer": reply.content, "sources": sources}


# --- Manual testing ----------------------------------------------------------

def show(question):
    """Print an answer and its sources (helper for manual testing)."""
    result = answer(question)
    print("Q:", question)
    print("A:", result["answer"])
    print("Sources:")
    for src in result["sources"]:
        print("  -", src["file"], "| page", src["page"], "|", src["preview"])
    print("-" * 80)


# Only runs with `python rag.py`, not when another file imports this module.
if __name__ == "__main__":
    show("What Python projects has the candidate built?")  # answer is in the document
    show("Where did this person study?")                   # answer is in the document
    show("What is the candidate's favorite food?")         # not in the document: should refuse
    show("Does the candidate know Java?")                  # related but absent: should refuse