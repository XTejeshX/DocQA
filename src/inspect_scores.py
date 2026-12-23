"""
inspect_scores.py - show which chunks the search returns for a question, with scores.

Scores are distances: lower means closer in meaning. Use this to judge retrieval
quality and to tune k or the chunk settings in ingest.py.

Usage (from the src/ folder):
    python inspect_scores.py "Where did this person study?"
"""

import sys

from rag import vectorstore  # reuses the store setup from rag.py

DEFAULT_QUESTION = "Where did this person study?"
K = 15  # how many chunks to show (more than rag.py uses, to see the near misses)


# Runs only when this file is executed directly, not when it is imported.
if __name__ == "__main__":
    # Use the question typed on the command line, or the default one.
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION

    print("Question:", question)

    # Each result is a pair: the chunk and its distance from the question.
    for doc, score in vectorstore.similarity_search_with_score(question, k=K):
        print("-" * 80)
        print(f"score: {score:.4f}")  # 4 decimal places
        print(doc.page_content)
        print("page:", doc.metadata["page_label"])