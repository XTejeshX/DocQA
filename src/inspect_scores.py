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
K = 6  # the demo store holds only 6 chunks, so this ranks all of them

question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION

print("Question:", question)
for doc, score in vectorstore.similarity_search_with_score(question, k=K):
    print("-" * 80)
    print(f"score: {score:.4f}")
    print(doc.page_content)