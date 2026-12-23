# Run every test question through the app, save the results,
# and label each one as a pass or a type of failure.

import json
import os
from collections import Counter
from rag import answer,retrieve,NOT_FOUND_MESSAGE

# Build paths from this file's location, so the script works from any folder.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EVALS_QUESTIONS_PATH = os.path.join(BASE_DIR, "evals", "eval_questions.json")

# Load the test questions (a list of dictionaries) from the JSON file.
with open(EVALS_QUESTIONS_PATH, "r") as f:
    questions = json.load(f)
    
# One result per question will be collected here.
records = []

# Ask the app each question.
for item in questions:
    # The model's answer.
    result = answer(item['question'])
   
    # The chunks the retriever finds for the same question.
    docs = retrieve(item['question'])
    
    # Join the chunk texts into one string so it is easy to search.
    texts = []
    for doc in docs:
        texts.append(doc.page_content)
        
    retrieved = "\n\n".join(texts)
    
    # Keep everything needed to score this question later.
    records.append({
        "id" : item["id"],
        "type" : item["type"],
        "answer" : result["answer"],
        "retrieved" : retrieved,
        "must_include" : item["must_include"],
        "should_refuse" : item["should_refuse"]
    })


# Save all the results to a file, once, after the loop has finished.
RESULTS_DIR = os.path.join(BASE_DIR, "evals", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
output_path = os.path.join(RESULTS_DIR, "baseline.json")

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)


# --- Part 2: Phrase checker ---

# Clean up text so small differences (capitals, spacing, hyphens)
# do not cause a phrase to be missed.
def normalize(text):
     #  Remove line breaks after hyphens and strip all hyphens:
     # "look-\nup" -> "lookup", "look-up" -> "lookup"
    text = text.replace("-\r\n", "").replace("-\n", "").replace("-", "")
    #  Lowercase and collapse whitespace
    return " ".join(text.lower().split())


# Is the phrase in the text? "a|b" means either a or b is accepted.
def has_phrase(text, phrase):
    text = normalize(text)
    for option in phrase.split("|"):
        if normalize(option) in text:
            return True
    return False


# Decide why a question passed or failed. The order of the checks matters.
def classify(item, answer, retrieved):
    # Questions the document cannot answer: the app should refuse.
    if item["should_refuse"]:
        if answer.strip() == NOT_FOUND_MESSAGE:
            return "pass"
        return "missed refusal"
    
    # The answer has every required phrase.
    if all(has_phrase(answer, p) for p in item["must_include"]):
        return "pass"
    
    # A required phrase never reached the model: the retriever's fault.
    if not all(has_phrase(retrieved, p) for p in item["must_include"]):
        return "retrieval failure"
    
    # The text was there, but the model refused anyway.
    if answer.strip() == NOT_FOUND_MESSAGE:
        return "false refusal"
    
    # The text was there, but the answer missed something.
    return "model failure"



# Label every question and count the labels, overall and by question type.
counts = Counter()
by_type = Counter()

for r in records:
    label = classify(r, r["answer"], r["retrieved"])
    print(r["id"], label)
    counts[label] += 1
    by_type[(r["type"], label)] += 1

print(by_type)
print(counts)