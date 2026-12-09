import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

CORPUS_PATH = "data/pubmed_corpus/pubmed_abstracts_final.json"
MODEL_NAME = "ncbi/MedCPT-Cross-Encoder"

print("Loading corpus...")

with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    corpus = json.load(f)

query = "polycystic ovary syndrome cardiovascular risk"

# Use the top 5 documents from our successful dense retrieval test.
candidate_indices = [0, 10860, 1942, 27059, 33018]

print("Loading MedCPT Cross-Encoder...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME
).to("cuda")

model.eval()

pairs = []

for idx in candidate_indices:
    doc = corpus[idx]
    document_text = f"{doc['title']} {doc['abstract']}"
    pairs.append([query, document_text])

inputs = tokenizer(
    pairs,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
)

inputs = {
    key: value.to("cuda")
    for key, value in inputs.items()
}

with torch.no_grad():
    outputs = model(**inputs)

logits = outputs.logits

if logits.shape[-1] == 1:
    scores = logits[:, 0]
else:
    scores = logits[:, -1]

scores = scores.cpu().numpy()

results = []

for idx, score in zip(candidate_indices, scores):
    doc = corpus[idx]

    results.append({
        "index": idx,
        "pmid": str(doc["pmid"]),
        "title": doc["title"],
        "score": float(score)
    })

results.sort(
    key=lambda x: x["score"],
    reverse=True
)

print("\nReranking successful!")
print("Query:", query)
print("\nReranked results:")

for rank, result in enumerate(results, start=1):
    print(f"\nRank {rank}")
    print("Index:", result["index"])
    print("Score:", result["score"])
    print("PMID:", result["pmid"])
    print("Title:", result["title"])

print(
    "\nCUDA memory used:",
    round(torch.cuda.memory_allocated() / 1024**2, 1),
    "MB"
)