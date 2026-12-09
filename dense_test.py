import json
import faiss
import torch
from transformers import AutoTokenizer, AutoModel

CORPUS_PATH = "data/pubmed_corpus/pubmed_abstracts_final.json"
FAISS_PATH = "artifacts/faiss_index.bin"
MODEL_NAME = "ncbi/MedCPT-Query-Encoder"

print("Loading corpus...")
with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    corpus = json.load(f)

print("Loading FAISS index...")
index = faiss.read_index(FAISS_PATH)

print("Loading MedCPT Query Encoder...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to("cuda")
model.eval()

query = "polycystic ovary syndrome cardiovascular risk"

inputs = tokenizer(
    [query],
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=64
)

inputs = {k: v.to("cuda") for k, v in inputs.items()}

with torch.no_grad():
    outputs = model(**inputs)

query_embedding = (
    outputs.last_hidden_state[:, 0, :]
    .cpu()
    .numpy()
    .astype("float32")
)

scores, indices = index.search(query_embedding, 5)

print("\nDense retrieval successful!")
print("Query:", query)
print("Embedding shape:", query_embedding.shape)
print("\nTop 5 results:")

for rank, (idx, score) in enumerate(
    zip(indices[0], scores[0]), start=1
):
    doc = corpus[int(idx)]

    print(f"\nRank {rank}")
    print("Index:", int(idx))
    print("Score:", float(score))
    print("PMID:", doc["pmid"])
    print("Title:", doc["title"])