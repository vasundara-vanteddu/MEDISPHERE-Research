import json
import pickle
import re

import faiss
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

CORPUS_PATH = "data/pubmed_corpus/pubmed_abstracts_final.json"
BM25_PATH = "artifacts/bm25_index.pkl"
FAISS_PATH = "artifacts/faiss_index.bin"

MODEL_NAME = "ncbi/MedCPT-Query-Encoder"

QUERY = "polycystic ovary syndrome cardiovascular risk"
CANDIDATE_K = 10
RRF_K = 60


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


print("Loading corpus...")

with open(CORPUS_PATH, "r", encoding="utf-8") as f:
    corpus = json.load(f)

print("Loading BM25...")

with open(BM25_PATH, "rb") as f:
    bm25 = pickle.load(f)

print("Loading FAISS...")

index = faiss.read_index(FAISS_PATH)

print("Loading MedCPT Query Encoder...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to("cuda")
model.eval()


# --------------------------------------------------
# 1. BM25 retrieval
# --------------------------------------------------

query_tokens = tokenize(QUERY)

bm25_scores = bm25.get_scores(query_tokens)

bm25_indices = np.argsort(bm25_scores)[::-1][:CANDIDATE_K]

bm25_ranked = [
    int(idx)
    for idx in bm25_indices
]


# --------------------------------------------------
# 2. Dense retrieval
# --------------------------------------------------

inputs = tokenizer(
    [QUERY],
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=64
)

inputs = {
    key: value.to("cuda")
    for key, value in inputs.items()
}

with torch.no_grad():
    outputs = model(**inputs)

query_embedding = (
    outputs.last_hidden_state[:, 0, :]
    .cpu()
    .numpy()
    .astype("float32")
)

dense_scores, dense_indices = index.search(
    query_embedding,
    CANDIDATE_K
)

dense_ranked = [
    int(idx)
    for idx in dense_indices[0]
]


# --------------------------------------------------
# 3. Reciprocal Rank Fusion
# --------------------------------------------------

rrf_scores = {}

for ranked_list in [
    bm25_ranked,
    dense_ranked
]:

    for rank, doc_idx in enumerate(
        ranked_list,
        start=1
    ):

        rrf_scores[doc_idx] = (
            rrf_scores.get(doc_idx, 0)
            + 1 / (RRF_K + rank)
        )


rrf_results = sorted(
    rrf_scores.items(),
    key=lambda x: x[1],
    reverse=True
)


# --------------------------------------------------
# 4. Display results
# --------------------------------------------------

print("\nHybrid retrieval successful!")

print("\nBM25 top 10:")
print(bm25_ranked)

print("\nDense top 10:")
print(dense_ranked)

print("\nRRF top 10:")

for rank, (idx, score) in enumerate(
    rrf_results[:10],
    start=1
):

    doc = corpus[idx]

    print(f"\nRank {rank}")
    print("Index:", idx)
    print("RRF score:", score)
    print("PMID:", doc["pmid"])
    print("Title:", doc["title"])


print(
    "\nCUDA memory used:",
    round(
        torch.cuda.memory_allocated() / 1024**2,
        1
    ),
    "MB"
)