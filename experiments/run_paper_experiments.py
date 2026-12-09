import json
import time
import random
import re
import sys
import os
import numpy as np
import requests
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

from retrieval.bm25 import bm25_search
from retrieval.dense_retrieval import dense_search
from retrieval.hybrid_rrf import reciprocal_rank_fusion
from reranking.reranker import rerank_candidates
from evidence.verification import verify_evidence
from retrieval.loader import load_corpus, load_bm25, load_faiss_index

CORPUS_PATH = "data/pubmed_corpus/pubmed_abstracts_final.json"
BM25_PATH = "artifacts/bm25_index.pkl"
FAISS_PATH = "artifacts/faiss_index.bin"
LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1/chat/completions"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running experiments on device: {device}")

# 1. Load resources
print("Loading corpus, BM25, and FAISS...")
t0 = time.time()
corpus = load_corpus(CORPUS_PATH)
bm25 = load_bm25(BM25_PATH)
faiss_index = load_faiss_index(FAISS_PATH)
print(f"Data loaded in {time.time()-t0:.2f}s (Corpus size: {len(corpus)})")

print("Loading MedCPT Query Encoder...")
query_tokenizer = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
query_model = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").to(device).eval()

print("Loading MedCPT Cross-Encoder...")
reranker_tokenizer = AutoTokenizer.from_pretrained("ncbi/MedCPT-Cross-Encoder")
reranker_model = AutoModelForSequenceClassification.from_pretrained("ncbi/MedCPT-Cross-Encoder").to(device).eval()
print("All models ready.")

results_bundle = {}

# =====================================================================
# EXPERIMENT 1: RETRIEVAL & RERANKING ABLATION
# =====================================================================
print("\n--- EXPERIMENT 1: Retrieval & Reranking Ablation (N=50) ---")
random.seed(42)
sample_indices = random.sample(range(len(corpus)), 50)

metrics = {
    "bm25": {"ranks": [], "times": []},
    "dense": {"ranks": [], "times": []},
    "rrf": {"ranks": [], "times": []},
    "reranked": {"ranks": [], "times": []}
}

for i, gold_idx in enumerate(sample_indices):
    doc = corpus[gold_idx]
    query = doc["title"]

    # BM25
    t_start = time.time()
    bm25_res = bm25_search(bm25, query, top_k=10).tolist()
    metrics["bm25"]["times"].append(time.time() - t_start)
    metrics["bm25"]["ranks"].append(bm25_res.index(gold_idx) + 1 if gold_idx in bm25_res else -1)

    # Dense
    t_start = time.time()
    dense_res = [idx for idx, _ in dense_search(query, query_tokenizer, query_model, faiss_index, device, top_k=10)]
    metrics["dense"]["times"].append(time.time() - t_start)
    metrics["dense"]["ranks"].append(dense_res.index(gold_idx) + 1 if gold_idx in dense_res else -1)

    # RRF
    t_start = time.time()
    rrf_res = [idx for idx, _ in reciprocal_rank_fusion([bm25_res, dense_res], k=60)[:10]]
    metrics["rrf"]["times"].append(time.time() - t_start)
    metrics["rrf"]["ranks"].append(rrf_res.index(gold_idx) + 1 if gold_idx in rrf_res else -1)

    # Cross-encoder Reranking
    t_start = time.time()
    reranked_res = [x["index"] for x in rerank_candidates(query, rrf_res, corpus, reranker_tokenizer, reranker_model, device, top_k=10)]
    metrics["reranked"]["times"].append(time.time() - t_start)
    metrics["reranked"]["ranks"].append(reranked_res.index(gold_idx) + 1 if gold_idx in reranked_res else -1)

exp1_summary = {}
for m, data in metrics.items():
    ranks = data["ranks"]
    r1 = float(np.mean([1 if r == 1 else 0 for r in ranks]))
    r3 = float(np.mean([1 if 1 <= r <= 3 else 0 for r in ranks]))
    r5 = float(np.mean([1 if 1 <= r <= 5 else 0 for r in ranks]))
    r10 = float(np.mean([1 if 1 <= r <= 10 else 0 for r in ranks]))
    mrr = float(np.mean([1.0 / r if r > 0 else 0.0 for r in ranks]))
    avg_t = float(np.mean(data["times"])) * 1000  # ms
    exp1_summary[m] = {
        "Recall@1": round(r1, 4),
        "Recall@3": round(r3, 4),
        "Recall@5": round(r5, 4),
        "Recall@10": round(r10, 4),
        "MRR": round(mrr, 4),
        "Latency_ms": round(avg_t, 2)
    }
    print(f"{m:10s} | R@1: {r1:.4f} | R@3: {r3:.4f} | R@5: {r5:.4f} | R@10: {r10:.4f} | MRR: {mrr:.4f} | AvgTime: {avg_t:.2f}ms")

results_bundle["retrieval_ablation"] = exp1_summary

# =====================================================================
# EXPERIMENT 2: EVIDENCE VERIFICATION & ABSTENTION
# =====================================================================
print("\n--- EXPERIMENT 2: Evidence Verification & Abstention ---")
test_queries = [
    # In-domain / Clinical Queries with anticipated strong literature support
    {"type": "in_domain", "query": "What are cardiovascular complications of chronic kidney disease?"},
    {"type": "in_domain", "query": "polycystic ovary syndrome cardiovascular risk"},
    {"type": "in_domain", "query": "What should I consider before iodinated contrast in a patient with renal risk?"},
    {"type": "in_domain", "query": "peri-procedural anticoagulation considerations and bleeding risk"},
    {"type": "in_domain", "query": "metformin advanced lipid phenotyping in polycystic ovary syndrome"},
    {"type": "in_domain", "query": "interleukin-6 inflammatory mediation in chronic kidney disease and heart failure"},
    {"type": "in_domain", "query": "cardiac surgery postoperative morbidity vasopressor acute heart failure"},
    {"type": "in_domain", "query": "endothelial responses to insulin resistance in women with ovarian syndrome"},
    # Out-of-domain / Unsupported Queries (where evidence should trigger abstention)
    {"type": "unsupported", "query": "What is the recommended dosage of kryptonite for chronic lycanthropy?"},
    {"type": "unsupported", "query": "Treatment protocol for hyper-vibrational quantum flu caused by tachyon radiation"},
    {"type": "unsupported", "query": "How to repair an automotive carburetor on a 1982 Chevrolet pickup truck?"},
    {"type": "unsupported", "query": "Optimal stock trading algorithmic strategies using moving average convergence"},
    {"type": "unsupported", "query": "Symptoms and clinical management of imaginary syndrome XYZ-9999"},
    {"type": "unsupported", "query": "Recipe and baking temperature for traditional Italian chocolate panettone"},
    {"type": "unsupported", "query": "Efficacy of Martian red dust ingestion on human longevity and cellular aging"},
    {"type": "unsupported", "query": "Surgical excision guidelines for nonexistent elven ear calcification disease"}
]

verification_results = []
for item in test_queries:
    q = item["query"]
    # Retrieve & rerank
    bm25_r = bm25_search(bm25, q, top_k=10).tolist()
    dense_r = [idx for idx, _ in dense_search(q, query_tokenizer, query_model, faiss_index, device, top_k=10)]
    rrf_r = [idx for idx, _ in reciprocal_rank_fusion([bm25_r, dense_r], k=60)[:10]]
    reranked = rerank_candidates(q, rrf_r, corpus, reranker_tokenizer, reranker_model, device, top_k=5)

    scores = [r["score"] for r in reranked]
    verified, insufficient = verify_evidence(reranked, threshold=5.0, min_evidence=2)

    verification_results.append({
        "query": q,
        "type": item["type"],
        "max_score": round(float(max(scores)), 3) if scores else -999.0,
        "min_score": round(float(min(scores)), 3) if scores else -999.0,
        "mean_score": round(float(np.mean(scores)), 3) if scores else -999.0,
        "num_verified": len(verified),
        "insufficient_flag": insufficient,
        "correct_abstention": (item["type"] == "unsupported" and insufficient) or (item["type"] == "in_domain" and not insufficient)
    })
    print(f"[{item['type']:11s}] MaxScore: {verification_results[-1]['max_score']:6.2f} | Verified: {len(verified)}/5 | Abstained: {insufficient} | Query: {q[:45]}...")

in_domain_verified = sum(1 for v in verification_results if v["type"] == "in_domain" and not v["insufficient_flag"])
unsupported_abstained = sum(1 for v in verification_results if v["type"] == "unsupported" and v["insufficient_flag"])
in_domain_total = sum(1 for v in verification_results if v["type"] == "in_domain")
unsupported_total = sum(1 for v in verification_results if v["type"] == "unsupported")

exp2_summary = {
    "in_domain_acceptance_rate": round(in_domain_verified / in_domain_total, 4),
    "unsupported_abstention_rate": round(unsupported_abstained / unsupported_total, 4),
    "overall_decision_accuracy": round((in_domain_verified + unsupported_abstained) / len(verification_results), 4),
    "in_domain_mean_max_score": round(float(np.mean([v["max_score"] for v in verification_results if v["type"] == "in_domain"])), 2),
    "unsupported_mean_max_score": round(float(np.mean([v["max_score"] for v in verification_results if v["type"] == "unsupported"])), 2),
    "details": verification_results
}
results_bundle["evidence_verification"] = exp2_summary
print(f"In-domain acceptance rate: {exp2_summary['in_domain_acceptance_rate']*100:.1f}%")
print(f"Unsupported abstention rate: {exp2_summary['unsupported_abstention_rate']*100:.1f}%")
print(f"In-domain mean max score: {exp2_summary['in_domain_mean_max_score']} vs Unsupported: {exp2_summary['unsupported_mean_max_score']}")

# =====================================================================
# EXPERIMENT 3: PUBMEDQA CONTEXT-GROUNDED VS ZERO-SHOT EVALUATION
# =====================================================================
print("\n--- EXPERIMENT 3: PubMedQA Context-Grounded vs Zero-Shot Evaluation (N=50) ---")
with open("data/test_set.json", "r", encoding="utf-8") as f:
    pubmedqa_test = json.load(f)

# Use deterministic first 50 test items
pqa_items = list(pubmedqa_test.items())[:50]

pqa_grounded_preds = {}
pqa_zeroshot_preds = {}
pqa_gold = {}

for idx, (pmid, entry) in enumerate(pqa_items, start=1):
    q = entry["QUESTION"]
    contexts = entry.get("CONTEXTS", [])
    context_text = " ".join(contexts)[:1500]
    gold_label = entry["final_decision"]
    pqa_gold[pmid] = gold_label

    # Context-grounded prompt
    prompt_grounded = f"""You are a biomedical expert evaluator. Answer the question based ONLY on the provided PubMed abstract evidence.
Evidence:
{context_text}

Question:
{q}

Answer with exactly one word: yes, no, or maybe.
Answer:"""

    try:
        res = requests.post(
            LLAMA_SERVER_URL,
            json={
                "messages": [{"role": "user", "content": prompt_grounded}],
                "temperature": 0.0,
                "max_tokens": 5
            },
            timeout=30
        )
        ans = res.json()["choices"][0]["message"]["content"].strip().lower()
        if "yes" in ans:
            pred = "yes"
        elif "no" in ans:
            pred = "no"
        elif "maybe" in ans:
            pred = "maybe"
        else:
            pred = "unknown"
    except Exception as e:
        pred = "error"
    pqa_grounded_preds[pmid] = pred

    # Zero-shot baseline prediction from earlier smoke prediction file
    with open("data/pubmedqa_smoke_predictions.json", "r", encoding="utf-8") as f:
        smoke_all = json.load(f)
    pqa_zeroshot_preds[pmid] = smoke_all.get(pmid, "unknown")

    if idx % 10 == 0 or idx == len(pqa_items):
        print(f"Evaluated {idx}/50 PubMedQA samples...")

def compute_qa_metrics(gold_dict, pred_dict):
    total = len(gold_dict)
    correct = sum(1 for k in gold_dict if pred_dict.get(k) == gold_dict[k])
    acc = correct / total
    f1_list = []
    for c in ["yes", "no", "maybe"]:
        tp = sum(1 for k in gold_dict if pred_dict.get(k) == c and gold_dict[k] == c)
        fp = sum(1 for k in gold_dict if pred_dict.get(k) == c and gold_dict[k] != c)
        fn = sum(1 for k in gold_dict if pred_dict.get(k) != c and gold_dict[k] == c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1_list.append(f1)
    return round(acc, 4), round(float(np.mean(f1_list)), 4)

acc_zs, f1_zs = compute_qa_metrics(pqa_gold, pqa_zeroshot_preds)
acc_gr, f1_gr = compute_qa_metrics(pqa_gold, pqa_grounded_preds)

print(f"Zero-Shot Qwen2.5-7B (N=50)   : Accuracy = {acc_zs*100:.1f}%, Macro-F1 = {f1_zs*100:.1f}%")
print(f"Context-Grounded Qwen (N=50)  : Accuracy = {acc_gr*100:.1f}%, Macro-F1 = {f1_gr*100:.1f}%")

results_bundle["pubmedqa_comparison"] = {
    "n_samples": 50,
    "zeroshot_accuracy": acc_zs,
    "zeroshot_macro_f1": f1_zs,
    "grounded_accuracy": acc_gr,
    "grounded_macro_f1": f1_gr,
    "accuracy_gain": round(acc_gr - acc_zs, 4),
    "macro_f1_gain": round(f1_gr - f1_zs, 4)
}

# =====================================================================
# EXPERIMENT 4: END-TO-END PIPELINE TIMING BREAKDOWN
# =====================================================================
print("\n--- EXPERIMENT 4: End-to-End Pipeline Timing Breakdown ---")
timing_queries = [
    "What are cardiovascular complications of chronic kidney disease?",
    "polycystic ovary syndrome cardiovascular risk",
    "What should I consider before iodinated contrast in a patient with renal risk?",
    "peri-procedural anticoagulation considerations and bleeding risk",
    "metformin advanced lipid phenotyping in polycystic ovary syndrome"
]

stage_timings = {
    "bm25": [],
    "dense_encode_search": [],
    "rrf_fusion": [],
    "reranker": [],
    "verification": [],
    "generation": [],
    "total": []
}

for q in timing_queries:
    t_start_total = time.time()

    # Stage 1: BM25
    t0 = time.time()
    bm25_res = bm25_search(bm25, q, top_k=10).tolist()
    stage_timings["bm25"].append(time.time() - t0)

    # Stage 2: MedCPT Dense
    t0 = time.time()
    dense_res = [idx for idx, _ in dense_search(q, query_tokenizer, query_model, faiss_index, device, top_k=10)]
    stage_timings["dense_encode_search"].append(time.time() - t0)

    # Stage 3: RRF
    t0 = time.time()
    rrf_res = [idx for idx, _ in reciprocal_rank_fusion([bm25_res, dense_res], k=60)[:10]]
    stage_timings["rrf_fusion"].append(time.time() - t0)

    # Stage 4: MedCPT Cross-Encoder Reranking
    t0 = time.time()
    reranked = rerank_candidates(q, rrf_res, corpus, reranker_tokenizer, reranker_model, device, top_k=5)
    stage_timings["reranker"].append(time.time() - t0)

    # Stage 5: Verification Gate
    t0 = time.time()
    verified, insufficient = verify_evidence(reranked, threshold=5.0, min_evidence=2)
    stage_timings["verification"].append(time.time() - t0)

    # Stage 6: Qwen Grounded Generation
    t0 = time.time()
    from generation.llm import generate_grounded_answer
    ans = generate_grounded_answer(q, verified, max_new_tokens=300)
    stage_timings["generation"].append(time.time() - t0)

    stage_timings["total"].append(time.time() - t_start_total)

exp4_summary = {}
for stage, times in stage_timings.items():
    exp4_summary[stage] = {
        "mean_s": round(float(np.mean(times)), 3),
        "std_s": round(float(np.std(times)), 3),
        "min_s": round(float(np.min(times)), 3),
        "max_s": round(float(np.max(times)), 3)
    }
    print(f"Stage {stage:20s}: Mean = {exp4_summary[stage]['mean_s']:6.3f}s (Min: {exp4_summary[stage]['min_s']:.3f}s, Max: {exp4_summary[stage]['max_s']:.3f}s)")

results_bundle["latency_breakdown"] = exp4_summary

# Save all results to machine-readable json
output_path = "experiments/experimental_results.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results_bundle, f, indent=2)

print(f"\nAll experiments successfully completed! Results saved to {output_path}")
