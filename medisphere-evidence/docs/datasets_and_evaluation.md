# Datasets, Evaluation Scripts, and Metrics

## 1. Clear Distinction Between Synthetic and Human-Annotated Datasets

| Dataset | Location | Nature | What It Evaluates |
| --- | --- | --- | --- |
| Phase 11 Synthetic Benchmark (41 scenarios, 14 categories) | Bundled in `medisphere_evidence.evaluation.benchmark` | **Synthetic** (researcher-defined ground truth) | Tri-state decision accuracy, conflict vs. incomparability, quarantine precision/recall, applicability exclusion, accounting invariants, risk-rationale consistency, and 7 single-factor ablations |
| Synthetic Retrieval QRELs v1 (12 queries, 24 docs, graded `0/1/2`) | `benchmarks/synthetic_retrieval_benchmark_v1.json` | **Synthetic** | End-to-end BM25 vs. TF-IDF dense cosine vs. Hybrid RRF vs. reranking (`Recall@K`, `Precision@K`, `MRR`, `nDCG@K`) |
| MEDISPHERE Human-Annotated Batch 5 (20 queries, 100 MedCPT-ranked PubMed abstracts) | Host repo `experiments/relevance_threshold_100_doc_labels_batch5.csv` | **Human-annotated topical relevance** (`Relevant`, `Partially Relevant`, `Irrelevant`) | Within-pool MedCPT ranking quality (`MRR`, `nDCG@K`, `Precision@K`) and exploratory sufficiency/abstention agreement (`--human-batch5-csv`) |

## 2. Reproducible Evaluation Scripts

Run from inside `medisphere-evidence/`:

```bash
# Retrieval evaluation (synthetic QRELs)
python evaluation_scripts/run_retrieval_eval.py

# Retrieval evaluation adding human-annotated pooled PubMed labels (if CSV available)
python evaluation_scripts/run_retrieval_eval.py \
  --human-batch5-csv ../experiments/relevance_threshold_100_doc_labels_batch5.csv

# Evidence sufficiency, applicability, conflict, abstention, and ablations
python evaluation_scripts/run_evidence_and_abstention_eval.py \
  --human-batch5-csv ../experiments/relevance_threshold_100_doc_labels_batch5.csv
```

## 3. Metric Definitions, Batch 5 Methodology, and Known Boundaries

- **General Retrieval Behavior:** `Recall@K`, `Precision@K`, `MRR`, and `nDCG@K` in `medisphere_evidence.evaluation.metrics` exclude queries where a metric's denominator is undefined (`None`) rather than forcing `0.0`, tracking active counts explicitly in `metric_denominators`.
- **Batch 5 Pool Limitation:** `relevance_threshold_100_doc_labels_batch5.csv` stores **only the top-5 pre-retrieved/MedCPT-reranked PubMed documents per query** (`20` queries x `5` docs = `100` judged pairs). Consequently, `Recall@5` (`1.0`) reflects recall within the 5-document candidate pool, **not** full-corpus recall across all ~39,994 PubMed abstracts.
- **Why `Precision@5` Is Pool-Prevalence Fixed at `0.45`:** Because every query pool has exactly 5 slots and `Precision@5` evaluates all 5 pooled documents together, within-pool `Precision@5` over all 20 queries necessarily equals the dataset prevalence of strict `"Relevant"` annotations (`45 / 100 = 0.45`), invariant to any re-ranking of those 5 items.
- **Different Denominators (`N=18` vs. `N=20`) in Batch 5:** Queries `8` and `20` contain `0` strict `"Relevant"` labels (`"Partially Relevant"` only):
  - **`MRR` (`N=18`) and `Recall@K` (`N=18`):** With `binary_relevance_threshold=2.0`, both functions return `None` when the strict-`Relevant` set is empty, averaging over the `18` queries with at least one `"Relevant"` document (`MRR=0.8148`, `Recall@1=0.2981`).
  - **`Precision@K` (`N=20`) and `nDCG@K` (`N=20`):** `Precision@K` returns `0.0` when candidates are non-empty even if 0 strict-`Relevant` items exist (`P@1=0.60`, `P@5=0.45` across all `20` queries; `0.6667` / `0.5000` over the `18` strict-`Relevant` queries). `ndcg_at_k` evaluates the full graded map `{Relevant: 2.0, Partially Relevant: 1.0, Irrelevant: 0.0}` (`g > 0`), so queries `8` and `20` have positive ideal DCG from their `"Partially Relevant"` (`1.0`) documents (`nDCG@5=1.0` each), yielding `nDCG@5=0.9182` over `N=20` (`0.9091` over the `18` strict-`Relevant` queries).
- **Topical Relevance vs. Evidence Sufficiency:** The CSV human labels measure **topical relevance** (`Relevant`, `Partially Relevant`, `Irrelevant`), **not** publication validity, recency, retraction status, human applicability, or clinical sufficiency. `run_evidence_and_abstention_eval.py` evaluates `TriStateEvidenceGate` against an exploratory topical-quorum proxy (`ProxyAcc=0.7`), where missing PubMed year/study-type/retraction metadata in the CSV leaves evidence unverified on those dimensions. Notably, both `allow_uncalibrated_high_risk=False` (default) and `allow_uncalibrated_high_risk=True` (`logit` mode) return `{'ANSWER': 12, 'ABSTAIN': 8}` on Batch 5 because all `3` `HIGH`-risk queries (`qid 6, 12, 19`) already abstain earlier due to insufficient quorum, cumulative validity, or excluded applicability before reaching high-risk calibration enforcement.
- **Synthetic Benchmark Boundary:** Synthetic scenario metrics report exact denominators in `metric_denominators` and `BENCHMARK_METRIC_DEFINITIONS`; no synthetic or exploratory metric establishes clinical validity or real-world medical safety.
