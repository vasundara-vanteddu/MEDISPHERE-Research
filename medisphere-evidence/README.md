# medisphere-evidence

**A reusable, independently installable biomedical RAG and risk-aware tri-state evidence verification toolkit.**

> **Research Disclaimer:** `medisphere-evidence` is an experimental research prototype. Default thresholds, study-design weights, heuristic conflict rules, and applicability filters are **not clinically validated** and must **not** be used for real patient diagnosis or treatment decisions.

---

## 1. Key Capabilities

1. **Zero Core Third-Party Dependencies:** Runs on Python >= 3.10 standard library out of the box (optional extras add `rank-bm25`, `faiss-cpu`, `torch`, `transformers`, `requests`, and `pydantic`).
2. **Modular Biomedical RAG Stack (extracted & generalized from MediRAG-Trust):**
   - **Ingestion & Preprocessing (`medisphere_evidence.ingestion`):** Text normalization, JSON/JSONL corpus loading, deduplication, and word-window chunking (`BiomedicalDocument`, `preprocess_corpus`, `chunk_document`).
   - **Sparse Lexical Retrieval (`medisphere_evidence.retrieval.bm25`):** Pure-Python Okapi BM25 (`BM25Retriever`) with JSON persistence and optional `rank_bm25` backend.
   - **Dense Retrieval (`medisphere_evidence.retrieval.dense`):** Pure-Python cosine similarity (`DenseRetriever` + `TfidfDenseEncoder`), custom `TextEncoder` adapters, plus lazy `MedCPTEncoder` and FAISS index support.
   - **Hybrid Fusion (`medisphere_evidence.retrieval.rrf`, `hybrid`):** `reciprocal_rank_fusion` and `HybridRetriever`.
   - **Reranking (`medisphere_evidence.reranking`):** `LexicalOverlapReranker`, `CallableReranker`, and lazy HuggingFace `CrossEncoderReranker` / `MedCPTReranker`.
   - **Integrated Pipeline (`medisphere_evidence.pipeline`):** Full `Document input -> preprocessing -> BM25 / dense / hybrid RRF -> reranking -> evidence verification -> ANSWER / CONFLICT / ABSTAIN -> citations & guarded generation` via `BiomedicalRAGPipeline`.
3. **Risk-Aware Tri-State Evidence Gate (`medisphere_evidence.gate`):**
   - `ANSWER` — Sufficient relevant, applicable, non-retracted evidence satisfies risk-tiered quorum & cumulative validity.
   - `CONFLICT` — Comparable valid studies report opposing clinical directions.
   - `ABSTAIN` — Insufficient quorum, low validity, retracted/EoC quarantine, applicability exclusions, invalid scores, or uncalibrated `HIGH`-risk scores.
4. **Protocol-Based Customizability (`medisphere_evidence.interfaces`):** Swap any `Retriever`, `TextEncoder`, `Reranker`, `ScoreNormalizer`, `RiskClassifier`, `MetadataValidator`, `ConflictDetector`, `AnswerGenerator`, or `ClaimLLMClient`.

---

## 2. Installation

### Core Pure-Python Installation (Zero Mandatory Dependencies)
```bash
pip install ./medisphere-evidence
# Or editable install for development:
pip install -e ./medisphere-evidence
```

### Optional Extras
```bash
pip install "./medisphere-evidence[bm25]"       # rank-bm25 acceleration
pip install "./medisphere-evidence[dense]"      # numpy, torch, transformers, faiss-cpu (MedCPT + FAISS)
pip install "./medisphere-evidence[rerank]"     # torch, transformers (MedCPT Cross-Encoder)
pip install "./medisphere-evidence[retrieval]"  # Full ML retrieval + reranking stack
pip install "./medisphere-evidence[llm]"        # requests (HTTP Claim Intelligence)
pip install "./medisphere-evidence[pydantic]"   # Optional Pydantic adapters
pip install "./medisphere-evidence[dev]"        # pytest for running test suites
pip install "./medisphere-evidence[all]"        # All optional dependencies
```

---

## 3. Quickstart: End-to-End Biomedical RAG Pipeline

```python
from medisphere_evidence import BiomedicalRAGPipeline, LexicalOverlapReranker, PipelineConfig

corpus = [
    {
        "pmid": "8001",
        "title": "SGLT2 Inhibitors in Adult Heart Failure",
        "abstract": "Randomized controlled trial in adults showed empagliflozin SGLT2 inhibitor therapy improved survival in heart failure.",
        "publication_year": 2024,
        "study_type": "rct",
        "human_subject_status": "HUMAN_PARTICIPANTS",
    },
    {
        "pmid": "8002",
        "title": "SGLT2 Inhibitors Empagliflozin Heart Failure Meta-Analysis",
        "abstract": "Systematic review and meta-analysis of SGLT2 inhibitors confirmed improved clinical outcomes in adult heart failure.",
        "publication_year": 2023,
        "study_type": "meta_analysis",
        "human_subject_status": "HUMAN_PARTICIPANTS",
    },
    {
        "pmid": "8003",
        "title": "RETRACTED: Unverified Supplement Heart Failure Study",
        "abstract": "This article has been retracted due to fabricated data.",
        "publication_year": 2024,
        "study_type": "rct",
    },
]

pipeline = BiomedicalRAGPipeline.from_corpus(
    corpus,
    use_bm25=True,
    use_dense=True,
    reranker=LexicalOverlapReranker(),
    config=PipelineConfig(candidate_k=5, top_k=3),
)

# 1) Supported MEDIUM-risk clinical query -> ANSWER (cites 8001/8002; quarantines 8003)
ans = pipeline.run("SGLT2 inhibitors empagliflozin adult heart failure outcomes")
print(ans.decision.value)                        # ANSWER
print([c["pmid"] for c in ans.citations])        # ['8002', '8001']
print([r.value for r in ans.reason_codes])       # includes RETRACTED_SOURCE_QUARANTINED

# 2) Unsupported HIGH-risk emergency query -> ABSTAIN (fail-closed)
# Abstains because HIGH-risk thresholds require stronger relevance (>= 0.65), quorum,
# and a validated calibrated ScoreContract (uncalibrated lexical scores fail closed).
abstain = pipeline.run("Emergency dosing protocol for acute heart failure cardiogenic shock")
print(abstain.decision.value)                    # ABSTAIN
print(abstain.citations)                         # []
```

---

## 4. Runnable Examples

All examples in `examples/` run standalone with zero dependency on the MediRAG-Trust website or local model servers:

- [`examples/quickstart_minimal.py`](examples/quickstart_minimal.py) — Evidence gate over external cosine scores with `ScoreContract` vs fail-closed `HIGH` risk.
- [`examples/bm25_example.py`](examples/bm25_example.py) — Standalone Okapi BM25 retrieval.
- [`examples/dense_retrieval_example.py`](examples/dense_retrieval_example.py) — Standalone TF-IDF dense retrieval & custom `CallableTextEncoder`.
- [`examples/hybrid_rrf_example.py`](examples/hybrid_rrf_example.py) — Hybrid BM25 + Dense search with Reciprocal Rank Fusion (`reciprocal_rank_fusion`).
- [`examples/reranking_example.py`](examples/reranking_example.py) — `LexicalOverlapReranker` and custom logit `CallableReranker`.
- [`examples/evidence_verification_example.py`](examples/evidence_verification_example.py) — Standalone `CONFLICT` and `ABSTAIN` verification scenarios.
- [`examples/complete_pipeline_example.py`](examples/complete_pipeline_example.py) — Full ingestion -> hybrid RRF -> reranking -> gate -> guarded generation pipeline.
- [`examples/custom_interfaces.py`](examples/custom_interfaces.py) — Injecting custom `RiskClassifier` and `ScoreNormalizer`.
- [`examples/experimental_claims_mock.py`](examples/experimental_claims_mock.py) — Optional experimental Claim Intelligence with mocked `ClaimLLMClient`.

---

## 5. Evaluation & Benchmarking

Reproducible scripts under `evaluation_scripts/` distinguish strictly between researcher-defined **synthetic** datasets and **human-annotated** relevance data:

```bash
cd medisphere-evidence

# Retrieval metrics (Recall@K, Precision@K, MRR, nDCG@K)
python evaluation_scripts/run_retrieval_eval.py

# Evidence verification, eligibility, applicability, abstention, and 7 single-factor ablations
python evaluation_scripts/run_evidence_and_abstention_eval.py
```

For full dataset descriptions, metric denominators, API docs, architecture notes, and troubleshooting:
- [API Reference](docs/api_reference.md)
- [Datasets & Evaluation](docs/datasets_and_evaluation.md)
- [Architecture & Closure Records](docs/architecture.md)
- [Troubleshooting Guide](docs/troubleshooting.md)

---

## 6. Known Limitations

- Built-in conflict detection uses surface-text polarity and heuristic PICO rules; it does not prove scientific or clinical contradiction.
- Retraction verification covers explicit metadata flags, publication types (`Retracted Publication`), `CommentsCorrections`, and text markers unless backed by an external registry check.
- Built-in pure-Python `TfidfDenseEncoder` and `LexicalOverlapReranker` are lightweight lexical baselines; semantic neural retrieval/reranking requires installing optional `[dense,rerank]` dependencies and local HuggingFace model caches (`ncbi/MedCPT-Query-Encoder`, `ncbi/MedCPT-Article-Encoder`, `ncbi/MedCPT-Cross-Encoder`). In offline environments missing `ncbi/MedCPT-Article-Encoder`, use `TfidfDenseEncoder`, precomputed embeddings/`faiss_index`, `CallableTextEncoder`, or `BM25Retriever` (see [Troubleshooting Guide](docs/troubleshooting.md)).
- Default `RiskThresholds` and `DEFAULT_STUDY_TYPE_WEIGHTS` are uncalibrated research defaults, and `ScoreContract.validate()` checks structural provenance rather than empirical calibration.

---

## 7. License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
