# MEDISPHERE — Evidence-Grounded Medical Retrieval-Augmented Generation for Clinical Decision Support

> **Research & Clinical Safety Disclaimer**
>
> MEDISPHERE is an **experimental research prototype** for biomedical literature retrieval, evidence gating, and structured claim analysis. It is **not clinically validated**, has **not** undergone regulatory or prospective clinical evaluation, and **must not be used to diagnose, treat, or make real clinical decisions**. Always consult qualified healthcare professionals and authoritative clinical guidelines.

---

## 1. Overview

MEDISPHERE is a medical Retrieval-Augmented Generation (RAG) research prototype designed to retrieve peer-reviewed PubMed abstracts, verify whether retrieved evidence satisfies risk-aware reliability requirements before generation, and present traceable PMID citations rather than hallucinating unsupported medical recommendations.

---

## 2. Architecture & Processing Pipeline

```text
User Query
   │
   ├──► BM25 Lexical Retrieval (rank-bm25)
   │
   └──► MedCPT Dense Retrieval (ncbi/MedCPT-Query-Encoder + FAISS)
           │
           ▼
   Reciprocal Rank Fusion (RRF, k=60, candidate_k=10)
           │
           ▼
   MedCPT Cross-Encoder Reranking (ncbi/MedCPT-Cross-Encoder, top_k=5)
           │
           ▼
   Risk-Aware, Validity-Weighted Tri-State Evidence Gate
     ├── Query Risk Classification (LOW / MEDIUM / HIGH)
     ├── Metadata Weighting (study design, recency decay, retraction quarantine)
     └── Pairwise Clinical Conflict Detection
           │
           ├──► ANSWER   ──► Grounded Qwen2.5-7B-Instruct Generation + Citations + Claim Intelligence
           ├──► CONFLICT ──► Balanced Conflict Explanation + Opposing Sources + Claim Intelligence
           └──► ABSTAIN  ──► Explicit Abstention Reason (no LLM generation; Claim Intelligence skipped)
```

### Legacy Baseline & Research Contribution

- **Baseline Retrieval & Gate (preserved)**: Hybrid BM25 + MedCPT FAISS retrieval, RRF fusion (`retrieval/hybrid_rrf.py`), MedCPT cross-encoder reranking (`reranking/reranker.py`), and the legacy binary evidence threshold (`evidence/verification.py`, `score >= 5.0` with `min_evidence = 2`).
- **Tri-State Evidence Gate (`evidence/tri_state_gate.py`)**: Replaces blind binary acceptance/abstention with three explicit routing outcomes:
  - **`ANSWER`**: Sufficient relevant, non-retracted, validity-weighted evidence meets the query's risk-tier quorum.
  - **`CONFLICT`**: High-validity, comparable studies show opposing clinical directions; Qwen is instructed to present both sides neutrally rather than synthesizing an artificial consensus.
  - **`ABSTAIN`**: Insufficient quorum, sub-threshold cumulative validity, or retracted/flagged sources; prevents LLM answer generation.
- **Risk Classification (`evidence/risk_classifier.py`)**: Rule-based stratification into `LOW`, `MEDIUM`, and `HIGH` risk tiers, each with configurable score, quorum, individual validity, and cumulative validity thresholds in `DEFAULT_RISK_THRESHOLDS` (uncalibrated prototype defaults).
- **Metadata & Retraction Handling (`evidence/metadata_extractor.py`, `enrich_pubmed_metadata.py`)**: Uses an optional offline/NCBI-eSummary metadata cache (`data/pubmed_corpus/pubmed_metadata_cache.json`) with regex fallback for study type, publication year, retraction markers, and editorial expressions of concern. Quarantined papers receive zero validity weight. Unknown publication years remain explicitly unverified (`is_year_verified=False`) with a conservative recency weight (`0.50`).

---

## 3. Claim Intelligence (Experimental)

Claim Intelligence (`evidence/claim_extractor.py`, `evidence/claim_comparator.py`, `evidence/claim_intelligence.py`) is an **experimental supplement** that runs sequentially on up to 3 top verified papers when the gate returns `ANSWER` or `CONFLICT` (and is skipped on `ABSTAIN`):

1. **Sequential Structured Extraction**: Local `Qwen2.5-7B-Instruct` extracts structured JSON claims (`intervention`, `comparator`, `population`, `outcome`, `effect_direction`, `effect_measure`, `confidence_interval`, `p_value`, `study_design`, `sample_size`, `timepoint`, `supporting_text`) with `null` for unreported fields and partial JSON recovery on truncated completions.
2. **Conservative Cross-Paper Comparison**: Compares claim pairs across **different PMIDs only**, checking intervention, comparator, outcome, explicit dose, population modifiers/overlap, follow-up timepoint, and effect-measure scale (`OR`, `HR`, `RR`, `IRR`, etc.) to classify pairs as `CONSISTENT`, `CONFLICTING` (`POTENTIAL_CONTRADICTION` / `DISCORDANT_FINDINGS`), `INCOMPARABLE`, or `INSUFFICIENT_CONTEXT`.
3. **Fault Tolerance**: Extraction timeouts or failures surface as `partial` or `failed` status in `claim_analysis` without altering the primary evidence-gate decision or breaking `/query`.

---

## 4. Standalone Evidence Toolkit (`medisphere-evidence`) & Application Integration

The core risk-aware tri-state evidence verification engine is now packaged as an **independently installable, zero-dependency Python library** in [`medisphere-evidence/`](medisphere-evidence/):

- **Install standalone**: `pip install -e ./medisphere-evidence` (requires Python >= 3.10 standard library only for the core gate; optional `[llm]` extra adds `requests` for HTTP claim extraction).
- **Retriever & LLM independent**: Accepts generic `EvidenceItem` objects (`source_id`, `title`, `text`, `score`, `score_scale`, `metadata`) from BM25, FAISS, dense vector DBs, or APIs with configurable score normalization (`cross_encoder_logit`, `cosine_similarity`, `bm25`, `normalized`, or custom `ScoreNormalizer`) and first-class provenance/uncertainty reporting (`ReasonCode`, `UncertaintyInfo`, `DecisionTraceStep`). No FastAPI, PyTorch, FAISS, BM25, Qwen, or llama.cpp required.
- **Compatibility wrappers in `evidence/`**: Modules under `evidence/` act as thin compatibility facades delegating to `medisphere_evidence` with zero duplicated decision logic. Host-specific LLM configuration (`LLAMA_SERVER_URL` from `generation/llm.py`) remains isolated inside the `evidence/claim_extractor.py` compatibility wrapper.
- **Application modules**: `pipeline.py` couples retrieval (`retrieval/`), reranking (`reranking/`), verification (`evidence/`), generation (`generation/`), and citations (`citations/`). `backend/main.py` depends on `pipeline.MediRAGPipeline` and `patient_data/patient_repository.py` (which returns `[]` / `None` safely when `patients.db` is absent). `backend/app.py` requires the local corpus, BM25 pickle, FAISS index, and MedCPT weights at startup.

---

## 5. Repository Structure

```text
MEDISPHERE-Research/
├── app/                     # Next.js App Router pages (/, /workspace, /evidence, /patients, /about)
├── backend/                 # FastAPI application (app.py, main.py)
├── citations/               # Deterministic PubMed citation builder
├── components/              # Shared UI primitives
├── database/                # Database package placeholder
├── evaluation/              # Reproducible synthetic evaluation runner (delegates to medisphere_evidence.evaluation)
├── evidence/                # Thin compatibility wrappers preserving app imports & signatures
├── experiments/             # Threshold calibration scripts and recorded experiment outputs
├── generation/              # Local Qwen2.5-7B-Instruct client for llama.cpp server
├── lib/                     # Frontend utility helpers
├── medisphere-evidence/     # Standalone installable evidence-verification toolkit (zero core deps)
│   ├── pyproject.toml
│   ├── src/medisphere_evidence/
│   ├── tests/
│   ├── examples/
│   └── docs/
├── paper/                   # Manuscript sources and compiled research paper artifacts
├── patient_data/            # patient_repository.py (no patients.db included)
├── preprocess/              # Benchmark dataset splitting helper
├── public/                  # Static icons and placeholder assets
├── reranking/               # MedCPT cross-encoder reranking
├── retrieval/               # BM25, MedCPT dense retrieval, RRF, and loaders
├── src/                     # Frontend workspace UI, API client, types, and synthetic demo fixtures
├── tests/                   # Unit, regression, API, and frontend Claim Intelligence tests
├── config.py                # Model IDs, retrieval counts, and artifact paths
├── enrich_pubmed_metadata.py# Offline/NCBI eSummary metadata cache enrichment CLI
├── pipeline.py              # Central MediRAGPipeline orchestration
├── requirements.txt         # Python dependencies
├── package.json             # Frontend dependencies
└── .env.example             # Environment variable placeholders
```

---

## 6. Datasets & Models (Not Included in Repository)

Large datasets, generated indexes, and model weights are excluded from Git tracking and must be obtained legitimately from their upstream sources:

1. **Biomedical Literature Corpus (PubMed Abstracts)**:
   - Obtained via NCBI E-utilities (`build_pubmed_corpus.py`, `fetch_additional_pubmed.py` — requires your own free NCBI E-utilities API key supplied interactively at runtime) subject to [NCBI Terms and Policies](https://www.ncbi.nlm.nih.gov/home/about/policies/).
   - Expected local path: `data/pubmed_corpus/pubmed_abstracts_final.json` (plus optional metadata cache generated by `enrich_pubmed_metadata.py`).
2. **Optional Evaluation Benchmarks (PubMedQA / BioASQ)**:
   - Obtain directly from their official project distributions ([PubMedQA](https://pubmedqa.github.io/), [BioASQ](https://www.bioasq.org/)) under their respective licenses before running `pubmedqa_eval.py` or `preprocess/split_dataset.py`.
3. **Retrieval & Reranking Models** (downloaded automatically by `transformers` or cached locally from Hugging Face):
   - `ncbi/MedCPT-Query-Encoder`
   - `ncbi/MedCPT-Article-Encoder`
   - `ncbi/MedCPT-Cross-Encoder`
   - Build local BM25 (`artifacts/bm25_index.pkl`) and FAISS (`artifacts/faiss_index.bin`, via `build_faiss_index.py`) indexes before launching `backend/app.py`.
4. **Local LLM Inference (`llama.cpp` + `Qwen2.5-7B-Instruct`)**:
   - Download a GGUF quantization of `Qwen/Qwen2.5-7B-Instruct` suitable for your hardware (tested around ~6 GB GPU VRAM) and serve an OpenAI-compatible chat endpoint via `llama-server` on `http://127.0.0.1:8080`.

---

## 7. Installation & Configuration

### Python Environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Frontend Environment

```powershell
npm install
# or, if using a clean pnpm workspace without package-lock.json:
# pnpm install
```

### Environment Variables

Copy `.env.example` to `.env.local` and adjust if your backend runs on a non-default port:

```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

---

## 8. Running the Application

Running the full interactive system requires three local processes:

1. **Local `llama.cpp` Server** (`http://127.0.0.1:8080`, configured in `generation/llm.py`):
   ```powershell
   llama-server -m <path-to-qwen2.5-7b-instruct.gguf> --host 127.0.0.1 --port 8080 -ngl <gpu-layers>
   ```
2. **FastAPI Backend** (`http://127.0.0.1:8000`, requires `data/pubmed_corpus/pubmed_abstracts_final.json` and `artifacts/`):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
   ```
3. **Next.js Frontend** (`http://localhost:3000`):
   ```powershell
   npm run dev
   ```

Key API endpoints:
- `GET /health` — Backend health check
- `GET /gate-info` — Tri-state evidence gate configuration summary
- `POST /query` — Run retrieval, tri-state gate, grounded/conflict/abstain response, and Claim Intelligence
- `GET /patients`, `GET /patients/{patient_id}` — Optional patient context lookup (returns `[]` when no `patients.db` is present)

---

## 9. Running Tests & Evaluation

The unit, regression, API, and frontend component tests run **without** requiring the corpus, FAISS/BM25 indexes, GPU, or a live `llama.cpp` server (using synthetic fixtures and mocked extraction):

```powershell
# Standalone toolkit unit & integration tests (can run in an isolated venv with zero ML deps)
python -m unittest discover -s medisphere-evidence\tests -v

# Backend & Evidence Gate test suite
.\.venv\Scripts\python.exe -m pytest tests -v

# Synthetic evaluation framework
.\.venv\Scripts\python.exe evaluation\eval_framework.py

# Frontend TypeScript check, Claim Intelligence render test, and production build
npx tsc --noEmit
node --test tests\test_claim_panel_render.mjs
npm run build
```

---

## 10. Known Limitations

- **Not clinically validated**: All thresholds (`DEFAULT_RISK_THRESHOLDS`), risk-classifier patterns, and validity weights are uncalibrated prototype defaults. Automated tests verify software behavior on synthetic or mocked inputs, not clinical accuracy.
- **Incomplete retraction coverage**: NCBI eSummary `pubtype` covers confirmed retractions only when online enrichment has been run; full PubMed XML `CommentsCorrections` parsing and Retraction Watch synchronization are not implemented.
- **Heuristic metadata & lexical comparison**: Fallback study-type detection, rule-based risk classification, and string-normalized claim comparison are conservative heuristics and may misclassify complex phrasing or treat synonymous clinical endpoints as `INCOMPARABLE`.
- **Sequential LLM latency**: Claim extraction performs up to 3 sequential calls to local Qwen (`max_tokens=850`, `timeout=90` per document) to stay within ~6 GB VRAM limits, adding noticeable end-to-end query latency.
- **No production authentication or EHR security**: The prototype has no authentication, RBAC, audit logging, or clinical deployment controls.

---

## 11. License

See [LICENSE](LICENSE). Upstream datasets, MedCPT models, and Qwen2.5 weights remain governed by their respective licenses.
