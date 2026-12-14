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
├── app/                     # Next.js App Router pages (/, /workspace, /evidence, /patients, /evaluation, /about)
├── backend/                 # FastAPI application (app.py, main.py, retrieval_adapter.py, evaluation_service.py, telemetry.py)
├── citations/               # Deterministic PubMed citation builder
├── components/              # Shared UI primitives
├── database/                # Database package placeholder
├── demo/                    # Lightweight synthetic corpus & CPU-only DEMO pipeline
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
├── patient_data/            # patient_repository.py & seed_synthetic_patients.py (no patients.db tracked)
├── preprocess/              # Benchmark dataset splitting helper
├── public/                  # Static icons and placeholder assets
├── reranking/               # MedCPT cross-encoder reranking compatibility wrapper
├── retrieval/               # BM25, MedCPT dense retrieval, RRF, and loaders
├── scripts/                 # Cross-platform utility scripts (start_demo.py)
├── src/                     # Frontend workspace UI, evidence library, evaluation dashboard, API client, and types
├── tests/                   # Unit, regression, DEMO, backend integration, and frontend component tests
├── config.py                # Model IDs, runtime mode resolution, retrieval counts, and artifact paths
├── enrich_pubmed_metadata.py# Offline/NCBI eSummary metadata cache enrichment CLI
├── pipeline.py              # Central MediRAGPipeline orchestration (FULL mode)
├── requirements-demo.txt    # Lightweight CPU-only dependencies for DEMO mode & tests
├── requirements.txt         # Full ML + backend dependencies (including PyTorch, Transformers, FAISS)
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

## 7. Quick-Start Guide for Teammates (Clean Clone)

### 7.1 Prerequisites

- **Python** >= 3.10 (3.11 recommended)
- **Node.js** >= 20 and **pnpm** (recommended, matches `pnpm-lock.yaml`) or **npm**
- Git

### 7.2 Installation

Create a virtual environment and install either the lightweight **DEMO** dependencies (fast, CPU-only, works on Windows/macOS/Linux without CUDA or ML downloads) or the **FULL** ML stack:

```powershell
# Python environment
python -m venv .venv
.\.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate

# Lightweight DEMO mode + toolkit + test suite (recommended for clean clones)
pip install -r requirements-demo.txt

# OR Full ML stack (CUDA PyTorch + Transformers + FAISS + MedCPT)
# pip install -r requirements.txt
```

Install frontend packages:

```powershell
pnpm install --frozen-lockfile
# or with npm if pnpm is not installed:
# npm install
```

### 7.3 Environment Configuration

Copy `.env.example` to `.env.local` in the repository root and keep the safe `demo` defaults unless running `full` mode:

```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
MEDISPHERE_MODE=demo
MEDISPHERE_SEED_DEMO_PATIENTS=true
MEDISPHERE_ENABLE_LLM=false
```

### 7.4 One-Command DEMO Startup (Cross-Platform)

A lightweight stdlib launcher starts both the FastAPI backend (`MEDISPHERE_MODE=demo`) and the Next.js dev frontend cleanly:

```powershell
# Preflight check only
.\.venv\Scripts\python.exe scripts/start_demo.py --check

# Launch backend (:8000) + frontend (:3000)
.\.venv\Scripts\python.exe scripts/start_demo.py
```

Open `http://127.0.0.1:3000` (or `http://localhost:3000`) and explore `/workspace`, `/evidence`, `/patients`, `/evaluation`, and `/about`.

### 7.5 Manual Backend & Frontend Startup

#### Backend (`FastAPI`, port `8000`)

```powershell
# DEMO mode (default on clean clone)
$env:MEDISPHERE_MODE="demo"       # bash/zsh: export MEDISPHERE_MODE=demo
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

# FULL mode (requires local corpus, BM25/FAISS indexes, MedCPT weights & llama.cpp server)
$env:MEDISPHERE_MODE="full"
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

#### Frontend (`Next.js`, port `3000`)

```powershell
pnpm dev
# Or production build & serve:
pnpm run build
pnpm start
```

### 7.6 Understanding `DEMO` Mode vs. `FULL` Mode

- **`DEMO` mode (`MEDISPHERE_MODE=demo`)**:
  - Uses only the included synthetic corpus at `demo/synthetic_biomedical_corpus.json` (`9` synthetic records) and deterministically seeds 3 synthetic patients (`MRG-1042`, `MRG-2087`, `MRG-3119`) into SQLite (`patient_data/patients.db`, gitignored) when `MEDISPHERE_SEED_DEMO_PATIENTS=true`.
  - Runs pure-Python `BM25Retriever`, `TfidfDenseEncoder`, `DenseRetriever`, `HybridRetriever` (RRF), `LexicalOverlapReranker`, and the `TriStateEvidenceGate` from `medisphere-evidence` — no PubMed corpus, FAISS, PyTorch, MedCPT, or `llama.cpp` required.
  - Supports in-memory biomedical document ingestion (`POST /ingest` on `/evidence`), live retrieval telemetry & reason codes on `/workspace`, synthetic benchmark inspection/execution on `/evaluation`, and demo presets:
    - `ANSWER`: `SGLT2 inhibitors empagliflozin adult heart failure`
    - `CONFLICT`: `colchicine therapy adult chronic coronary disease`
    - `ABSTAIN`: `Emergency vasopressor dosing protocol acute cardiogenic shock`
- **`FULL` mode (`MEDISPHERE_MODE=full`)**:
  - Requires `data/pubmed_corpus/pubmed_abstracts_final.json`, `artifacts/bm25_index.pkl`, `artifacts/faiss_index.bin`, Hugging Face `ncbi/MedCPT-*` weights (`torch` + `transformers` + `faiss`), and a running `llama-server` (`Qwen2.5-7B-Instruct` GGUF at `http://127.0.0.1:8080`).
  - If any required artifact is missing, `backend/app.py` fails fast with `FileNotFoundError` listing the exact missing paths and recommending `MEDISPHERE_MODE=demo`.

### 7.7 API Endpoints

- `GET /health` — Backend readiness status
- `GET /gate-info` — Tri-state gate configuration, risk levels, and active `runtime` (`mode`, `total_indexed`, `corpus_source`)
- `POST /query` — Run retrieval, tri-state gate (`ANSWER` / `CONFLICT` / `ABSTAIN`), citations, Claim Intelligence, and retrieval/eligibility telemetry
- `GET /evidence` — Search/filter indexed corpus (`q`, `method`, `applicability`, `include_retracted`)
- `POST /ingest` — Validate, optionally chunk, and index biomedical documents in memory for the current session
- `GET /evaluation` — Inspect synthetic benchmarks, pooled human relevance assessments (`Batch 5`), and recorded pilot experiments
- `POST /evaluation/run` — Run `synthetic_benchmark` or `synthetic_retrieval` safely on demand
- `GET /patients`, `GET /patients/{patient_id}` — Lookup synthetic patient context (returns `[]` / `404` safely if no DB exists)

### 7.8 Troubleshooting

- **CUDA `torch` error on `pip install -r requirements.txt`**: On CPU-only/macOS machines or for DEMO work, install `pip install -r requirements-demo.txt` instead (or install PyTorch from the matching `--extra-index-url`).
- **Missing `patients.db`**: In `DEMO` mode with `MEDISPHERE_SEED_DEMO_PATIENTS=true`, the DB seeds automatically on startup; you can also run `python -m patient_data.seed_synthetic_patients`.
- **Frontend cannot reach backend (`127.0.0.1:8000`)**: Confirm `NEXT_PUBLIC_API_URL` in `.env.local` matches the backend host/port (note Next.js bakes `NEXT_PUBLIC_*` at `next build` time for production `next start`) and that port `8000` is free.
- **Standalone toolkit check**: Verify zero-dependency `medisphere-evidence` independence via `python -m pytest medisphere-evidence/tests -q`.

> **Synthetic-Data & Non-Clinical Research Disclaimer**: Both `DEMO` mode corpus records/patients and `Evaluation` synthetic benchmarks are artificial research fixtures. MEDISPHERE is an experimental B.Tech/research prototype and must **never** be used for medical diagnosis, treatment, or clinical decision-making.

---

## 8. Running Tests & Evaluation

The unit, regression, DEMO, API, and frontend component tests run **without** requiring the PubMed corpus, FAISS/BM25 indexes, GPU, or a live `llama.cpp` server (using synthetic fixtures and mocked extraction):

```powershell
# Standalone toolkit unit & integration tests (zero-dependency core)
.\.venv\Scripts\python.exe -m pytest medisphere-evidence/tests -q

# Backend, DEMO mode, & Stage 3 integration test suite
.\.venv\Scripts\python.exe -m pytest tests -q

# Synthetic evaluation framework
.\.venv\Scripts\python.exe evaluation/eval_framework.py

# Frontend component tests, TypeScript check, and production build
node --test tests/test_claim_panel_render.mjs
pnpm exec tsc --noEmit
pnpm run build
```

---

## 9. Known Limitations

- **Not clinically validated**: All thresholds (`DEFAULT_RISK_THRESHOLDS`), risk-classifier patterns, and validity weights are uncalibrated prototype defaults. Automated tests verify software behavior on synthetic or mocked inputs, not clinical accuracy.
- **Incomplete retraction coverage**: NCBI eSummary `pubtype` covers confirmed retractions only when online enrichment has been run; full PubMed XML `CommentsCorrections` parsing and Retraction Watch synchronization are not implemented.
- **Heuristic metadata & lexical comparison**: Fallback study-type detection, rule-based risk classification, and string-normalized claim comparison are conservative heuristics and may misclassify complex phrasing or treat synonymous clinical endpoints as `INCOMPARABLE`.
- **Sequential LLM latency**: Claim extraction performs up to 3 sequential calls to local Qwen (`max_tokens=850`, `timeout=90` per document) to stay within ~6 GB VRAM limits, adding noticeable end-to-end query latency.
- **No production authentication or EHR security**: The prototype has no authentication, RBAC, audit logging, or clinical deployment controls.

---

## 10. License

See [LICENSE](LICENSE). Upstream datasets, MedCPT models, and Qwen2.5 weights remain governed by their respective licenses.
