# Troubleshooting Guide (`medisphere-evidence`)

## 1. HIGH-Risk Query Returns `ABSTAIN` Even With Strong Documents
- **Cause:** By default, `GateConfig.require_calibrated_contract_for_high_risk=True` rejects uncalibrated scores (`cosine_similarity`, `bm25`, `normalized`, `cross_encoder_logit`) for `HIGH`-risk clinical queries.
- **Resolution:** Either supply a structurally validated `ScoreContract(..., is_calibrated=True, allows_high_risk=True, calibration_provenance=...)` after calibrating your retriever scores, or for research testing opt out explicitly via `GateConfig(allow_uncalibrated_high_risk=True)`.

## 2. `ModuleNotFoundError` for `torch`, `transformers`, `faiss`, or `rank_bm25`
- **Cause:** Core `medisphere-evidence` installs zero third-party packages. Heavy ML backends are optional extras and imported lazily.
- **Resolution:** Use built-in pure-Python `BM25Retriever(backend="pure_python")`, `DenseRetriever` (`TfidfDenseEncoder`), and `LexicalOverlapReranker` for lightweight execution, or install extras:
  - `pip install "medisphere-evidence[bm25]"`
  - `pip install "medisphere-evidence[dense,rerank]"`

## 3. `ScoreScale` / Out-of-Domain Rejection (`INVALID_SCORE` / `OUT_OF_DOMAIN_SCORE`)
- **Cause:** Non-finite (`NaN`, `Inf`), Boolean (`True`/`False`), `None`, or out-of-range scores (`cosine_similarity` outside `[-1, 1]`) fail closed and are quarantined cleanly.
- **Resolution:** Ensure `EvidenceItem.score_scale` and `GateConfig.score_normalization.scale` match your retriever's actual score distribution (e.g., `bm25`, `cosine_similarity`, `cross_encoder_logit`, `normalized`).

## 4. Running Examples Without Editable Source Checkout
- Install the package cleanly (`pip install ./medisphere-evidence` or wheel `.whl`) so scripts import `medisphere_evidence` directly without needing custom `PYTHONPATH`.
- On Windows offline/no-internet environments, `pip install --no-build-isolation --no-deps ./medisphere-evidence` installs the pure-Python core immediately.

## 5. Offline `MedCPTEncoder` / Missing `ncbi/MedCPT-Article-Encoder` Cache
- **Cause:** `MedCPTEncoder` loads two distinct HuggingFace repositories lazily: `ncbi/MedCPT-Query-Encoder` (queries) and `ncbi/MedCPT-Article-Encoder` (documents). If `ncbi/MedCPT-Article-Encoder` is not already present in the local HuggingFace cache (for example, in an offline environment where only `MedCPT-Query-Encoder` and `MedCPT-Cross-Encoder` are cached), calling `encode_documents(...)` raises `OSError`.
- **Supported Offline Alternatives:**
  - Pure-Python zero-dependency dense baseline: `DenseRetriever(corpus, encoder=TfidfDenseEncoder())`.
  - Precomputed corpus embeddings or prebuilt FAISS index: `DenseRetriever(corpus, encoder=MedCPTEncoder(), faiss_index=index)` (uses only cached `MedCPT-Query-Encoder` at query time) or `DenseRetriever(corpus, embeddings=precomputed_vectors, encoder=custom_or_query_encoder)`.
  - Pure-Python or `rank_bm25` sparse retrieval paired with cached `CrossEncoderReranker()` (`ncbi/MedCPT-Cross-Encoder`) or `LexicalOverlapReranker()`.
  - Custom `CallableTextEncoder` wrapping any locally available embedding model or service.
