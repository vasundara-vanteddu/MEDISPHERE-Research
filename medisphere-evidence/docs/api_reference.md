# API and Configuration Reference (`medisphere_evidence`)

## 1. Ingestion (`medisphere_evidence.ingestion`)

| Symbol | Purpose |
| --- | --- |
| `clean_text(text)` | Normalizes newlines and collapses redundant whitespace. |
| `BiomedicalDocument` | Normalized document dataclass (`doc_id`, `pmid`, `title`, `abstract`, `text`, `metadata`, `to_evidence_item()`). |
| `normalize_document(raw)` | Coerces PubMed dicts, generic dicts (`text`/`content`/`passage`), PubMedQA records (`QUESTION`/`CONTEXTS`/`MESHES`/`YEAR`), `EvidenceItem`, or `BiomedicalDocument`. |
| `preprocess_corpus(records, ...)` | Filters invalid records and deduplicates by `doc_id`. |
| `chunk_document(doc, max_words=250, overlap_words=40)` | Deterministic word-window chunking preserving parent metadata. |
| `load_documents_json(path)` / `load_documents_jsonl(path)` | Path-agnostic corpus loaders. |

## 2. Retrieval (`medisphere_evidence.retrieval`)

| Symbol | Purpose |
| --- | --- |
| `BM25Retriever` | Pure-Python Okapi BM25 (`backend="pure_python"`) with optional lazy `rank_bm25` support and JSON `save()`/`load()`. Emits `score_scale="bm25"`. Filters non-positive scores by default (`include_non_positive=False`). |
| `DenseRetriever` | Cosine/inner-product retrieval over `TfidfDenseEncoder` (zero-dep), `MedCPTEncoder` (lazy `torch`/`transformers`; requires cached `ncbi/MedCPT-Query-Encoder` and `ncbi/MedCPT-Article-Encoder` when offline unless using precomputed `embeddings` or `faiss_index`), custom `CallableTextEncoder`, precomputed embeddings, or optional FAISS index. Emits `score_scale="cosine_similarity"`. |
| `reciprocal_rank_fusion(rank_lists, k=60, weights=None)` | Multi-list RRF score aggregation with deterministic tie breaking. |
| `HybridRetriever` | Combines any `sparse_retriever` and `dense_retriever` via RRF (`score_scale="normalized"`). |
| `RetrievedDocument` | Shared candidate container with `.to_evidence_item()` and `.to_dict()`. |

## 3. Reranking (`medisphere_evidence.reranking`)

| Symbol | Purpose |
| --- | --- |
| `CrossEncoderReranker` / `MedCPTReranker` | Lazy-loaded HuggingFace sequence-classification reranker (default `"ncbi/MedCPT-Cross-Encoder"`, configurable model/device/max_length/injected tokenizer & model). Emits `score_scale="cross_encoder_logit"`. |
| `LexicalOverlapReranker` | Zero-dependency deterministic fallback reranker emitting `score_scale="normalized"`. |
| `CallableReranker` | Wraps any `score_fn(query, doc_text) -> float` with declared `score_scale`. |

## 4. Evidence Verification & Gate (`medisphere_evidence.gate`, `config`, `risk`, `applicability`, `validation`, `conflict`)

- `TriStateEvidenceGate(risk_thresholds=..., risk_classifier=..., metadata_extractor=..., conflict_detector=..., config=GateConfig(...), metadata_validator=..., score_normalizer=..., custom_score_fn=...)`
- `GateDecision`: `ANSWER`, `CONFLICT`, `ABSTAIN`
- `RiskLevel`: `LOW`, `MEDIUM`, `HIGH`
- `ScoreScale`: `cross_encoder_logit`, `cosine_similarity`, `bm25`, `normalized`, `raw_uncalibrated`, `custom` (`ScoreScale.CUSTOM`)
- `ScoreValidationStatus`: `OK`, `NONFINITE`, `OUT_OF_DOMAIN`, `INVALID_INPUT`, `INVALID_NORMALIZED_OUTPUT`, `UNKNOWN_SCALE`, `INVALID_SCORE_CONTRACT`
- `EligibilityStatus`: `RETRIEVED`, `INVALID`, `QUARANTINED`, `VALID_BUT_INELIGIBLE`, `ELIGIBLE`, `QUORUM_ELIGIBLE`
- `ApplicabilityEnforcementMode`: `configurable`, `high_risk_only`, `disabled`
- `GateConfig` key fields:
  - `score_normalization: ScoreNormalizationConfig`
  - `validity: ValidityConfig` (propagated automatically to default `MetadataExtractor`)
  - `score_contract: Optional[ScoreContract]`
  - `require_calibrated_contract_for_high_risk: bool = True`
  - `allow_uncalibrated_high_risk: bool = False`
  - `applicability_policy: ApplicabilityPolicyConfig` (uses `mode: ApplicabilityEnforcementMode = ApplicabilityEnforcementMode.CONFIGURABLE`)
  - `quarantine_expression_of_concern: bool = True`

## 5. End-to-End Pipeline (`medisphere_evidence.pipeline`)

- `BiomedicalRAGPipeline.from_corpus(documents, use_bm25=True, use_dense=True, dense_encoder=..., reranker=..., gate=..., gate_config=..., generator=..., config=PipelineConfig(...))`
- `BiomedicalRAGPipeline.run(query, candidate_k=..., top_k=...) -> PipelineResult`
- `build_citations(verified_docs)`

## 6. Protocol Interfaces (`medisphere_evidence.interfaces`)

Implement any custom component without subclassing:
- `Retriever.retrieve(query, top_k=10)`
- `TextEncoder.encode_queries(queries)` / `.encode_documents(documents)`
- `Reranker.rerank(query, candidates, top_k=5)`
- `AnswerGenerator.generate(query, evidence, gate_result)`
- `ScoreNormalizer.normalize(raw_score, item=None)`
- `RiskClassifier.classify(query)`
- `MetadataValidator.extract(doc)`
- `ConflictDetector.detect_conflicts(verified_docs)`
- `ClaimLLMClient.complete(...)`
