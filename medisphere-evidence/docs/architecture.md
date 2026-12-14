# medisphere-evidence Architecture

## Package Layout

- `ingestion.py` — `BiomedicalDocument`, `clean_text`, `normalize_document`, `preprocess_corpus`, `chunk_document`, JSON/JSONL loaders
- `retrieval/` — `BM25Retriever` (`PureOkapiBM25` + lazy `rank_bm25`), `DenseRetriever` (`TfidfDenseEncoder` + lazy `MedCPTEncoder` / FAISS), `reciprocal_rank_fusion`, `HybridRetriever`
- `reranking/` — `CrossEncoderReranker` / `MedCPTReranker` (lazy `torch`/`transformers`), `LexicalOverlapReranker`, `CallableReranker`
- `pipeline.py` — `BiomedicalRAGPipeline`, `PipelineConfig`, `PipelineResult`, `build_citations`
- `schemas.py` — `EvidenceItem`, `UncertaintyInfo`, `DecisionTraceStep`, `EvaluatedEvidence`
- `config.py` — `ScoreScale`, `ScoreScaleSemantics` (`BUILTIN_SCORE_SCALE_SEMANTICS`), `CalibrationProvenance`, `ScoreContract`, `NormalizedScore`, `ScoreNormalizationConfig`, `RiskThresholds`, `ValidityConfig`, `GateConfig`
- `reason_codes.py` — Machine-readable `ReasonCode` enums and descriptions (including `UNKNOWN_SCORE_SCALE`, `INVALID_SCORE_CONTRACT`, `MISSING_CALIBRATION_CONTRACT`, `HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED`, `VALIDATED_CALIBRATION_CONTRACT_ACCEPTED`)
- `interfaces.py` — Dependency-injection Protocols (`Retriever`, `TextEncoder`, `Reranker`, `AnswerGenerator`, `ScoreNormalizer`, `RiskClassifier`, `MetadataValidator`, `ConflictDetector`, `ClaimLLMClient`)
- `risk.py` — Rule-based query risk tiering (`HIGH`, `MEDIUM`, `LOW`)
- `applicability.py` — Human clinical vs preclinical vs in vitro applicability classifier
- `validation.py` — Bibliographic metadata priority (cache -> user metadata -> heuristic fallback), recency decay, retraction/EoC zeroing
- `conflict.py` — Heuristic PICO comparability & polarity contradiction detector
- `gate.py` — `TriStateEvidenceGate`, `legacy_verify_evidence`, `shadow_mode_comparison`
- `evaluation/` — Dataset-agnostic metrics (`compute_gate_metrics`, `evaluate_retrieval_metrics`, `recall_at_k`, `precision_at_k`, `reciprocal_rank`, `ndcg_at_k`, `compute_risk_coverage_curve`, `compute_ece`), threshold sweeps, ablations, and `benchmark.py`
- `experimental/` — Optional dependency-injected LLM claim extraction & conservative PICO comparison

## Score Semantics & Risk-Aware Calibration Policy (Phase 2)

1. **Taxonomy of Score Handling:**
   - **Recognized uncalibrated ranking scores** (`cross_encoder_logit`, `cosine_similarity`, `bm25`, `normalized`): Have explicit `ScoreScaleSemantics` (`is_calibrated_by_default=False`, `allows_high_risk_by_default=False`). Support `ANSWER` at `LOW`/`MEDIUM` risk (with `UNCALIBRATED_SCORE_SCALE` uncertainty) and conflict evaluation, while out-of-domain inputs (cosine outside `[-1, 1]`, normalized outside declared `[min_raw_score, max_raw_score]`) are rejected as `OUT_OF_DOMAIN` rather than clamped.
   - **Raw scores with unknown semantics** (`raw_uncalibrated`, unknown/empty/malformed scale strings): Have `normalization_applicable=False` without an explicit normalizer or contract; never normalized via arbitrary sigmoid/passthrough, quarantined (`UNKNOWN_SCORE_SCALE`), and cannot manufacture `HIGH`-risk `ANSWER` or `CONFLICT`.
   - **Invalid numeric scores** (`NaN`, `±Inf`, Boolean, `None`, malformed strings, out-of-domain values, normalizer exceptions/invalid outputs): Always quarantined with `0.0` effective normalized relevance and strict `allow_nan=False` JSON safety.
   - **Genuine conflicts between independently eligible evidence**: Opposing high-validity evidence on recognized scales continues to trigger `CONFLICT` rather than hiding disagreements behind missing calibration.
2. **Contract vs. Calibration Semantics:** Normalization (`NormalizedScore.normalized_score` in `[0, 1]`) is separated from probabilistic calibration. Custom calibrated `ScoreContract` instances require a callable `normalizer` (no fallback transforms are ever substituted) and `CalibrationProvenance` (`ScoreContract.is_empirically_verified_by_toolkit` always remains `False`). Bare `is_calibrated_probability=True` flags from custom normalizers are rejected without a matching contract.
3. **Authorization & Metadata Reporting:** By default (`GateConfig.require_calibrated_contract_for_high_risk=True`), `HIGH`-risk `ANSWER` fails closed to `ABSTAIN` unless every verified source is backed by a valid calibrated `ScoreContract` permitting `HIGH` risk (unless opted out via `allow_uncalibrated_high_risk=True` or `legacy_compatibility_mode=True`). `UncertaintyInfo` separates `configured_contract_id` / `configured_contract_scale` from `calibrated_contract_id` / `calibration_provenance` / `calibrated_sources`, reporting applied metadata only when a contract matched, validated, and transformed eligible evidence. `GateConfig` currently supports a single gate-wide `ScoreContract` rather than independent per-item contracts.

## Evaluation & Calibration Reliability (Phase 3)

1. **Strict Input & Denominator Integrity (`evaluation/metrics.py`):** `compute_classification_metrics` and `compute_gate_metrics` enforce explicit label sets when provided, return `None` for undefined denominators, separate `unsupported_answer_rate` ($P(\hat{y}=\text{ANSWER}\mid y=\text{ABSTAIN})$), `conflict_masked_as_answer_rate` ($P(\hat{y}=\text{ANSWER}\mid y=\text{CONFLICT})$), and `unnecessary_abstention_rate` ($P(\hat{y}=\text{ABSTAIN}\mid y=\text{ANSWER})$), and report specificity, balanced accuracy, macro-F1 (averaged over defined classes), and two-sided Wilson score confidence intervals (`wilson_confidence_interval`, validating finite non-Boolean `z > 0` before `total == 0` checks and deriving `confidence_level = erf(z / sqrt(2))`).
2. **ECE & Risk–Coverage (`evaluation/metrics.py`, `evaluation/runner.py`):** `compute_ece` strictly validates `[0, 1]` non-Boolean finite probabilities, weighted bin-size aggregation, integer `0`/`1` outcomes, integer non-Boolean `n_bins >= 1`, returns `ece=None` (`status="empty"`) on empty data, and tracks caller-declared `probability_provenance` (`is_empirically_verified_by_toolkit=False`). `compute_risk_coverage_curve` validates finite non-Boolean confidences, separates `answer_coverage` from actionable `coverage`, and sets `selective_risk=None` at zero coverage; `compute_aurc` enforces nondecreasing `[0, 1]` coverage, valid `[0, 1]` risks, zero-coverage endpoints (`selective_risk=None` excluded from integration rather than treated as `0.0`), and averages duplicate positive coverages before trapezoidal integration. `EvidenceEvaluator.evaluate_gate_decisions` validates explicit `[0, 1]` case `confidence` consistently across `strict=True`/`False`, keeping `unbounded_validity_risk_coverage` distinct from probability-based `risk_coverage_curve` (`None` unless all evaluated cases carry explicit valid `[0, 1]` confidences).
3. **Experiment Integrity & Retraction Evaluation (`evaluation/calibration.py`, `evaluation/runner.py`, `gate.py`):** `run_threshold_sensitivity` preserves `base_config.risk_thresholds`, rejects duplicate/non-finite/invalid thresholds, and emits hyperparameter-leakage warnings unless `is_heldout_eval_set=True`. `run_ablation_study` computes detailed deterministic configuration fingerprints without memory addresses (`GateConfig`, `ScoreNormalizationConfig`, `ValidityConfig`, `ScoreContract`, built-in component settings, and metadata cache SHA-256 digests), isolates per-variant exceptions, marks custom components/callables explicitly as `identity_status="opaque"`, and excludes opaque variants from `identical_config_groups`. `evaluate_retraction_exclusion` validates collection types for `expected_quarantined` (rejecting `str`/`bytes`/`bytearray`/`Mapping`/non-iterables), validates explicit `"query"` strings, rejects duplicate document IDs within a case (`strict` vs `invalid` accounting), and reports full confusion counts (TP/FP/FN/TN, false-quarantine rate, precision, recall, specificity, actual accuracy). `shadow_compare` and `compare_legacy_vs_tristate` track all 6 legacy-to-tristate transitions including `ABSTAIN->CONFLICT` (`CONFLICT_DETECTED_FROM_ABSTAIN`). Synthetic benchmark results (`eval_framework.py`) verify software behavior only and do not constitute clinical validation or empirical proof of medical safety.

## Authoritative Phase 3 Closure Record

- **Phase Title:** Evaluation Framework, Calibration Safety, and Reliability Metrics
- **Final Status:** `CLOSED — INDEPENDENTLY VERIFIED`
- **Independent Verification Audit Verdict (Step 5):** `PASS`
- **Governance Boundaries (At Phase 3 Closure):** Phase 3 formally closed before Phase 4 began; zero Git commits or pushes were made; the original working repository (the original MediRAG-Trust repository) remained completely untouched. (Phase 4 subsequently completed under the Phase 4 Closure Record below; Phase 5 has not started.)

### Completed Milestones & Step 4 Corrections Verified
- **Core Phase 3 Scope:** ECE strict validation & bin weighting (`P1-C`), tri-state gate/classification metrics, Wilson intervals, risk-coverage & AURC, threshold-sensitivity base preservation & leakage warnings, ablation isolation & identical-config/output tracking, retraction confusion evaluation, runner schema/exclusion/tier stratification & `allow_nan=False` serialization, synthetic benchmark `CONFLICT` cases (`P1-D`), and 6-transition shadow comparison.
- **Step 4 Targeted Corrections (All Verified in Step 5):**
  1. `wilson_confidence_interval` (`evaluation/metrics.py`): Validates finite non-Boolean `z > 0` before `total == 0` and derives two-sided `confidence_level = erf(z / sqrt(2))`.
  2. `evaluate_retraction_exclusion` (`evaluation/runner.py`): Rejects string/bytes/bytearray/mapping/non-iterable `expected_quarantined`, validates explicit `"query"`, and rejects duplicate/empty/Boolean document IDs under `strict=True`/`False`.
  3. `evaluate_gate_decisions` (`evaluation/runner.py`): Integrates `[0, 1]` finite non-Boolean `confidence` checks into `strict`-aware per-case validation without fabricating missing values.
  4. `_summarize_gate_config` & `run_ablation_study` (`evaluation/calibration.py`): Expands component/config fingerprinting without memory addresses and excludes `opaque` custom components/callables from `identical_config_groups`.
  5. `compute_aurc` (`evaluation/metrics.py`): Enforces nondecreasing `[0, 1]` coverage, valid `[0, 1]` risks, and explicit zero-coverage (`selective_risk=None`) exclusion.

### Verification Suite & Frozen Baseline Hashes
- **Standalone toolkit tests** (`pytest tests -v` in `medisphere-evidence`): `75 passed, 8 xfailed, 3 warnings` (0 unexpected `XPASS`, frozen characterization test passed).
- **Host application regression suite** (`pytest tests -q` in repo root): `109 passed, 1 warning`.
- **Examples:** `quickstart_minimal.py`, `custom_interfaces.py`, and `experimental_claims_mock.py` all exited `0`.
- **Frozen SHA-256 Checksums (Unchanged; `evaluation/eval_report.json` Not Regenerated):**
  - `medisphere-evidence/tests/audit_repro/characterization_snapshot.json`: `9dfd09a4f74791e4aa3b7c4c0712f6c425142b206c81ac64565fc7576cd10a9b`
  - `medisphere-evidence/tests/audit_repro/phase1_snapshot_deltas.json`: `69096dc060150dcdd4054ce0d798a588f179daed15e830c96a54a2b1905ba880`
  - `medisphere-evidence/tests/audit_repro/phase2_snapshot_deltas.json`: `ef50fdbf6c97aebbb7a1d3ff3c0579d723bccef1f09faaeb7e9855e29cf99531`
  - `evaluation/eval_report.json`: `07b0c35a1aa0fd99e9401adcb352880f3ab3c2bff5baba1e7dc21739472b699`

### Deferred P3 Technical-Debt Observations (Non-Blocking)
These three P3 observations remain open and unfixed (non-blocking because opaque custom components are excluded from `identical_config_groups` and invalid cases remain isolated):
1. **P3-1 — Retraction omitted-query warning count:** `used_default_query_count` in `evaluate_retraction_exclusion` may increment before `docs` validation, inflating the omitted-query warning count in `strict=False` when malformed `docs` cases omit `"query"` before being excluded.
2. **P3-2 — Retraction document ID type consistency:** Document ID extraction on `docs` coerces some non-string/non-integer numeric values (such as floats) via `str(...)`, which is less strict than `expected_quarantined` member validation.
3. **P3-3 — Callable fingerprint completeness & DAG tracking:** `_summarize_callable` omits `__defaults__`, `__kwdefaults__`, and `functools.partial` args/keywords, and `_sanitize_fingerprint_value` uses cumulative `_seen` identity tracking across DAG references (labeling repeated shared non-cyclic references `"<cyclic>"`).

### Preserved Unresolved Audit Findings (8 Strict XFAILs)
Phase 3 closure does not resolve all Phase 0 audit findings. The following eight `@pytest.mark.xfail(strict=True)` tests in `medisphere-evidence/tests/audit_repro/test_audit_findings.py` remain intentionally unresolved for subsequent phases:
1. `test_p0_b_non_human_evidence_cannot_authorize_high_risk_answer` (P0-B: clinical applicability enforcement)
2. `test_p0_c_verified_papers_not_silently_skipped_from_conflict_detection` (P0-C: verified-paper vs `min_validity_for_conflict` threshold mismatch)
3. `test_p1_a_ncbi_esummary_alone_does_not_mark_retraction_verified` (P1-A: incomplete retraction verification from NCBI eSummary)
4. `test_p1_b_missing_pico_or_single_doc_does_not_emit_concordant_code` (P1-B: `CONFLICT_CONCORDANT_EVIDENCE` on single-doc / missing-PICO inputs)
5. `test_p1_b_empty_title_interventions_do_not_declare_contradiction` (P1-B2: empty-title intervention comparability weakness)
6. `test_p1_e_downgraded_risk_rationale_accurately_reflects_matched_terms` (P1-E: risk rationale after `HIGH`-to-`MEDIUM` downgrade)
7. `test_p2_1_implausible_explicit_year_rejected_as_unverified` (P2-1: implausible publication-year validation)
8. `test_p2_3_gate_config_validity_reaches_default_metadata_extractor` (P2-3: `GateConfig.validity` forwarding)

## Clinical Evidence Applicability Model (Phase 4 — CLOSED, Independently Verified)

1. **Multi-Dimensional Taxonomy (`applicability.py`):**
   - `ApplicabilityPopulation`: `HUMAN`, `ANIMAL`, `CELL_TISSUE`, `NON_CELLULAR_BIOLOGICAL`, `COMPUTATIONAL_SYNTHETIC`, `MIXED`, `UNKNOWN` (reflecting what the study actually investigates rather than background mentions).
   - `ExperimentalSetting`: `CLINICAL_INTERVENTIONAL`, `CLINICAL_OBSERVATIONAL`, `IN_VIVO_ANIMAL`, `IN_VITRO`, `EX_VIVO`, `ORGANOID`, `IN_SILICO`, `SYNTHESIS`, `MIXED`, `UNKNOWN`.
   - `HumanSubjectStatus`: `HUMAN_PARTICIPANTS` (direct recruitment/intervention/clinical cohort), `HUMAN_DERIVED_MATERIAL` (cell lines such as HeLa/HEK293, hiPSC-derived cells, ex-vivo blood/tissue, patient-derived organoids/PDX), `HUMAN_SECONDARY_DATA` (patient/EHR/MIMIC-IV records analyzed without interventional recruitment), `NO_HUMAN_SUBJECTS`, `MIXED`, `UNKNOWN`.
   - `StructuredApplicability` combines those orthogonal dimensions alongside conservative `legacy_tier` (`EvidenceApplicability`), `evidence_scope`, `source`, heuristic `uncertainty_tier` (never calibrated probability), `is_inferred`, `is_uncertain`, `matched_signals`, `conflicting_signals`, `missing_signals`, and `ruleset_version` (`applicability-v2.1-contextual`), enforcing enum/type invariants, `legacy_tier`-vs-dimension consistency unless explicitly uncertain and conflicting, and immutable tuple signal fields at construction.
2. **Context-Aware Rules & Precedence (`applicability.py`, `validation.py`, `schemas.py`):**
   - Context cleaning dampens prior/background animal mentions (`"prior mouse studies..."`), prior clinical trial background mentions (`"previous randomized trials motivated..."`), background epidemiological patient mentions (`"kills millions of patients"`), negated human-data/synthetic-dataset statements (`"no human data were collected"`, `"not a synthetic dataset"`), and generic clinical title noise (`"Clinical implications..."`) while preserving preclinical review context (`"preclinical mouse model findings"`), co-occurring animal+human/cell-line studies as `MIXED`, and human cell-line reviews as `CELL_TISSUE / SYNTHESIS`.
   - `EvidenceItem.from_dict()` and `EvidenceItem.to_legacy_doc()` normalize and recursively deep-copy nested metadata via cycle-safe `_clone_metadata_value()` so caller mutations or returned legacy documents cannot mutate `EvidenceItem.metadata`.
   - `MetadataExtractor.extract()` resolves applicability with field-level precedence (`cache_entry` -> `supplied_metadata` -> contextual title/abstract fallback), so partial caches (e.g., `publication_year` only) still preserve valid metadata/text while flagging cross-source contradictions (including `CLINICAL_HUMAN` vs `MIXED`/`COMPUTATIONAL` conflicts) conservatively into `conflicting_signals` and degrading unsafe `HUMAN`/`HUMAN_PARTICIPANTS` projections.
3. **Observational Trace, Uncertainty & Deferrals (`schemas.py`, `reason_codes.py`, `gate.py`):**
   - `UncertaintyInfo` records `non_human_evidence_sources`, `unknown_applicability_sources`, `conflicting_applicability_sources`, `human_derived_material_sources`, `human_secondary_data_sources`, and `inferred_applicability_sources`.
   - `DecisionTraceStep(stage="applicability_classification", ...)` records per-document structured applicability in strictly observational mode (`enforcement_mode="observational_only"`), leaving `verified_evidence`, `quarantined_evidence`, `mechanistic_evidence`, `cumulative_validity`, conflict detection, and `ANSWER`/`CONFLICT`/`ABSTAIN` authorization unchanged (`GateConfig.emit_applicability_reason_codes=False` by default preserves frozen characterization `reason_codes`).
   - **Explicit Phase 4 Limitations & Deferrals:** Applicability classification is strictly heuristic, is **not** clinically validated, and makes no claim of clinical reliability. Non-human evidence is **not** blocked or filtered from `TriStateEvidenceGate` decisions in Phase 4. `STUDY_TYPE_PATTERNS`, `STUDY_TYPE_ALIASES`, and `DEFAULT_STUDY_TYPE_WEIGHTS` remain unchanged (`in-vitro 0.50 vs 0.25` alignment and `ClinicalConflictDetector` applicability consolidation remain deferred). **Phase 5** (not started) will address gate-level applicability enforcement and policy (`P0-B`).

## Authoritative Phase 4 Closure Record

- **Phase Objective:** Structured, multi-dimensional biomedical evidence applicability classification separating study population, experimental setting, and human-subject status with field-level provenance and diagnostic uncertainty tracking (`observational_only`).
- **Final Status:** `CLOSED — INDEPENDENTLY VERIFIED` (pending formal closure verification audit).
- **Independent Verification Verdict (Step 7):** `PASS` (`0` P0 defects, `0` P1 defects, `0` P2 defects, `2` non-blocking P3 observations).
- **Governance Boundaries:** Applicability classification remains strictly `observational_only`; **Phase 5 enforcement and policy have NOT started**; zero Git commits or pushes have been made; branch remains `main` at commit `87dcc29` with remote `research` (`https://github.com/vasundara-vanteddu/MEDISPHERE-Research.git`); the original working repository (the original MediRAG-Trust repository) remains untouched.

### Completed Phase 4 Steps (Steps 1–7)
- **Step 1:** Read-only applicability audit identifying taxonomy gaps, context-noise pollution, cache-precedence issues, and `P0-B` baseline.
- **Step 2:** Core structured applicability model implementation (`applicability.py`), schemas/metadata/trace integration, and initial 28-scenario tests.
- **Step 3:** Independent adversarial audit identifying P1/P2 defects across mixed phrasing, partial caches, regex gaps, construction validation, and deep copying (27/40 probes passed pre-correction).
- **Step 4:** Consolidated correction pass adding `applicability-v2.1-contextual` rules, field-level merging, `StructuredApplicability` construction validation, and `EvidenceItem.from_dict()` deep copying (all 40/40 probes resolved).
- **Step 5:** Read-only adversarial audit uncovering 1 remaining P1 mixed bench/RCT conflict bypass (`t_dir="MIXED"` + `study_type="rct"`) and 4 P2 gaps.
- **Step 6 (Targeted Micro-Corrections Verified in Step 7):**
  1. `assess_evidence_applicability` (`applicability.py`): Blocked `MIXED`/`COMPUTATIONAL` vs `CLINICAL_HUMAN` metadata overrides from leaving `HUMAN_PARTICIPANTS`.
  2. `EvidenceItem.to_legacy_doc` (`schemas.py`): Replaced shallow dict copy with recursive cycle-safe `_clone_metadata_value()` deep copy.
  3. `_CLINICAL_OBSERVATIONAL_RES` & `_infer_from_text` (`applicability.py`): Added explicit adult/prospective-human cohort phrases, animal+human-cell `MIXED` handling (`HUMAN_DERIVED_MATERIAL`), and cell-line review synthesis handling.
  4. `_BACKGROUND_TRIAL_RE` & `_NEGATED_SYNTHETIC_DATASET_RE` (`applicability.py`): Guarded prior clinical trial background mentions and negated synthetic-dataset statements.
  5. `StructuredApplicability.__post_init__` (`applicability.py`): Enforced `legacy_tier`-vs-dimension consistency unless `is_uncertain=True` and `conflicting_signals` are present.
- **Step 7:** Independent adversarial verification returned **PASS** across A–E, 40 probes, observational-only gate paired checks, and `P0-B` reproduction.

### Verification Suite & Frozen Baseline Hashes
- **Standalone toolkit tests** (`pytest tests/ -v` in `medisphere-evidence`): `90 passed, 8 xfailed, 3 warnings, 77 subtests` (0 unexpected `XPASS`).
- **Host application regression suite** (`pytest tests/ -q` in repo root): `109 passed, 1 warning`.
- **Examples:** `quickstart_minimal.py`, `custom_interfaces.py`, and `experimental_claims_mock.py` all exited `0`.
- **Frozen SHA-256 Checksums (Unchanged; `evaluation/eval_report.json` Not Regenerated):**
  - `medisphere-evidence/tests/audit_repro/characterization_snapshot.json`: `9DFD09A4F74791E4AA3B7C4C0712F6C425142B206C81AC64565FC7576CD10A9B`
  - `medisphere-evidence/tests/audit_repro/phase1_snapshot_deltas.json`: `69096DC060150DCDD4054CE0D798A588F179DAED15E830C96A54A2B1905BA880`
  - `medisphere-evidence/tests/audit_repro/phase2_snapshot_deltas.json`: `EF50FDBF6C97AEBBB7A1D3FF3C0579D723BCCEF1F09FAAEB7E9855E29CF99531`
  - `evaluation/eval_report.json`: `07B0C35A1AA0FD99E9401ADCBC352880F3AB3C2BFF5BABA1E7DC21739472B699`

### Deferred P3 Observations & Unresolved Audit Findings (Phase 4)
- **Two Non-Blocking P3 Heuristic Limitations (Deferred, Unfixed):**
  1. `Retrospective cohort` phrasing alongside animal species (e.g., `"Retrospective cohort of 50 mice evaluated for survival."`) can classify conservatively as `MIXED` (`is_uncertain=True`, never `HUMAN`/`HUMAN_PARTICIPANTS`).
  2. A bare review sentence mentioning mouse models without study-specific qualifiers may classify as `ANIMAL`, and some invalid applicability metadata enum values remain inside `StructuredApplicability.missing_signals` without propagating a gate-level warning when fallback succeeds.
- **Eight Strict XFAILs Intact (Unresolved / Deferred Beyond Phase 4):** All 8 `@pytest.mark.xfail(strict=True)` findings listed above (`test_p0_b`, `test_p0_c`, `test_p1_a`, `test_p1_b`, `test_p1_b_empty_title`, `test_p1_e`, `test_p2_1`, `test_p2_3`) remain strict `XFAIL` with zero unexpected `XPASS`. In particular, `P0-B` remains unresolved until Phase 5 applicability enforcement.

## Backward Compatibility in MEDISPHERE

The host MEDISPHERE repository imports `evidence.*`, which acts as a thin compatibility facade re-exporting symbols from `medisphere_evidence` with zero logic duplication. Host-specific LLM configuration (`generation.llm.LLAMA_SERVER_URL`) stays exclusively in `evidence/claim_extractor.py`.

## Subsequent Completion Record — Phases 5–11

The following phases were completed after the historical Phase 4 closure record above. The Phase 3 and Phase 4 records describe their status at their respective closure points and are retained for audit history.

- **Phase 5 — Applicability Enforcement:** Completed. Gate-level applicability enforcement and policy were implemented; the previously deferred P0-B finding was addressed.
- **Phase 6 — Unified Evidence Eligibility:** Completed. Introduced authoritative eligibility states and partition invariants across retrieved, invalid, quarantined, valid-but-ineligible, eligible, and quorum-eligible evidence.
- **Phase 7 — Conflict Comparability:** Completed. Improved conflict comparability checks and reason-code accuracy, addressing P0-C, P1-B, and P1-B2.
- **Phase 8 — Retraction Provenance:** Completed. Addressed P1-A and strengthened retraction and expression-of-concern provenance handling.
- **Phase 9 — Risk Rationale:** Completed. Addressed P1-E and improved the consistency between risk downgrades and their recorded rationale.
- **Phase 10 — Metadata Hygiene:** Completed. Addressed P2-1 and P2-3 and improved metadata hygiene and configuration propagation.
- **Phase 11 — Synthetic Benchmark and Robustness Evaluation:** Completed. Added a deterministic 41-scenario synthetic benchmark across 14 categories, with aggregate metrics, per-category breakdowns, per-scenario outcomes, and ablation analysis. The report is written separately to `evaluation/phase11_benchmark_report.json`.

### Consolidated Verification (Historical Phase 11–12 Checkpoint)

- Standalone toolkit suite (at Phase 11–12 checkpoint): **160 passed**, 3 warnings, 113 subtests.
- Host regression suite: **113 passed**, 1 warning.
- Combined Phase 11–12 checkpoint count (separate suites summed): **273 passed** across the two suites.
- Phase 11 benchmark: 41 scenarios; repeated-run comparisons matched for benchmark metadata, aggregate metrics, per-scenario outcomes, category breakdowns, and ablation results.
- Strict audit XFAIL findings from the Phase 4 baseline were subsequently addressed; the Phase 10 verification recorded zero strict XFAILs and zero unexpected XPASS.
- No claim of clinical validation is made. Synthetic benchmark performance does not establish clinical safety, effectiveness, or real-world diagnostic reliability.

### Continuing Limitations

Historical Phase 4 heuristic limitations remain documented above. Phase 10 also retained a heuristic publication-year fallback and cache-first precedence for backward compatibility. Phase 11 risk-coverage analysis includes a heuristic cumulative-validity measure and explicitly reports that limitation.



## Phase 12 — Finalization and Research Readiness (Historical Checkpoint)

**Status: COMPLETED — HISTORICAL CHECKPOINT PRIOR TO MODULAR RAG EXTRACTION**

Phase 12 finalized the initial standalone MEDISPHERE Evidence Toolkit and reviewed its integration with the host MEDISPHERE repository before adding the modular ingestion, retrieval, reranking, and `BiomedicalRAGPipeline` packages.

### Historical Package and API Verification (Phase 12)

- Built the `medisphere-evidence` 0.1.0 wheel successfully.
- Installed the wheel independently into an isolated target directory and verified core, evaluation, and experimental imports.
- Verified all **65** names declared in the Phase 12 package `__all__` export list (expanded to **101** in the post-extraction v0.1.0 release below).
- Inspected wheel contents and confirmed the core, evaluation, and experimental packages were included.
- Executed the **3** initial toolkit examples successfully (expanded to **9** in the post-extraction v0.1.0 release below).

### Historical Regression Verification (Phase 12)

- Historical standalone toolkit suite (pre-retrieval/pipeline extraction): **160 passed**, 3 warnings, 113 subtests.
- Host regression checks: **113 passed** across the separately executed host test groups.
- Historical combined command covering the Phase 12 standalone toolkit (`160`), host API tests (`15`), and host integration tests (`17`): **192 passed**, 3 warnings, 113 subtests.
- The three warnings concern intentional rejection of non-finite scores, out-of-domain cosine scores, and unknown score scales.
- No failures were reported in the final combined run.

## Post-Extraction Release-Readiness Verification (Current v0.1.0 State)

Following extraction of modular ingestion (`ingestion.py`), retrieval (`retrieval/`), reranking (`reranking/`), `BiomedicalRAGPipeline` (`pipeline.py`), retrieval evaluation metrics, and 20 additional tests (`test_phase11_benchmark.py`, `test_ingestion_retrieval_reranking.py`, `test_pipeline.py`, `test_retrieval_evaluation.py`):

- **Current standalone toolkit suite:** **180 passed**, 3 warnings, 113 subtests (`160` Phase 12 core tests + `20` retrieval/pipeline/benchmark tests).
- **Host application regression suite:** **113 passed**, 1 warning.
- **Current combined toolkit + host API & integration run** (`medisphere-evidence/tests/` + `tests/test_api.py` [15] + `tests/test_integration.py` [17]): **212 passed**, 4 warnings, 113 subtests (`180 + 32 = 212`).
- **Public `__all__` exports:** **101** symbols in `medisphere_evidence.__init__`.
- **Runnable standalone examples:** **9** scripts under `examples/`.

### Documentation and Reproducibility

- Reviewed package README and architecture documentation.
- Preserved historical Phase 3 and Phase 4 closure records.
- Recorded subsequent completion of Phases 5–11 and their known limitations.
- Removed the duplicate Phase 5–11 completion record.
- Verified Phase 11 benchmark reproducibility across metadata, aggregate metrics, per-scenario outcomes, category breakdowns, and ablation results.
- Kept the synthetic benchmark report separate from the existing evaluation report.

### Repository and Release-Safety Record

- Verified the working branch is `main`, at commit `87dcc29`.
- The configured remote is `research`, pointing to the MEDISPHERE-Research repository.
- No commits or pushes were made during Phase 12.
- All Phase 12 changes remain local in the publishing copy.
- The original working repository was not modified by this finalization work.

### Research Integrity and Remaining Limitations

MEDISPHERE remains a research prototype and has not been clinically validated. Synthetic benchmark results do not establish clinical safety, effectiveness, or diagnostic reliability.

Previously documented heuristic limitations remain applicable, including heuristic publication-year extraction, cache-first precedence, and the heuristic cumulative-validity measure used in Phase 11 risk-coverage analysis.

**Final status:** Planned engineering and research phases 0–12 are complete. This records engineering finalization and verification, not clinical validation, peer review, or publication acceptance.
