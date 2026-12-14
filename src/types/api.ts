export interface Citation {
  pmid: string
  title: string
  abstract: string
  score?: number
  rank?: number
}

export interface ClinicalClaim {
  intervention?: string | null
  comparator?: string | null
  population?: string | null
  outcome?: string | null
  effect_direction?: string | null
  effect_measure?: string | null
  confidence_interval?: string | null
  p_value?: string | number | null
  study_design?: string | null
  sample_size?: number | string | null
  timepoint?: string | null
  supporting_text?: string | null
  source_pmid?: string | null
  source_title?: string | null
}

export interface ClaimSourceRef {
  pmid?: string | null
  title?: string | null
}

export interface ClaimComparisonDetail {
  decision: string
  category?: string | null
  confidence?: string | null
  reasons?: string[]
}

export interface ClaimComparison {
  source_a: ClaimSourceRef
  source_b: ClaimSourceRef
  claim_a: ClinicalClaim
  claim_b: ClinicalClaim
  comparison: ClaimComparisonDetail
}

export interface ClaimExtractionStatus {
  pmid?: string | null
  status: string
  reason?: string | null
  error?: string | null
}

export interface ClaimAnalysis {
  status: string
  documents_analyzed?: number
  claims_extracted?: number
  claims?: ClinicalClaim[]
  comparisons?: ClaimComparison[]
  extraction_status?: ClaimExtractionStatus[]
  reason?: string | null
}

export interface EligibilityCounts {
  retrieved: number
  invalid: number
  quarantined: number
  valid: number
  eligible: number
  ineligible: number
  quorum: number
  verified: number
}

export interface EligibilityRecord {
  source_id: string
  status: string
  quorum_eligible?: boolean
  valid_for_conflict?: boolean
  validity_result?: Record<string, unknown>
  score_calibration_result?: Record<string, unknown>
  applicability_result?: Record<string, unknown>
  quarantine_result?: Record<string, unknown>
  reason_codes?: string[]
}

export interface RetrievalBreakdownItem {
  source_id: string
  pmid: string
  title: string
  bm25_score?: number | null
  bm25_rank?: number | null
  dense_score?: number | null
  dense_rank?: number | null
  rrf_score?: number | null
  rrf_raw_score?: number | null
  rerank_score?: number | null
  rerank_rank?: number | null
  score_scale?: string | null
  retriever_name?: string | null
}

export interface DecisionTraceStep {
  stage: string
  outcome: string
  detail: string
  metadata?: Record<string, unknown>
}

export interface ApplicabilitySourceItem {
  source_id: string
  status?: string | null
  population?: string | null
  experimental_setting?: string | null
  human_subject_status?: string | null
  legacy_tier?: string | null
  evidence_scope?: string | null
  uncertainty_tier?: string | null
  is_inferred?: boolean | null
}

export interface ApplicabilitySummary {
  enforcement_mode?: string | null
  non_human_evidence_sources?: string[]
  human_derived_material_sources?: string[]
  human_secondary_data_sources?: string[]
  unknown_applicability_sources?: string[]
  conflicting_applicability_sources?: string[]
  sources?: ApplicabilitySourceItem[]
}

export interface ProvenanceSourceItem {
  source_id: string
  status?: string | null
  publication_year?: number | null
  year_verified?: boolean | null
  study_type?: string | null
  validity_weight?: number | null
  metadata_source?: string | null
  is_retracted?: boolean
  expression_of_concern?: boolean
  retraction_verified?: boolean | null
  retraction_source?: string | null
}

export interface ProvenanceSummary {
  verified_source_ids?: string[]
  quarantined_source_ids?: string[]
  retracted_source_ids?: string[]
  expression_of_concern_source_ids?: string[]
  unverified_retraction_sources?: string[]
  unknown_date_sources?: string[]
  sources?: ProvenanceSourceItem[]
}

export interface QueryResponse {
  // --- Legacy fields (always present) ---
  answer: string
  citations: Citation[]
  insufficient_evidence: boolean

  // --- Tri-State Gate fields (optional) ---
  gate_state?: 'ANSWER' | 'CONFLICT' | 'ABSTAIN'
  risk_level?: 'HIGH' | 'MEDIUM' | 'LOW'
  evidence_sufficiency?: string
  conflict_status?: boolean
  supporting_evidence?: Citation[]
  conflicting_evidence?: Citation[]
  abstention_reason?: string | null
  legacy_gate_accepted?: boolean
  quarantined_count?: number
  claim_analysis?: ClaimAnalysis

  // --- Stage 3 Toolkit Telemetry fields (optional) ---
  reason_codes?: string[]
  eligibility_counts?: EligibilityCounts
  eligibility_records?: EligibilityRecord[]
  uncertainty?: Record<string, unknown>
  decision_trace?: DecisionTraceStep[]
  retrieval_breakdown?: RetrievalBreakdownItem[]
  score_scale?: string
  applicability?: ApplicabilitySummary
  provenance?: ProvenanceSummary
}

export interface QueryRequest {
  question?: string
  query?: string
}

export interface GateRuntimeInfo {
  mode: string
  total_indexed: number
  score_scale?: string
  require_calibrated_contract_for_high_risk?: boolean
  applicability_mode?: string
  enable_llm?: boolean
}

export interface GateInfoResponse {
  gate: string
  version: string
  risk_levels: string[]
  decisions: string[]
  description: string
  runtime?: GateRuntimeInfo
}

export interface EvidenceRecordItem {
  doc_id: string
  pmid: string
  title: string
  abstract: string
  rank: number
  retrieval_method: string
  score: number | null
  score_scale: string | null
  publication_year: number | null
  year_verified: boolean
  study_type: string
  validity_weight: number
  is_retracted: boolean
  retraction_verified: boolean
  retraction_source: string
  expression_of_concern: boolean
  applicability: string
  human_subject_status: string | null
  is_synthetic: boolean
}

export interface EvidenceSearchResponse {
  total_indexed: number
  returned_count: number
  mode: string
  method: string
  query: string
  records: EvidenceRecordItem[]
}

export interface IngestDocumentInput {
  pmid?: string
  doc_id?: string
  title: string
  abstract: string
  publication_year?: number | null
  study_type?: string
  human_subject_status?: string
  is_retracted?: boolean
  expression_of_concern?: boolean
  metadata?: Record<string, unknown>
}

export interface IngestRequest {
  documents: IngestDocumentInput[]
  chunk?: boolean
  max_words?: number
  overlap_words?: number
  deduplicate?: boolean
}

export interface IngestResponse {
  received_count: number
  accepted_count: number
  skipped_count: number
  duplicate_count: number
  chunks_created: number
  total_indexed: number
  accepted_doc_ids: string[]
  duplicate_doc_ids: string[]
  skipped: Array<{ index: number; reason: string }>
  warnings: string[]
}

export interface EvaluationReportsResponse {
  available_reports: string[]
  missing_reports: string[]
  scientific_disclaimers: string[]
  synthetic_benchmarks: Record<string, unknown>
  human_relevance_assessments: Record<string, unknown>
  real_corpus_experiments: Record<string, unknown>
}

export interface EvaluationRunRequest {
  kind: 'synthetic_benchmark' | 'synthetic_retrieval'
  include_ablations?: boolean
}

export interface EvaluationRunResponse {
  evaluation_kind: string
  is_synthetic: boolean
  benchmark_metadata?: Record<string, unknown>
  dataset_metadata?: Record<string, unknown>
  scientific_disclaimers?: string[]
  aggregate_metrics?: Record<string, unknown>
  per_category_breakdown?: Record<string, unknown>
  ablation_study?: Record<string, unknown>
  methods?: Record<string, unknown>
}
