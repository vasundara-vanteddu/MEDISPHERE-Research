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

export interface QueryResponse {
  // --- Legacy fields (always present) ---
  answer: string
  citations: Citation[]
  insufficient_evidence: boolean

  // --- Tri-State Gate fields (new, optional) ---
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
}

export interface QueryRequest {
  question?: string
  query?: string
}
