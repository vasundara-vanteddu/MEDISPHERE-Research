import type {
  EvaluationReportsResponse,
  EvaluationRunRequest,
  EvaluationRunResponse,
  EvidenceSearchResponse,
  GateInfoResponse,
  IngestRequest,
  IngestResponse,
  QueryRequest,
  QueryResponse,
} from '@/src/types/api'

const apiUrl =
  process.env.NEXT_PUBLIC_API_URL ?? 'http://127.0.0.1:8000'

async function parseErrorDetail(response: Response, fallback: string): Promise<string> {
  const raw = await response.text().catch(() => '')
  if (!raw) return fallback
  try {
    const parsed = JSON.parse(raw) as { detail?: string }
    if (typeof parsed.detail === 'string' && parsed.detail.trim()) {
      return parsed.detail
    }
  } catch {
    // raw text
  }
  return `${fallback}: ${raw}`.trim()
}

export async function submitClinicalQuery(
  query: string
): Promise<QueryResponse> {
  const request: QueryRequest = {
    question: query,
    query: query,
  }

  const response = await fetch(`${apiUrl}/query`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(request),
  })

  if (!response.ok) {
    const detail = await parseErrorDetail(
      response,
      `MediSphere API request failed (${response.status})`
    )
    throw new Error(detail)
  }

  return (await response.json()) as QueryResponse
}

export async function getGateInfo(): Promise<GateInfoResponse> {
  const response = await fetch(`${apiUrl}/gate-info`)
  if (!response.ok) {
    throw new Error(
      await parseErrorDetail(response, `Gate info request failed (${response.status})`)
    )
  }
  return (await response.json()) as GateInfoResponse
}

export async function searchEvidence(params: {
  q?: string
  method?: string
  limit?: number
  includeRetracted?: boolean
  applicability?: string
} = {}): Promise<EvidenceSearchResponse> {
  const qs = new URLSearchParams()
  if (params.q && params.q.trim()) qs.set('q', params.q.trim())
  if (params.method && params.method !== 'all') qs.set('method', params.method)
  if (typeof params.limit === 'number') qs.set('limit', String(params.limit))
  if (typeof params.includeRetracted === 'boolean') {
    qs.set('include_retracted', String(params.includeRetracted))
  }
  if (params.applicability && params.applicability !== 'ALL') {
    qs.set('applicability', params.applicability)
  }

  const suffix = qs.toString() ? `?${qs.toString()}` : ''
  const response = await fetch(`${apiUrl}/evidence${suffix}`)
  if (!response.ok) {
    throw new Error(
      await parseErrorDetail(response, `Evidence search failed (${response.status})`)
    )
  }
  return (await response.json()) as EvidenceSearchResponse
}

export async function ingestDocuments(
  payload: IngestRequest
): Promise<IngestResponse> {
  const response = await fetch(`${apiUrl}/ingest`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  })
  if (!response.ok) {
    throw new Error(
      await parseErrorDetail(response, `Document ingestion failed (${response.status})`)
    )
  }
  return (await response.json()) as IngestResponse
}

export async function getEvaluationReports(): Promise<EvaluationReportsResponse> {
  const response = await fetch(`${apiUrl}/evaluation`)
  if (!response.ok) {
    throw new Error(
      await parseErrorDetail(response, `Evaluation report request failed (${response.status})`)
    )
  }
  return (await response.json()) as EvaluationReportsResponse
}

export async function runSafeEvaluation(
  payload: EvaluationRunRequest
): Promise<EvaluationRunResponse> {
  const response = await fetch(`${apiUrl}/evaluation/run`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  })
  if (!response.ok) {
    throw new Error(
      await parseErrorDetail(response, `Evaluation run failed (${response.status})`)
    )
  }
  return (await response.json()) as EvaluationRunResponse
}
