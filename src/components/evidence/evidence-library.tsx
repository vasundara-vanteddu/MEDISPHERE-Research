'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronDown,
  ChevronUp,
  Database,
  FilePlus2,
  LoaderCircle,
  RefreshCw,
  Search,
  ShieldAlert,
  SlidersHorizontal,
} from 'lucide-react'
import { ingestDocuments, searchEvidence } from '@/src/services/api'
import type { EvidenceRecordItem, IngestResponse } from '@/src/types/api'

const METHOD_OPTIONS = [
  { value: 'all', label: 'All / Indexed' },
  { value: 'bm25', label: 'BM25' },
  { value: 'dense', label: 'Dense' },
  { value: 'hybrid', label: 'Hybrid (RRF)' },
  { value: 'reranked', label: 'Reranked' },
]

const APPLICABILITY_OPTIONS = ['ALL', 'HUMAN', 'PRECLINICAL', 'IN_VITRO', 'MIXED', 'UNKNOWN']

function pubmedLink(pmid: string): string | null {
  if (/^\d+$/.test(pmid.trim())) {
    return `https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(pmid.trim())}/`
  }
  return null
}

function EvidenceRow({
  record,
  expanded,
  onToggle,
}: {
  record: EvidenceRecordItem
  expanded: boolean
  onToggle: () => void
}) {
  const link = pubmedLink(record.pmid)

  return (
    <article className="border-b border-border last:border-b-0">
      <div className="grid grid-cols-[34px_minmax(0,1fr)_88px_32px] items-center gap-3 px-4 py-3.5 sm:grid-cols-[40px_110px_minmax(0,1fr)_110px_36px] sm:gap-4 sm:px-5">
        <span className="font-mono text-[11px] text-muted-foreground">
          {String(record.rank).padStart(2, '0')}
        </span>

        <span className="hidden rounded-md border border-border bg-muted/50 px-2 py-1 text-center font-mono text-[10px] uppercase text-foreground sm:block">
          {record.retrieval_method}
        </span>

        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1.5">
            {record.is_synthetic && (
              <span className="rounded border border-amber-600/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase text-amber-800">
                Synthetic
              </span>
            )}
            {record.is_retracted && (
              <span className="rounded border border-rose-500/30 bg-rose-500/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase text-rose-600">
                Retracted
              </span>
            )}
            {record.expression_of_concern && (
              <span className="rounded border border-warning/30 bg-warning/10 px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase text-warning">
                Expression of Concern
              </span>
            )}
            {link ? (
              <a
                href={link}
                target="_blank"
                rel="noreferrer"
                className="group truncate text-sm font-medium text-foreground hover:text-evidence"
              >
                {record.title || record.doc_id}
                <ArrowUpRight className="ml-1 inline size-3 opacity-60 group-hover:opacity-100" aria-hidden="true" />
              </a>
            ) : (
              <span className="truncate text-sm font-medium text-foreground">
                {record.title || record.doc_id}
              </span>
            )}
          </div>
          <p className="mt-1 truncate font-mono text-[11px] text-muted-foreground">
            ID {record.doc_id} · {record.study_type} ·{' '}
            {record.publication_year ?? 'Year unknown'}
            {record.year_verified ? '' : ' (unverified)'} · {record.applicability}
          </p>
        </div>

        <div className="text-right">
          <span className="font-mono text-xs font-semibold text-foreground">
            {typeof record.score === 'number' ? record.score.toFixed(3) : `V=${record.validity_weight.toFixed(2)}`}
          </span>
          <span className="block font-mono text-[9px] uppercase text-muted-foreground">
            {record.score_scale ? record.score_scale.replaceAll('_', ' ') : 'validity wt'}
          </span>
        </div>

        <button
          type="button"
          onClick={onToggle}
          aria-expanded={expanded}
          aria-label={`${expanded ? 'Collapse' : 'Expand'} evidence record ${record.doc_id}`}
          className="flex size-8 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          {expanded ? <ChevronUp className="size-4" aria-hidden="true" /> : <ChevronDown className="size-4" aria-hidden="true" />}
        </button>
      </div>

      {expanded && (
        <div className="mx-4 mb-4 grid gap-4 rounded-xl border border-border bg-background/70 p-4 sm:mx-5 sm:grid-cols-[minmax(0,1fr)_250px]">
          <div>
            <p className="font-mono text-[10px] font-semibold uppercase tracking-[0.16em] text-evidence">
              Abstract &amp; text
            </p>
            <p className="mt-1.5 text-xs leading-6 text-foreground">{record.abstract}</p>
          </div>

          <dl className="space-y-1.5 text-[11px] text-muted-foreground">
            <div className="flex justify-between gap-2 border-b border-border/60 pb-1">
              <dt>Applicability</dt>
              <dd className="font-mono text-foreground">{record.applicability}</dd>
            </div>
            <div className="flex justify-between gap-2 border-b border-border/60 pb-1">
              <dt>Human subjects</dt>
              <dd className="font-mono text-foreground">{record.human_subject_status || 'UNKNOWN'}</dd>
            </div>
            <div className="flex justify-between gap-2 border-b border-border/60 pb-1">
              <dt>Validity weight</dt>
              <dd className="font-mono text-foreground">{record.validity_weight.toFixed(3)}</dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt>Retraction status</dt>
              <dd className="font-mono text-foreground">
                {record.is_retracted
                  ? 'RETRACTED'
                  : record.retraction_verified
                    ? 'Verified clear'
                    : `Unverified (${record.retraction_source})`}
              </dd>
            </div>
          </dl>
        </div>
      )}
    </article>
  )
}

export function EvidenceLibrary() {
  const [query, setQuery] = useState('')
  const [method, setMethod] = useState('all')
  const [applicability, setApplicability] = useState('ALL')
  const [includeRetracted, setIncludeRetracted] = useState(true)
  const [studyTypeFilter, setStudyTypeFilter] = useState('ALL')
  const [minYear, setMinYear] = useState('')

  const [records, setRecords] = useState<EvidenceRecordItem[]>([])
  const [totalIndexed, setTotalIndexed] = useState(0)
  const [mode, setMode] = useState<string>('demo')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [expandedId, setExpandedId] = useState<string | null>(null)

  // Document ingestion form state
  const [ingestOpen, setIngestOpen] = useState(false)
  const [docId, setDocId] = useState('')
  const [docTitle, setDocTitle] = useState('')
  const [docAbstract, setDocAbstract] = useState('')
  const [docYear, setDocYear] = useState('2025')
  const [docStudyType, setDocStudyType] = useState('rct')
  const [docHumanStatus, setDocHumanStatus] = useState('HUMAN_PARTICIPANTS')
  const [docChunk, setDocChunk] = useState(false)
  const [docMaxWords, setDocMaxWords] = useState('250')
  const [docOverlapWords, setDocOverlapWords] = useState('40')
  const [ingesting, setIngesting] = useState(false)
  const [ingestError, setIngestError] = useState<string | null>(null)
  const [ingestResult, setIngestResult] = useState<IngestResponse | null>(null)

  const fetchEvidence = useCallback(async () => {
    try {
      setLoading(true)
      setError(null)
      const res = await searchEvidence({
        q: query,
        method,
        limit: 100,
        includeRetracted,
        applicability,
      })
      setRecords(res.records)
      setTotalIndexed(res.total_indexed)
      setMode(res.mode)
      if (res.records.length > 0) {
        setExpandedId((prev) =>
          prev && res.records.some((r) => r.doc_id === prev) ? prev : res.records[0].doc_id
        )
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load indexed evidence.')
      setRecords([])
    } finally {
      setLoading(false)
    }
  }, [applicability, includeRetracted, method, query])

  useEffect(() => {
    void fetchEvidence()
  }, [fetchEvidence])

  const studyTypes = useMemo(() => {
    const uniq = Array.from(new Set(records.map((r) => r.study_type).filter(Boolean)))
    return ['ALL', ...uniq.sort()]
  }, [records])

  const visibleRecords = useMemo(() => {
    const parsedYear = minYear.trim() ? Number(minYear.trim()) : null
    return records.filter((rec) => {
      if (studyTypeFilter !== 'ALL' && rec.study_type !== studyTypeFilter) return false
      if (parsedYear && Number.isFinite(parsedYear)) {
        if (!rec.publication_year || rec.publication_year < parsedYear) return false
      }
      return true
    })
  }, [minYear, records, studyTypeFilter])

  async function handleIngestSubmit(event: React.FormEvent) {
    event.preventDefault()
    setIngestError(null)
    setIngestResult(null)

    if (!docTitle.trim() || !docAbstract.trim()) {
      setIngestError('Both title and abstract/text are required.')
      return
    }

    const trimmedId = docId.trim() || `ING-${Date.now()}`
    const parsedYear = docYear.trim() ? Number(docYear.trim()) : undefined
    if (docYear.trim() && (!Number.isInteger(parsedYear) || (parsedYear ?? 0) < 1800)) {
      setIngestError('Publication year must be a valid 4-digit year >= 1800.')
      return
    }

    try {
      setIngesting(true)
      const res = await ingestDocuments({
        documents: [
          {
            doc_id: trimmedId,
            pmid: trimmedId,
            title: docTitle.trim(),
            abstract: docAbstract.trim(),
            publication_year: parsedYear ?? null,
            study_type: docStudyType,
            human_subject_status: docHumanStatus,
          },
        ],
        chunk: docChunk,
        max_words: Number(docMaxWords) || 250,
        overlap_words: Number(docOverlapWords) || 40,
        deduplicate: true,
      })
      setIngestResult(res)
      if (res.accepted_count > 0) {
        setDocId('')
        setDocTitle('')
        setDocAbstract('')
        await fetchEvidence()
      }
    } catch (err) {
      setIngestError(err instanceof Error ? err.message : 'Document ingestion failed.')
    } finally {
      setIngesting(false)
    }
  }

  return (
    <main className="mx-auto max-w-7xl px-5 py-10 lg:px-8 lg:py-12">
      <header className="flex flex-col gap-5 border-b border-border pb-6 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 font-mono text-xs uppercase tracking-[0.18em] text-evidence">
              <Database className="size-3.5" aria-hidden="true" />
              Live Evidence Index
            </span>
            <span
              className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-[0.08em] ${
                mode === 'demo'
                  ? 'border-amber-600/30 bg-amber-500/10 text-amber-800'
                  : 'border-verification/30 bg-verification/10 text-verification'
              }`}
            >
              {mode === 'demo' ? 'DEMO · Synthetic Corpus' : 'FULL · Indexed Corpus'}
            </span>
          </div>
          <h1 className="mt-3 text-[2.3rem] font-semibold tracking-tight sm:text-[2.8rem]">
            Evidence Library &amp; Ingestion
          </h1>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-muted-foreground">
            Search live backend records across BM25, Dense TF-IDF/MedCPT, Hybrid RRF, and reranked paths, inspect provenance and retraction status, or ingest new documents in memory.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => setIngestOpen((cur) => !cur)}
            className="inline-flex items-center gap-2 rounded-lg bg-primary px-4 py-2.5 text-xs font-semibold text-primary-foreground transition-opacity hover:opacity-90"
          >
            <FilePlus2 className="size-4" aria-hidden="true" />
            {ingestOpen ? 'Hide Ingestion Form' : 'Ingest Document'}
          </button>

          <button
            type="button"
            onClick={() => void fetchEvidence()}
            className="inline-flex items-center gap-2 rounded-lg border border-border bg-card px-3.5 py-2.5 text-xs font-semibold hover:bg-muted"
          >
            <RefreshCw className={`size-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
            Refresh
          </button>
        </div>
      </header>

      {/* Ingestion Drawer/Panel */}
      {ingestOpen && (
        <section
          aria-label="Biomedical Document Ingestion"
          className="mt-6 rounded-2xl border border-evidence/30 bg-card p-6 shadow-soft"
        >
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-border pb-4">
            <div>
              <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-evidence">
                POST /ingest · toolkit preprocessing &amp; chunking
              </p>
              <h2 className="mt-1 text-lg font-semibold">Ingest Biomedical Document</h2>
            </div>
            <p className="max-w-md rounded-lg border border-amber-600/25 bg-amber-500/10 px-3 py-2 text-[11px] leading-4 text-amber-900">
              In-memory session storage: ingested documents update live BM25/Dense/Hybrid search immediately and clear when the backend restarts.
            </p>
          </div>

          <form onSubmit={(e) => void handleIngestSubmit(e)} className="mt-4 grid gap-4 sm:grid-cols-2">
            <label className="block text-xs">
              <span className="font-medium text-foreground">Document / PMID ID (optional)</span>
              <input
                value={docId}
                onChange={(e) => setDocId(e.target.value)}
                placeholder="e.g. DEMO-9001"
                className="mt-1.5 h-10 w-full rounded-lg border border-border bg-background px-3 text-sm outline-none focus:border-evidence"
              />
            </label>

            <label className="block text-xs">
              <span className="font-medium text-foreground">Publication Year</span>
              <input
                value={docYear}
                onChange={(e) => setDocYear(e.target.value)}
                placeholder="2025"
                className="mt-1.5 h-10 w-full rounded-lg border border-border bg-background px-3 text-sm outline-none focus:border-evidence"
              />
            </label>

            <label className="block text-xs sm:col-span-2">
              <span className="font-medium text-foreground">Title *</span>
              <input
                required
                value={docTitle}
                onChange={(e) => setDocTitle(e.target.value)}
                placeholder="Randomized Controlled Trial of ..."
                className="mt-1.5 h-10 w-full rounded-lg border border-border bg-background px-3 text-sm outline-none focus:border-evidence"
              />
            </label>

            <label className="block text-xs sm:col-span-2">
              <span className="font-medium text-foreground">Abstract / Biomedical Text *</span>
              <textarea
                required
                value={docAbstract}
                onChange={(e) => setDocAbstract(e.target.value)}
                rows={4}
                placeholder="Paste abstract text, population, intervention, outcomes, and findings..."
                className="mt-1.5 w-full rounded-lg border border-border bg-background p-3 text-sm outline-none focus:border-evidence"
              />
            </label>

            <label className="block text-xs">
              <span className="font-medium text-foreground">Study Design</span>
              <select
                value={docStudyType}
                onChange={(e) => setDocStudyType(e.target.value)}
                className="mt-1.5 h-10 w-full rounded-lg border border-border bg-background px-3 text-sm outline-none focus:border-evidence"
              >
                <option value="rct">Randomized Controlled Trial (rct)</option>
                <option value="meta_analysis">Meta-Analysis / Systematic Review</option>
                <option value="cohort">Cohort / Observational Study</option>
                <option value="case_report">Case Report</option>
                <option value="preclinical">Preclinical / Animal Study</option>
                <option value="in_vitro">In Vitro / Cell Line</option>
                <option value="unknown">Unknown</option>
              </select>
            </label>

            <label className="block text-xs">
              <span className="font-medium text-foreground">Human Subject Applicability</span>
              <select
                value={docHumanStatus}
                onChange={(e) => setDocHumanStatus(e.target.value)}
                className="mt-1.5 h-10 w-full rounded-lg border border-border bg-background px-3 text-sm outline-none focus:border-evidence"
              >
                <option value="HUMAN_PARTICIPANTS">HUMAN_PARTICIPANTS</option>
                <option value="HUMAN_SECONDARY_DATA">HUMAN_SECONDARY_DATA</option>
                <option value="HUMAN_DERIVED_MATERIAL">HUMAN_DERIVED_MATERIAL</option>
                <option value="NO_HUMAN_SUBJECTS">NO_HUMAN_SUBJECTS</option>
                <option value="UNKNOWN">UNKNOWN</option>
              </select>
            </label>

            <div className="flex flex-wrap items-center gap-4 sm:col-span-2">
              <label className="inline-flex items-center gap-2 text-xs font-medium">
                <input
                  type="checkbox"
                  checked={docChunk}
                  onChange={(e) => setDocChunk(e.target.checked)}
                />
                Enable word-window chunking
              </label>

              {docChunk && (
                <>
                  <label className="flex items-center gap-1.5 text-xs">
                    Max words:
                    <input
                      value={docMaxWords}
                      onChange={(e) => setDocMaxWords(e.target.value)}
                      className="h-8 w-20 rounded border border-border bg-background px-2 font-mono text-xs"
                    />
                  </label>
                  <label className="flex items-center gap-1.5 text-xs">
                    Overlap:
                    <input
                      value={docOverlapWords}
                      onChange={(e) => setDocOverlapWords(e.target.value)}
                      className="h-8 w-20 rounded border border-border bg-background px-2 font-mono text-xs"
                    />
                  </label>
                </>
              )}

              <button
                type="submit"
                disabled={ingesting}
                className="ml-auto inline-flex items-center gap-2 rounded-lg bg-primary px-4 py-2 text-xs font-semibold text-primary-foreground disabled:opacity-40"
              >
                {ingesting && <LoaderCircle className="size-3.5 animate-spin" aria-hidden="true" />}
                Submit to Index
              </button>
            </div>
          </form>

          {ingestError && (
            <div className="mt-4 flex items-start gap-2 rounded-lg border border-warning/30 bg-warning/5 p-3 text-xs text-warning">
              <AlertCircle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
              <span>{ingestError}</span>
            </div>
          )}

          {ingestResult && (
            <div className="mt-4 rounded-lg border border-verification/30 bg-verification/5 p-3 text-xs">
              <div className="flex flex-wrap items-center gap-3 font-medium text-verification">
                <Check className="size-4" aria-hidden="true" />
                <span>
                  Accepted: {ingestResult.accepted_count} · Chunks added: {ingestResult.chunks_created} · Skipped: {ingestResult.skipped_count} · Duplicates: {ingestResult.duplicate_count} · Total indexed: {ingestResult.total_indexed}
                </span>
              </div>
              {ingestResult.warnings.length > 0 && (
                <p className="mt-1.5 text-muted-foreground">{ingestResult.warnings.join(' ')}</p>
              )}
              {ingestResult.skipped.length > 0 && (
                <p className="mt-1.5 text-warning">
                  Skipped details: {ingestResult.skipped.map((s) => `[#${s.index}] ${s.reason}`).join('; ')}
                </p>
              )}
            </div>
          )}
        </section>
      )}

      {/* Metrics Strip */}
      <section className="mt-6 grid gap-3 sm:grid-cols-3" aria-label="Evidence library metrics">
        <div className="rounded-xl border border-border bg-card p-4 shadow-soft">
          <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">Total indexed</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-foreground">{totalIndexed}</p>
        </div>
        <div className="rounded-xl border border-border bg-card p-4 shadow-soft">
          <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">Matching filters</p>
          <p className="mt-1 font-mono text-2xl font-semibold text-foreground">{visibleRecords.length}</p>
        </div>
        <div className="rounded-xl border border-border bg-card p-4 shadow-soft">
          <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">Score semantics</p>
          <p className="mt-1 text-xs leading-5 text-muted-foreground">
            Retrieval scores measure relevance only — never calibrated clinical probabilities.
          </p>
        </div>
      </section>

      {/* Search & Filters */}
      <section className="mt-6 space-y-3 rounded-2xl border border-border bg-card p-4 shadow-soft" aria-label="Evidence controls">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center">
          <label className="relative block min-w-0 flex-1">
            <span className="sr-only">Search indexed evidence</span>
            <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden="true" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search titles, abstracts, drug or disease terms..."
              className="h-11 w-full rounded-lg border border-border bg-background pl-10 pr-4 text-sm outline-none focus:border-evidence"
            />
          </label>

          <div className="flex flex-wrap items-center gap-1.5">
            <SlidersHorizontal className="mr-1 size-3.5 text-muted-foreground" aria-hidden="true" />
            {METHOD_OPTIONS.map((opt) => (
              <button
                key={opt.value}
                type="button"
                onClick={() => setMethod(opt.value)}
                aria-pressed={method === opt.value}
                className={`rounded-md border px-2.5 py-1.5 text-xs transition-colors ${
                  method === opt.value
                    ? 'border-evidence bg-evidence/10 font-semibold text-evidence'
                    : 'border-border text-muted-foreground hover:bg-muted hover:text-foreground'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 border-t border-border pt-3 text-xs">
          <label className="flex items-center gap-1.5">
            <span className="text-muted-foreground">Applicability:</span>
            <select
              value={applicability}
              onChange={(e) => setApplicability(e.target.value)}
              className="h-8 rounded border border-border bg-background px-2 text-xs"
            >
              {APPLICABILITY_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>
                  {opt}
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-1.5">
            <span className="text-muted-foreground">Study type:</span>
            <select
              value={studyTypeFilter}
              onChange={(e) => setStudyTypeFilter(e.target.value)}
              className="h-8 rounded border border-border bg-background px-2 text-xs"
            >
              {studyTypes.map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-1.5">
            <span className="text-muted-foreground">Min year:</span>
            <input
              value={minYear}
              onChange={(e) => setMinYear(e.target.value)}
              placeholder="e.g. 2020"
              className="h-8 w-24 rounded border border-border bg-background px-2 font-mono text-xs"
            />
          </label>

          <label className="inline-flex items-center gap-1.5 text-xs">
            <input
              type="checkbox"
              checked={includeRetracted}
              onChange={(e) => setIncludeRetracted(e.target.checked)}
            />
            Include retracted records
          </label>
        </div>
      </section>

      {/* Results List */}
      <section className="mt-5 overflow-hidden rounded-2xl border border-border bg-card shadow-soft" aria-label="Evidence records">
        <div className="grid grid-cols-[34px_minmax(0,1fr)_88px_32px] gap-3 border-b border-border px-4 py-2.5 font-mono text-[10px] font-semibold uppercase tracking-[0.14em] text-muted-foreground sm:grid-cols-[40px_110px_minmax(0,1fr)_110px_36px] sm:gap-4 sm:px-5">
          <span>#</span>
          <span className="hidden sm:block">Path</span>
          <span>Record &amp; Provenance</span>
          <span className="text-right">Score / Wt</span>
          <span />
        </div>

        {loading && (
          <div className="flex items-center justify-center gap-2 py-14 text-sm text-muted-foreground">
            <LoaderCircle className="size-4 animate-spin text-evidence" aria-hidden="true" />
            Querying backend evidence store...
          </div>
        )}

        {!loading && error && (
          <div className="flex flex-col items-center gap-3 px-6 py-14 text-center">
            <AlertTriangle className="size-5 text-warning" aria-hidden="true" />
            <p className="text-sm font-medium text-warning">{error}</p>
            <button
              type="button"
              onClick={() => void fetchEvidence()}
              className="rounded-lg border border-border px-3 py-1.5 text-xs font-semibold hover:bg-muted"
            >
              Retry
            </button>
          </div>
        )}

        {!loading && !error && visibleRecords.length === 0 && (
          <div className="flex flex-col items-center gap-3 px-6 py-14 text-center">
            <ShieldAlert className="size-5 text-evidence" aria-hidden="true" />
            <p className="text-sm text-foreground">No indexed evidence matches the current filters.</p>
            <button
              type="button"
              onClick={() => {
                setQuery('')
                setMethod('all')
                setApplicability('ALL')
                setStudyTypeFilter('ALL')
                setMinYear('')
                setIncludeRetracted(true)
              }}
              className="text-xs font-semibold text-evidence hover:underline"
            >
              Reset all filters
            </button>
          </div>
        )}

        {!loading &&
          !error &&
          visibleRecords.map((rec) => (
            <EvidenceRow
              key={`${rec.doc_id}-${rec.rank}`}
              record={rec}
              expanded={expandedId === rec.doc_id}
              onToggle={() => setExpandedId(expandedId === rec.doc_id ? null : rec.doc_id)}
            />
          ))}
      </section>

      <div className="mt-5 flex items-center gap-2 rounded-xl border border-border bg-card px-4 py-3 text-xs text-muted-foreground">
        <BookOpen className="size-4 shrink-0 text-evidence" aria-hidden="true" />
        <span>
          Retracted articles and expressions of concern remain inspectable here for auditability and are automatically quarantined during query verification.
        </span>
      </div>
    </main>
  )
}
