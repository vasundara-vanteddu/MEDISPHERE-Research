'use client'

import { useEffect, useRef, useState } from 'react'
import { useSearchParams } from 'next/navigation'
import { AnimatePresence, motion } from 'framer-motion'
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  Ban,
  BookOpen,
  Check,
  ChevronRight,
  Clock3,
  Copy,
  Database,
  FileText,
  FlaskConical,
  LoaderCircle,
  PanelRight,
  RefreshCw,
  Scale,
  Search,
  ShieldCheck,
  Sparkles,
  UserRound,
  X,
} from 'lucide-react'
import dynamic from 'next/dynamic'

import { getGateInfo, submitClinicalQuery } from '@/src/services/api'
import type {
  ClaimAnalysis,
  ClaimComparison,
  ClinicalClaim,
  GateInfoResponse,
  QueryResponse,
} from '@/src/types/api'
import type { SyntheticPatient } from '@/src/types/patient'

const MediRagScene = dynamic(
  () =>
    import('@/src/components/landing/medirag-scene').then(
      (module) => module.MediRagScene
    ),
  {
    ssr: false,
    loading: () => (
      <div className="absolute inset-0" aria-hidden="true" />
    ),
  }
)

const stages = [
  { label: 'Retrieve', detail: 'BM25 + Dense', icon: Search },
  { label: 'Fuse', detail: 'RRF ranking', icon: Database },
  { label: 'Rerank', detail: 'Cross-encoder', icon: FlaskConical },
  { label: 'Verify', detail: 'Evidence check', icon: ShieldCheck },
  { label: 'Generate', detail: 'Cited answer', icon: Sparkles },
]

function stageState(index: number, active: number) {
  if (active > index) return 'complete'
  if (active === index) return 'active'
  return 'idle'
}

export function ClinicalWorkspace() {
  const searchParams = useSearchParams()
  const patientId = searchParams.get('patient')

  const [patient, setPatient] = useState<SyntheticPatient | null>(null)
  const [patientLoading, setPatientLoading] = useState(false)
  const [patientError, setPatientError] = useState(false)

  const [query, setQuery] = useState('')
  const [response, setResponse] = useState<QueryResponse | null>(null)
  const [activeStage, setActiveStage] = useState(-1)
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [error, setError] = useState(false)
  const [errorMessage, setErrorMessage] = useState('')
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [copied, setCopied] = useState(false)
  const [gateInfo, setGateInfo] = useState<GateInfoResponse | null>(null)

  useEffect(() => {
    let cancelled = false
    getGateInfo()
      .then((info) => {
        if (!cancelled) setGateInfo(info)
      })
      .catch(() => {
        // Silent optional telemetry banner fallback
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    let cancelled = false

    async function loadPatient() {
      if (!patientId) {
        setPatient(null)
        setPatientError(false)
        setPatientLoading(false)
        return
      }

      try {
        setPatientLoading(true)
        setPatientError(false)

        const apiUrl =
          process.env.NEXT_PUBLIC_API_URL ?? 'http://127.0.0.1:8000'

        const response = await fetch(
          `${apiUrl}/patients/${encodeURIComponent(patientId)}`
        )

        if (!response.ok) {
          throw new Error('Patient not found')
        }

        const data = (await response.json()) as SyntheticPatient

        if (!cancelled) {
          setPatient(data)
        }
      } catch {
        if (!cancelled) {
          setPatient(null)
          setPatientError(true)
        }
      } finally {
        if (!cancelled) {
          setPatientLoading(false)
        }
      }
    }

    void loadPatient()

    return () => {
      cancelled = true
    }
  }, [patientId])

  async function runQuery() {
    if (!query.trim() || isSubmitting) return

    setError(false)
    setErrorMessage('')
    setResponse(null)
    setIsSubmitting(true)
    setActiveStage(0)

    const timer = window.setInterval(
      () =>
        setActiveStage((current) =>
          Math.min(current + 1, stages.length - 1)
        ),
      430
    )

    try {
      const result = await submitClinicalQuery(query.trim())

      window.clearInterval(timer)
      setActiveStage(stages.length)
      setResponse(result)
    } catch (err: unknown) {
      window.clearInterval(timer)
      setError(true)
      setErrorMessage(
        err instanceof Error ? err.message : 'The evidence service did not respond.'
      )
      setActiveStage(-1)
    } finally {
      setIsSubmitting(false)
    }
  }

  async function copyAnswer() {
    if (!response) return

    await navigator.clipboard.writeText(response.answer)

    setCopied(true)

    window.setTimeout(() => setCopied(false), 1600)
  }

  function reset() {
    setQuery('')
    setResponse(null)
    setError(false)
    setErrorMessage('')
    setActiveStage(-1)
    setCopied(false)
    setDrawerOpen(false)
  }

  return (
    <main className="min-h-[calc(100vh-4rem)] bg-background">
      <div className="mx-auto grid max-w-[1600px] grid-cols-1 gap-4 px-3 py-3 sm:px-5 lg:grid-cols-[minmax(250px,30%)_minmax(0,1fr)] lg:gap-0 lg:px-8 lg:py-4">
        <section className="relative h-[420px] min-h-0 overflow-hidden rounded-2xl border border-border bg-[#202833] text-white shadow-soft lg:h-[calc(100vh-7rem)] lg:rounded-l-2xl lg:rounded-r-none lg:border-r-0">
          <div className="absolute inset-0 overflow-hidden">
            <MediRagScene compact />
          </div>

          <div className="relative z-10 flex h-full min-h-0 flex-col justify-between bg-gradient-to-r from-[#202833]/90 via-[#202833]/42 to-transparent p-4 lg:p-5">
            <div className="max-w-[210px]">
              <div className="flex items-center gap-2 text-[10px] font-mono uppercase tracking-[0.16em] text-[#d99a57]">
                <span className="size-1.5 rounded-full bg-[#d99a57]" />
                Pipeline monitor
              </div>

              <h1 className="mt-3 text-xl font-semibold leading-tight tracking-tight">
                Evidence trail
              </h1>

              <p className="mt-2 text-xs leading-5 text-white/60">
                A compact view of retrieval, verification, and citation.
              </p>
            </div>

            <div className="rounded-lg border border-white/12 bg-[#17202b]/72 p-2.5 backdrop-blur-sm">
              <div className="mb-2 flex items-center justify-between text-[9px] font-mono uppercase tracking-[0.12em] text-white/50">
                <span>Processing graph</span>

                <span className="text-[#d99a57]">
                  {isSubmitting
                    ? 'live'
                    : response
                      ? 'resolved'
                      : 'ready'}
                </span>
              </div>

              <div className="flex flex-col gap-1">
                {stages.map((stage, index) => {
                  const Icon = stage.icon
                  const state = stageState(index, activeStage)

                  return (
                    <div
                      key={stage.label}
                      className="flex min-w-0 items-center gap-1"
                    >
                      <div
                        className={`flex min-w-0 flex-1 items-center gap-1.5 rounded-md border px-2 py-1.5 transition-colors ${
                          state === 'complete'
                            ? 'border-[#79a889]/60 bg-[#79a889]/15 text-[#b7d3bd]'
                            : state === 'active'
                              ? 'border-[#d99a57]/70 bg-[#d99a57]/15 text-[#f0c28f]'
                              : 'border-white/10 text-white/40'
                        }`}
                      >
                        <Icon
                          aria-hidden="true"
                          className="size-3 shrink-0"
                        />

                        <span className="truncate text-[9px] font-medium">
                          {stage.label}
                        </span>

                        {state === 'complete' && (
                          <Check
                            aria-hidden="true"
                            className="ml-auto size-3"
                          />
                        )}
                      </div>

                      {index < stages.length - 1 && (
                        <ChevronRight
                          aria-hidden="true"
                          className="size-3 shrink-0 text-white/25"
                        />
                      )}
                    </div>
                  )
                })}
              </div>
            </div>
          </div>
        </section>

        <section className="flex min-h-[calc(100vh-7.5rem)] flex-col rounded-2xl border border-border bg-card shadow-soft lg:rounded-l-none lg:rounded-r-2xl">
          <div className="flex items-start justify-between gap-4 border-b border-border px-4 py-4 sm:px-6 sm:py-5">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-evidence">
                  Clinical workspace / stage 02
                </p>
                {gateInfo?.runtime?.mode && (
                  <span
                    className={`rounded-full border px-2 py-0.5 font-mono text-[10px] uppercase tracking-[0.08em] ${
                      gateInfo.runtime.mode === 'demo'
                        ? 'border-amber-600/30 bg-amber-500/10 text-amber-800'
                        : 'border-verification/30 bg-verification/10 text-verification'
                    }`}
                  >
                    {gateInfo.runtime.mode === 'demo'
                      ? `DEMO · Synthetic (${gateInfo.runtime.total_indexed} docs)`
                      : `FULL · PubMed (${gateInfo.runtime.total_indexed} docs)`}
                  </span>
                )}
              </div>

              <h2 className="mt-2 text-[1.7rem] font-semibold tracking-tight">
                Ask a clinical question
              </h2>

              <p className="mt-1 text-sm text-muted-foreground">
                {gateInfo?.runtime?.mode === 'demo'
                  ? 'DEMO mode runs against synthetic sample records (not clinical evidence).'
                  : 'Answers stay close to the retrieved evidence.'}
              </p>
            </div>

            <button
              type="button"
              onClick={reset}
              className="rounded-lg p-2 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
              aria-label="Reset workspace"
            >
              <RefreshCw aria-hidden="true" className="size-4" />
            </button>
          </div>

          <div className="flex-1 overflow-y-auto px-4 py-4 sm:px-6 sm:py-5">
            {patientId && (
              <div className="mb-4 rounded-xl border border-evidence/25 bg-evidence/5 p-4">
                <div className="flex items-start gap-3">
                  <div className="rounded-lg border border-evidence/20 bg-background p-2">
                    <UserRound
                      aria-hidden="true"
                      className="size-4 text-evidence"
                    />
                  </div>

                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <p className="text-xs font-semibold uppercase tracking-[0.12em] text-evidence">
                        Patient context
                      </p>

                      {patientLoading && (
                        <LoaderCircle
                          aria-hidden="true"
                          className="size-3 animate-spin text-evidence"
                        />
                      )}
                    </div>

                    {patient && (
                      <>
                        <p className="mt-1 font-mono text-sm font-semibold">
                          {patient.id}
                        </p>

                        <p className="mt-1 text-xs text-muted-foreground">
                          Age {patient.age}
                        </p>

                        <div className="mt-3 flex flex-wrap gap-1.5">
                          {patient.conditions.map((condition) => (
                            <span
                              key={condition}
                              className="rounded-full border bg-background px-2.5 py-1 text-xs text-muted-foreground"
                            >
                              {condition}
                            </span>
                          ))}
                        </div>
                      </>
                    )}

                    {patientError && (
                      <p className="mt-2 text-xs text-warning">
                        Unable to load the selected patient context.
                      </p>
                    )}
                  </div>
                </div>

                <p className="mt-3 border-t border-evidence/15 pt-3 text-[11px] leading-5 text-muted-foreground">
                  Patient context is displayed separately and is not
                  automatically inserted into the evidence retrieval query.
                </p>
              </div>
            )}

            <div className="rounded-xl border border-border bg-background p-3 focus-within:border-evidence/70 focus-within:ring-2 focus-within:ring-evidence/15">
              <textarea
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                onKeyDown={(event) => {
                  if (
                    event.key === 'Enter' &&
                    !event.shiftKey &&
                    !event.nativeEvent.isComposing &&
                    event.keyCode !== 229
                  ) {
                    event.preventDefault()
                    void runQuery()
                  }
                }}
                placeholder="e.g. What should I consider before iodinated contrast in a patient with renal risk?"
                className="min-h-28 w-full resize-none border-0 bg-transparent text-sm leading-6 outline-none placeholder:text-muted-foreground"
                aria-label="Clinical question"
              />

              <div className="flex items-center justify-between gap-3 border-t border-border pt-3">
                <span className="text-[11px] text-muted-foreground">
                  Shift + Enter for a new line
                </span>

                <button
                  type="button"
                  onClick={() => void runQuery()}
                  disabled={!query.trim() || isSubmitting}
                  className="inline-flex items-center gap-2 rounded-lg bg-primary px-3.5 py-2 text-xs font-semibold text-primary-foreground transition-opacity disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <span>
                    {isSubmitting ? 'Processing' : 'Run retrieval'}
                  </span>

                  {isSubmitting ? (
                    <LoaderCircle
                      aria-hidden="true"
                      className="size-3.5 animate-spin"
                    />
                  ) : (
                    <ArrowRight
                      aria-hidden="true"
                      className="size-3.5"
                    />
                  )}
                </button>
              </div>
            </div>

            <AnimatePresence mode="wait">
              {!response && !isSubmitting && !error && (
                <motion.div
                  key="empty"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="py-10"
                >
                  <div className="flex items-start gap-3">
                    <div className="rounded-lg bg-muted p-2 text-muted-foreground">
                      <BookOpen
                        aria-hidden="true"
                        className="size-4"
                      />
                    </div>

                    <div>
                      <h3 className="text-sm font-semibold">
                        Start with a focused question
                      </h3>

                      <p className="mt-1 max-w-sm text-sm leading-6 text-muted-foreground">
                        Try a medication, diagnosis, or procedure question.
                        The workspace will show the evidence trail before
                        the answer.
                      </p>

                      <div className="mt-4 flex flex-wrap gap-2">
                        <button
                          type="button"
                          onClick={() =>
                            setQuery(
                              'SGLT2 inhibitors empagliflozin adult heart failure'
                            )
                          }
                          className="rounded-full border border-border px-3 py-1.5 text-xs text-muted-foreground hover:bg-muted hover:text-foreground"
                        >
                          SGLT2 + heart failure (ANSWER)
                        </button>

                        <button
                          type="button"
                          onClick={() =>
                            setQuery(
                              'colchicine therapy adult chronic coronary disease'
                            )
                          }
                          className="rounded-full border border-border px-3 py-1.5 text-xs text-muted-foreground hover:bg-muted hover:text-foreground"
                        >
                          Colchicine coronary trials (CONFLICT)
                        </button>

                        <button
                          type="button"
                          onClick={() =>
                            setQuery(
                              'Emergency vasopressor dosing protocol acute cardiogenic shock'
                            )
                          }
                          className="rounded-full border border-border px-3 py-1.5 text-xs text-muted-foreground hover:bg-muted hover:text-foreground"
                        >
                          Cardiogenic shock protocol (ABSTAIN)
                        </button>
                      </div>
                    </div>
                  </div>
                </motion.div>
              )}

              {isSubmitting && (
                <motion.div
                  key="processing"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="py-10"
                >
                  <div className="flex items-center gap-3 text-sm font-medium">
                    <LoaderCircle
                      aria-hidden="true"
                      className="size-4 animate-spin text-evidence"
                    />
                    Resolving evidence chain
                  </div>

                  <div className="mt-5 flex flex-col gap-3">
                    {stages.map((stage, index) => (
                      <div
                        key={stage.label}
                        className="flex items-center gap-3 text-sm"
                      >
                        <span
                          className={`flex size-6 items-center justify-center rounded-full border text-[10px] ${
                            index < activeStage
                              ? 'border-verification bg-verification/10 text-verification'
                              : index === activeStage
                                ? 'border-evidence bg-evidence/10 text-evidence'
                                : 'border-border text-muted-foreground'
                          }`}
                        >
                          {index < activeStage ? (
                            <Check
                              aria-hidden="true"
                              className="size-3"
                            />
                          ) : (
                            index + 1
                          )}
                        </span>

                        <span
                          className={
                            index <= activeStage
                              ? 'text-foreground'
                              : 'text-muted-foreground'
                          }
                        >
                          {stage.label}
                        </span>

                        <span className="text-xs text-muted-foreground">
                          {stage.detail}
                        </span>
                      </div>
                    ))}
                  </div>
                </motion.div>
              )}

              {error && (
                <motion.div
                  key="error"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="py-10"
                >
                  <div className="rounded-xl border border-warning/30 bg-warning/5 p-4">
                    <div className="flex items-center gap-2 text-sm font-semibold text-warning">
                      <AlertCircle
                        aria-hidden="true"
                        className="size-4"
                      />
                      Retrieval unavailable
                    </div>

                    <p className="mt-2 text-sm text-muted-foreground">
                      {errorMessage ||
                        'The evidence service did not respond. Check the connection and try again.'}
                    </p>

                    <button
                      type="button"
                      onClick={() => void runQuery()}
                      className="mt-4 inline-flex items-center gap-2 rounded-lg border border-border px-3 py-2 text-xs font-semibold hover:bg-muted"
                    >
                      <RefreshCw
                        aria-hidden="true"
                        className="size-3.5"
                      />
                      Retry
                    </button>
                  </div>
                </motion.div>
              )}

              {response && (() => {
                // Determine effective gate state
                const gateState: 'ANSWER' | 'CONFLICT' | 'ABSTAIN' =
                  response.gate_state ??
                  (response.insufficient_evidence ? 'ABSTAIN' : 'ANSWER')

                // Risk badge helper
                const riskBadge = response.risk_level ? (
                  <span
                    className={`ml-2 inline-flex items-center rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                      response.risk_level === 'LOW'
                        ? 'bg-verification/15 text-verification'
                        : response.risk_level === 'MEDIUM'
                          ? 'bg-warning/15 text-warning'
                          : 'bg-rose-500/15 text-rose-500'
                    }`}
                  >
                    {response.risk_level} RISK
                  </span>
                ) : null

                return (
                  <motion.div
                    key="response"
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="py-7"
                  >
                    {/* ── ANSWER state ─────────────────────────────────── */}
                    {gateState === 'ANSWER' && (
                      <>
                        <div className="rounded-xl border border-verification/25 bg-verification/5 p-4">
                          <div className="flex items-center justify-between gap-3">
                            <div className="flex items-center gap-2 text-xs font-semibold">
                              <span className="size-2 rounded-full bg-verification" />
                              Evidence-grounded answer
                              {riskBadge}
                            </div>

                            <button
                              type="button"
                              onClick={() => void copyAnswer()}
                              className="inline-flex items-center gap-1.5 rounded p-1.5 text-muted-foreground hover:bg-card"
                              aria-label="Copy answer"
                            >
                              <Copy aria-hidden="true" className="size-3.5" />
                              <span className="sr-only">
                                {copied ? 'Answer copied' : 'Copy answer'}
                              </span>
                            </button>
                          </div>

                          <p className="mt-3 text-sm leading-7 text-foreground">
                            {response.answer}
                          </p>

                          {response.citations.length > 0 && (
                            <div
                              className="mt-4 flex flex-wrap items-center gap-2"
                              aria-label="Answer citations"
                            >
                              <span className="text-[10px] font-mono uppercase tracking-[0.12em] text-muted-foreground">
                                Citations
                              </span>
                              {response.citations.map((citation, index) => (
                                <button
                                  key={citation.pmid}
                                  type="button"
                                  onClick={() => setDrawerOpen(true)}
                                  className="rounded-full border border-evidence/30 px-2.5 py-1 font-mono text-[10px] text-evidence transition-colors hover:bg-evidence/10"
                                  aria-label={`Open citation ${index + 1}: ${citation.title}`}
                                >
                                  [{index + 1}]
                                </button>
                              ))}
                            </div>
                          )}
                        </div>

                        {response.evidence_sufficiency && (
                          <p className="mt-2 text-[11px] text-muted-foreground">
                            {response.evidence_sufficiency}
                          </p>
                        )}

                        {response.citations.length > 0 && (
                          <>
                            <div className="mt-7 flex items-center justify-between gap-3">
                              <div>
                                <h3 className="text-sm font-semibold">
                                  Supporting sources
                                </h3>
                                <p className="mt-1 text-xs text-muted-foreground">
                                  {response.citations.length} citations attached to
                                  this answer
                                </p>
                              </div>

                              <button
                                type="button"
                                onClick={() => setDrawerOpen(true)}
                                className="inline-flex items-center gap-1.5 text-xs font-semibold text-evidence hover:underline"
                              >
                                Open source rail
                                <PanelRight aria-hidden="true" className="size-3.5" />
                              </button>
                            </div>

                            <div className="mt-3 flex flex-col gap-2">
                              {response.citations.map((citation) => (
                                <button
                                  key={citation.pmid}
                                  type="button"
                                  onClick={() => setDrawerOpen(true)}
                                  className="flex items-start gap-3 rounded-lg border border-border p-3 text-left transition-colors hover:bg-muted"
                                >
                                  <FileText
                                    aria-hidden="true"
                                    className="mt-0.5 size-4 shrink-0 text-evidence"
                                  />
                                  <span className="min-w-0">
                                    <span className="block text-xs font-semibold leading-5">
                                      {citation.title}
                                    </span>
                                    <span className="mt-1 block font-mono text-[10px] text-muted-foreground">
                                      PMID {citation.pmid}
                                    </span>
                                  </span>
                                  <ChevronRight
                                    aria-hidden="true"
                                    className="ml-auto mt-1 size-3.5 shrink-0 text-muted-foreground"
                                  />
                                </button>
                              ))}
                            </div>
                          </>
                        )}
                      </>
                    )}

                    {/* ── CONFLICT state ───────────────────────────────── */}
                    {gateState === 'CONFLICT' && (
                      <>
                        <div className="rounded-xl border border-warning/30 bg-warning/5 p-4">
                          <div className="flex items-center justify-between gap-3">
                            <div className="flex items-center gap-2 text-xs font-semibold text-warning">
                              <Scale aria-hidden="true" className="size-4 shrink-0" />
                              ⚠ Clinical Evidence Conflict Detected
                              {riskBadge}
                            </div>

                            <button
                              type="button"
                              onClick={() => void copyAnswer()}
                              className="inline-flex items-center gap-1.5 rounded p-1.5 text-muted-foreground hover:bg-card"
                              aria-label="Copy answer"
                            >
                              <Copy aria-hidden="true" className="size-3.5" />
                              <span className="sr-only">
                                {copied ? 'Answer copied' : 'Copy answer'}
                              </span>
                            </button>
                          </div>

                          <p className="mt-3 text-sm leading-7 text-foreground">
                            {response.answer}
                          </p>

                          <p className="mt-3 rounded-lg border border-warning/20 bg-warning/8 px-3 py-2 text-xs text-warning">
                            This response presents opposing research findings. It is not a clinical recommendation.
                          </p>
                        </div>

                        {response.evidence_sufficiency && (
                          <p className="mt-2 text-[11px] text-muted-foreground">
                            {response.evidence_sufficiency}
                          </p>
                        )}

                        {/* Supporting evidence */}
                        {(response.supporting_evidence ?? []).length > 0 && (
                          <>
                            <div className="mt-6 flex items-center gap-2">
                              <Check aria-hidden="true" className="size-3.5 text-verification" />
                              <h3 className="text-sm font-semibold text-verification">
                                Supporting evidence
                              </h3>
                            </div>
                            <div className="mt-2 flex flex-col gap-2">
                              {(response.supporting_evidence ?? []).map((citation) => (
                                <button
                                  key={citation.pmid}
                                  type="button"
                                  onClick={() => setDrawerOpen(true)}
                                  className="flex items-start gap-3 rounded-lg border border-verification/20 p-3 text-left transition-colors hover:bg-verification/5"
                                >
                                  <FileText
                                    aria-hidden="true"
                                    className="mt-0.5 size-4 shrink-0 text-verification"
                                  />
                                  <span className="min-w-0">
                                    <span className="block text-xs font-semibold leading-5">
                                      {citation.title}
                                    </span>
                                    <span className="mt-1 block font-mono text-[10px] text-muted-foreground">
                                      PMID {citation.pmid}
                                    </span>
                                  </span>
                                  <ChevronRight
                                    aria-hidden="true"
                                    className="ml-auto mt-1 size-3.5 shrink-0 text-muted-foreground"
                                  />
                                </button>
                              ))}
                            </div>
                          </>
                        )}

                        {/* Conflicting evidence */}
                        {(response.conflicting_evidence ?? []).length > 0 && (
                          <>
                            <div className="mt-5 flex items-center gap-2">
                              <AlertTriangle aria-hidden="true" className="size-3.5 text-warning" />
                              <h3 className="text-sm font-semibold text-warning">
                                Conflicting evidence
                              </h3>
                            </div>
                            <div className="mt-2 flex flex-col gap-2">
                              {(response.conflicting_evidence ?? []).map((citation) => (
                                <button
                                  key={citation.pmid}
                                  type="button"
                                  onClick={() => setDrawerOpen(true)}
                                  className="flex items-start gap-3 rounded-lg border border-warning/20 p-3 text-left transition-colors hover:bg-warning/5"
                                >
                                  <FileText
                                    aria-hidden="true"
                                    className="mt-0.5 size-4 shrink-0 text-warning"
                                  />
                                  <span className="min-w-0">
                                    <span className="block text-xs font-semibold leading-5">
                                      {citation.title}
                                    </span>
                                    <span className="mt-1 block font-mono text-[10px] text-muted-foreground">
                                      PMID {citation.pmid}
                                    </span>
                                  </span>
                                  <ChevronRight
                                    aria-hidden="true"
                                    className="ml-auto mt-1 size-3.5 shrink-0 text-muted-foreground"
                                  />
                                </button>
                              ))}
                            </div>
                          </>
                        )}
                      </>
                    )}

                    {/* ── ABSTAIN state ────────────────────────────────── */}
                    {gateState === 'ABSTAIN' && (
                      <>
                        <div className="rounded-xl border border-warning/30 bg-warning/5 p-4">
                          <div className="flex items-center justify-between gap-3">
                            <div className="flex items-center gap-2 text-xs font-semibold text-warning">
                              <Ban aria-hidden="true" className="size-4 shrink-0" />
                              Insufficient Evidence — Cannot Answer
                              {riskBadge}
                            </div>

                            <button
                              type="button"
                              onClick={() => void copyAnswer()}
                              className="inline-flex items-center gap-1.5 rounded p-1.5 text-muted-foreground hover:bg-card"
                              aria-label="Copy answer"
                            >
                              <Copy aria-hidden="true" className="size-3.5" />
                              <span className="sr-only">
                                {copied ? 'Answer copied' : 'Copy answer'}
                              </span>
                            </button>
                          </div>

                          <p className="mt-3 text-sm leading-7 text-foreground">
                            {response.answer}
                          </p>

                          {response.abstention_reason &&
                            response.abstention_reason !== response.answer && (
                              <p className="mt-2 rounded-lg border border-warning/20 bg-card px-3 py-2 text-xs text-muted-foreground">
                                Gate detail: {response.abstention_reason}
                              </p>
                            )}

                          {(response.quarantined_count ?? 0) > 0 && (
                            <p className="mt-3 flex items-center gap-1.5 text-xs text-muted-foreground">
                              <AlertCircle aria-hidden="true" className="size-3.5 shrink-0" />
                              {response.quarantined_count} source(s) were excluded (retracted or flagged)
                            </p>
                          )}
                        </div>

                        {response.evidence_sufficiency && (
                          <p className="mt-2 text-[11px] text-muted-foreground">
                            {response.evidence_sufficiency}
                          </p>
                        )}
                      </>
                    )}

                    <EvidenceTelemetryPanel response={response} />

                    {response.claim_analysis && (
                      <ClaimIntelligencePanel
                        claimAnalysis={response.claim_analysis}
                        gateState={gateState}
                      />
                    )}
                  </motion.div>
                )
              })()}
            </AnimatePresence>
          </div>

          <div className="flex items-center justify-between border-t border-border px-6 py-3 text-[10px] font-mono uppercase tracking-[0.14em] text-muted-foreground">
            <span className="inline-flex items-center gap-1.5">
              <Clock3 aria-hidden="true" className="size-3" />
              Traceable by default
            </span>

            <span>Evidence set v0.3</span>
          </div>
        </section>
      </div>

      <EvidenceDrawer
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
        response={response}
      />
    </main>
  )
}

function formatClaimField(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return 'Not reported'
  const text = String(value).trim()
  return text.length > 0 ? text : 'Not reported'
}

function summarizePaperField(
  claims: ClinicalClaim[],
  selector: (claim: ClinicalClaim) => string | number | null | undefined
): string {
  const uniqueValues: string[] = []
  for (const claim of claims) {
    const raw = selector(claim)
    if (raw === null || raw === undefined) continue
    const text = String(raw).trim()
    if (text.length > 0 && !uniqueValues.includes(text)) {
      uniqueValues.push(text)
    }
  }
  return uniqueValues.length > 0 ? uniqueValues.join('; ') : 'Not reported'
}

function pubmedUrl(pmid: string): string {
  return `https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(pmid)}/`
}

function comparisonBadgeStyle(decision: string): string {
  switch (decision.toUpperCase()) {
    case 'CONSISTENT':
      return 'border-verification/30 bg-verification/10 text-verification'
    case 'CONFLICTING':
    case 'POTENTIAL_CONTRADICTION':
      return 'border-rose-500/30 bg-rose-500/10 text-rose-500'
    case 'DISCORDANT_FINDINGS':
      return 'border-warning/30 bg-warning/10 text-warning'
    case 'INCOMPARABLE':
    case 'INSUFFICIENT_CONTEXT':
    default:
      return 'border-border bg-muted text-muted-foreground'
  }
}

function formatComparisonBadgeLabel(decision: string, category?: string | null): string {
  const upper = decision.toUpperCase()
  if (upper === 'POTENTIAL_CONTRADICTION') return 'CONFLICTING · POTENTIAL CONTRADICTION'
  if (upper === 'DISCORDANT_FINDINGS') return 'CONFLICTING · DISCORDANT FINDINGS'
  if (category && category.toUpperCase() === 'CONFLICTING' && upper !== 'CONFLICTING') {
    return `CONFLICTING · ${upper}`
  }
  return upper
}

function directionBadgeStyle(direction: string | null | undefined): string {
  switch ((direction ?? '').toUpperCase()) {
    case 'BENEFICIAL':
      return 'bg-verification/15 text-verification'
    case 'HARMFUL':
      return 'bg-rose-500/15 text-rose-500'
    case 'NEUTRAL':
      return 'bg-muted text-muted-foreground'
    default:
      return 'bg-warning/15 text-warning'
  }
}

export function ClaimIntelligencePanel({
  claimAnalysis,
  gateState,
}: {
  claimAnalysis: ClaimAnalysis
  gateState: 'ANSWER' | 'CONFLICT' | 'ABSTAIN'
}) {
  const status = typeof claimAnalysis.status === 'string' ? claimAnalysis.status.toLowerCase() : ''
  const claims = Array.isArray(claimAnalysis.claims) ? claimAnalysis.claims : []
  const comparisons = Array.isArray(claimAnalysis.comparisons) ? claimAnalysis.comparisons : []
  const extractionStatus = Array.isArray(claimAnalysis.extraction_status)
    ? claimAnalysis.extraction_status
    : []

  const paperMap = new Map<
    string,
    { pmid: string; title: string; claims: ClinicalClaim[] }
  >()
  for (const claim of claims) {
    if (!claim || typeof claim !== 'object') continue
    const pmid = claim.source_pmid ? String(claim.source_pmid).trim() : ''
    const key = pmid || 'unknown'
    const existing = paperMap.get(key)
    if (existing) {
      existing.claims.push(claim)
    } else {
      paperMap.set(key, {
        pmid,
        title: claim.source_title ? String(claim.source_title).trim() : '',
        claims: [claim],
      })
    }
  }
  const papers = Array.from(paperMap.values())

  return (
    <section
      aria-label="Claim Intelligence"
      className="mt-7 rounded-xl border border-border bg-background/60 p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-3">
        <div className="flex items-center gap-2">
          <FlaskConical
            aria-hidden="true"
            className="size-4 shrink-0 text-evidence"
          />
          <div>
            <h3 className="text-sm font-semibold">Claim Intelligence</h3>
            <p className="text-[11px] text-muted-foreground">
              Structured per-paper claim extraction and cross-study comparison
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.08em] text-muted-foreground">
          {typeof claimAnalysis.documents_analyzed === 'number' && (
            <span>{claimAnalysis.documents_analyzed} paper(s)</span>
          )}
          {typeof claimAnalysis.claims_extracted === 'number' && (
            <span>• {claimAnalysis.claims_extracted} claim(s)</span>
          )}
        </div>
      </div>

      {status === 'skipped' && (
        <p className="mt-3 rounded-lg border border-border bg-muted/40 px-3 py-2.5 text-xs text-muted-foreground">
          {gateState === 'ABSTAIN'
            ? claimAnalysis.reason &&
              /abstain/i.test(claimAnalysis.reason)
              ? claimAnalysis.reason
              : `Claim extraction was not performed because the evidence gate abstained${
                  claimAnalysis.reason ? ` (${claimAnalysis.reason})` : '.'
                }`
            : claimAnalysis.reason || 'Claim extraction was skipped.'}
        </p>
      )}

      {status === 'failed' && (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-warning/30 bg-warning/5 px-3 py-2.5 text-xs text-warning">
          <AlertCircle aria-hidden="true" className="mt-0.5 size-3.5 shrink-0" />
          <span>
            {claimAnalysis.reason ||
              'Claim extraction could not be completed. Primary evidence results above remain unaffected.'}
          </span>
        </div>
      )}

      {status === 'partial' && (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-warning/30 bg-warning/5 px-3 py-2.5 text-xs text-warning">
          <AlertTriangle aria-hidden="true" className="mt-0.5 size-3.5 shrink-0" />
          <span>
            {claimAnalysis.reason ||
              'Partial extraction: claims were extracted from some retrieved papers, while others failed or were skipped.'}
          </span>
        </div>
      )}

      {status !== 'skipped' && status !== 'failed' && papers.length === 0 && (
        <p className="mt-3 rounded-lg border border-border bg-muted/40 px-3 py-2.5 text-xs text-muted-foreground">
          {claimAnalysis.reason ||
            'No extractable clinical claims were found in the analyzed abstracts.'}
        </p>
      )}

      {papers.length > 0 && (
        <div className="mt-4 flex flex-col gap-3">
          {papers.map((paper, paperIdx) => {
            const studyDesign = summarizePaperField(
              paper.claims,
              (c) => c.study_design
            )
            const sampleSize = summarizePaperField(
              paper.claims,
              (c) => c.sample_size
            )

            return (
              <div
                key={paper.pmid || `paper-${paperIdx}`}
                className="rounded-lg border border-border bg-card p-3"
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="min-w-0 flex-1">
                    {paper.pmid ? (
                      <a
                        href={pubmedUrl(paper.pmid)}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="font-mono text-xs font-semibold text-evidence hover:underline"
                      >
                        PMID {paper.pmid} ↗
                      </a>
                    ) : (
                      <span className="font-mono text-xs font-semibold text-muted-foreground">
                        PMID Not reported
                      </span>
                    )}
                    {paper.title && (
                      <p className="mt-0.5 text-xs font-medium leading-5 text-foreground">
                        {paper.title}
                      </p>
                    )}
                  </div>

                  <div className="flex flex-wrap gap-2 text-[11px] text-muted-foreground">
                    <span className="rounded border border-border bg-background px-2 py-0.5">
                      Design: {studyDesign}
                    </span>
                    <span className="rounded border border-border bg-background px-2 py-0.5">
                      Sample size: {sampleSize}
                    </span>
                  </div>
                </div>

                <div className="mt-3 flex flex-col gap-2">
                  {paper.claims.map((claim, claimIdx) => (
                    <div
                      key={`${paper.pmid || paperIdx}-claim-${claimIdx}`}
                      className="rounded-md border border-border/70 bg-background p-3 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-mono text-[10px] uppercase tracking-[0.08em] text-muted-foreground">
                          Claim {claimIdx + 1}
                        </span>
                        <span
                          className={`inline-flex items-center rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${directionBadgeStyle(
                            claim.effect_direction
                          )}`}
                        >
                          {formatClaimField(claim.effect_direction)}
                        </span>
                      </div>

                      <dl className="mt-2 grid grid-cols-1 gap-x-4 gap-y-1.5 sm:grid-cols-2">
                        <div>
                          <dt className="text-[10px] uppercase tracking-wide text-muted-foreground">
                            Intervention
                          </dt>
                          <dd className="text-foreground">
                            {formatClaimField(claim.intervention)}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[10px] uppercase tracking-wide text-muted-foreground">
                            Comparator
                          </dt>
                          <dd className="text-foreground">
                            {formatClaimField(claim.comparator)}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[10px] uppercase tracking-wide text-muted-foreground">
                            Population
                          </dt>
                          <dd className="text-foreground">
                            {formatClaimField(claim.population)}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[10px] uppercase tracking-wide text-muted-foreground">
                            Outcome
                          </dt>
                          <dd className="text-foreground">
                            {formatClaimField(claim.outcome)}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[10px] uppercase tracking-wide text-muted-foreground">
                            Effect measure / CI / p-value
                          </dt>
                          <dd className="text-foreground">
                            {formatClaimField(claim.effect_measure)} | CI:{' '}
                            {formatClaimField(claim.confidence_interval)} | p:{' '}
                            {formatClaimField(claim.p_value)}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[10px] uppercase tracking-wide text-muted-foreground">
                            Timepoint
                          </dt>
                          <dd className="text-foreground">
                            {formatClaimField(claim.timepoint)}
                          </dd>
                        </div>
                      </dl>

                      <div className="mt-2 border-t border-border/60 pt-2">
                        <span className="text-[10px] uppercase tracking-wide text-muted-foreground">
                          Supporting text:{' '}
                        </span>
                        <span className="text-foreground/90">
                          {formatClaimField(claim.supporting_text)}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )
          })}
        </div>
      )}

      {comparisons.length > 0 && (
        <div className="mt-4 border-t border-border pt-4">
          <div className="flex items-center gap-2">
            <Scale aria-hidden="true" className="size-3.5 text-evidence" />
            <h4 className="text-xs font-semibold">Cross-paper comparisons</h4>
          </div>

          <div className="mt-2.5 flex flex-col gap-2">
            {comparisons.map((comp: ClaimComparison, idx: number) => {
              if (!comp || typeof comp !== 'object') return null
              const pmidA = comp.source_a?.pmid
                ? String(comp.source_a.pmid).trim()
                : ''
              const pmidB = comp.source_b?.pmid
                ? String(comp.source_b.pmid).trim()
                : ''
              const decision = comp.comparison?.decision || 'INSUFFICIENT_CONTEXT'
              const category = comp.comparison?.category
              const rawReasons: unknown = comp.comparison?.reasons
              const reasons = Array.isArray(rawReasons)
                ? rawReasons.map((r) => String(r)).filter(Boolean)
                : typeof rawReasons === 'string' && rawReasons.trim()
                  ? [rawReasons.trim()]
                  : []

              return (
                <div
                  key={`${pmidA}-${pmidB}-${idx}`}
                  className="rounded-lg border border-border bg-card p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                      {pmidA ? (
                        <a
                          href={pubmedUrl(pmidA)}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-evidence hover:underline"
                        >
                          PMID {pmidA}
                        </a>
                      ) : (
                        <span className="text-muted-foreground">Unknown PMID</span>
                      )}
                      <span className="text-muted-foreground">vs</span>
                      {pmidB ? (
                        <a
                          href={pubmedUrl(pmidB)}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-evidence hover:underline"
                        >
                          PMID {pmidB}
                        </a>
                      ) : (
                        <span className="text-muted-foreground">Unknown PMID</span>
                      )}
                    </div>

                    <span
                      className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${comparisonBadgeStyle(
                        decision
                      )}`}
                    >
                      {formatComparisonBadgeLabel(decision, category)}
                    </span>
                  </div>

                  {reasons.length > 0 && (
                    <p className="mt-2 text-muted-foreground">
                      {reasons.join(' ')}
                    </p>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {status !== 'skipped' &&
        status !== 'failed' &&
        papers.length >= 2 &&
        comparisons.length === 0 && (
          <p className="mt-3 text-xs text-muted-foreground">
            No cross-paper claim pairs were generated for comparison.
          </p>
        )}

      {extractionStatus.some((s) => s.status === 'failed' || s.status === 'skipped') &&
        status === 'partial' && (
          <div className="mt-3 text-[11px] text-muted-foreground">
            Per-paper status:{' '}
            {extractionStatus
              .map(
                (s) =>
                  `PMID ${s.pmid || 'unknown'}: ${s.status}${
                    s.error || s.reason ? ` (${s.error || s.reason})` : ''
                  }`
              )
              .join(' • ')}
          </div>
        )}

      <p className="mt-4 border-t border-border/70 pt-3 text-[11px] leading-4 text-muted-foreground">
        Disclaimer: Structured claims and comparisons are extracted by a local
        LLM, may contain errors or omissions, are not clinically validated, and
        are intended strictly for research use—not clinical advice.
      </p>
    </section>
  )
}

function EvidenceDrawer({
  open,
  onClose,
  response,
}: {
  open: boolean
  onClose: () => void
  response: QueryResponse | null
}) {
  const closeButtonRef = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    if (!open) return

    closeButtonRef.current?.focus()

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose()
    }

    window.addEventListener('keydown', handleKeyDown)

    return () =>
      window.removeEventListener('keydown', handleKeyDown)
  }, [onClose, open])

  const records =
    response?.citations.map((citation, index) => ({
      rank: citation.rank ?? index + 1,
      title: citation.title,
      pmid: citation.pmid,
      abstract: citation.abstract,
      score: citation.score ?? 0,
    })) ?? []

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.button
            type="button"
            aria-label="Close evidence drawer"
            onClick={onClose}
            className="fixed inset-0 z-40 cursor-default bg-primary/15 backdrop-blur-[1px]"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
          />

          <motion.aside
            role="dialog"
            aria-modal="true"
            aria-labelledby="evidence-drawer-title"
            className="fixed inset-y-0 right-0 z-50 flex w-full max-w-md flex-col border-l border-border bg-card shadow-2xl"
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{
              type: 'spring',
              damping: 28,
              stiffness: 260,
            }}
          >
            <div className="flex items-start justify-between border-b border-border p-5">
              <div>
                <p className="font-mono text-[10px] uppercase tracking-[0.18em] text-evidence">
                  Evidence rail
                </p>

                <h2
                  id="evidence-drawer-title"
                  className="mt-1 text-lg font-semibold"
                >
                  Retrieved sources
                </h2>

                <p className="mt-1 text-xs text-muted-foreground">
                  Ranked and traceable references
                </p>
              </div>

              <button
                ref={closeButtonRef}
                type="button"
                onClick={onClose}
                className="rounded-lg p-2 text-muted-foreground hover:bg-muted hover:text-foreground"
                aria-label="Close evidence drawer"
              >
                <X aria-hidden="true" className="size-4" />
              </button>
            </div>

            <div className="flex flex-col gap-3 overflow-y-auto p-5">
              {records.map((record) => (
                <article
                  key={record.pmid}
                  className="rounded-xl border border-border bg-background p-4"
                >
                  <div className="flex items-center justify-between gap-3">
                    <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
                      Rank {record.rank} /{' '}
                      {response?.score_scale
                        ? response.score_scale.replaceAll('_', ' ')
                        : 'reranked'}
                    </span>

                    <span className="rounded-full bg-verification/10 px-2 py-1 font-mono text-[10px] text-verification">
                      Relevance {record.score.toFixed(2)}
                    </span>
                  </div>

                  <h3 className="mt-3 text-sm font-semibold leading-5">
                    {record.title}
                  </h3>

                  <p className="mt-2 text-xs leading-5 text-muted-foreground">
                    {record.abstract}
                  </p>

                  <div className="mt-3 flex items-center justify-between font-mono text-[10px] text-muted-foreground">
                    <span>PMID {record.pmid}</span>
                    <span>PubMed</span>
                  </div>
                </article>
              ))}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  )
}

function fmtOptScore(val: number | null | undefined, digits = 3): string {
  if (typeof val !== 'number' || !Number.isFinite(val)) return '—'
  return val.toFixed(digits)
}

export function EvidenceTelemetryPanel({
  response,
}: {
  response: QueryResponse
}) {
  const [showRetrieval, setShowRetrieval] = useState(false)
  const [showDiagnostics, setShowDiagnostics] = useState(false)

  const hasTelemetry =
    Boolean(response.reason_codes?.length) ||
    Boolean(response.eligibility_counts) ||
    Boolean(response.retrieval_breakdown?.length) ||
    Boolean(response.decision_trace?.length) ||
    Boolean(response.applicability) ||
    Boolean(response.provenance)

  if (!hasTelemetry) return null

  const counts = response.eligibility_counts
  const reasonCodes = response.reason_codes ?? []
  const breakdown = response.retrieval_breakdown ?? []
  const trace = response.decision_trace ?? []
  const appSources = response.applicability?.sources ?? []
  const provSources = response.provenance?.sources ?? []

  return (
    <section
      aria-label="Evidence Gate Telemetry and Retrieval Breakdown"
      className="mt-6 rounded-xl border border-border bg-background/60 p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-3">
        <div className="flex items-center gap-2">
          <ShieldCheck
            aria-hidden="true"
            className="size-4 shrink-0 text-evidence"
          />
          <div>
            <h3 className="text-sm font-semibold">
              Evidence Verification Telemetry
            </h3>
            <p className="text-[11px] text-muted-foreground">
              Eligibility accounting, score scale ({response.score_scale || 'unspecified'} — relevance only, not clinical probability), and provenance
            </p>
          </div>
        </div>

        {response.applicability?.enforcement_mode && (
          <span className="rounded-full border border-border bg-card px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-[0.08em] text-muted-foreground">
            Applicability: {response.applicability.enforcement_mode}
          </span>
        )}
      </div>

      {counts && (
        <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-6">
          {[
            ['Retrieved', counts.retrieved],
            ['Valid', counts.valid],
            ['Eligible', counts.eligible],
            ['Quorum', counts.quorum],
            ['Quarantined', counts.quarantined],
            ['Ineligible', counts.ineligible],
          ].map(([label, value]) => (
            <div
              key={String(label)}
              className="rounded-lg border border-border bg-card px-2.5 py-2"
            >
              <p className="font-mono text-[9px] uppercase tracking-[0.12em] text-muted-foreground">
                {label}
              </p>
              <p className="mt-0.5 font-mono text-sm font-semibold text-foreground">
                {value}
              </p>
            </div>
          ))}
        </div>
      )}

      {breakdown.length > 0 && (
        <div className="mt-3 rounded-lg border border-border bg-card">
          <button
            type="button"
            onClick={() => setShowRetrieval((cur) => !cur)}
            aria-expanded={showRetrieval}
            className="flex w-full items-center justify-between gap-2 px-3 py-2.5 text-left text-xs font-semibold hover:bg-muted/40"
          >
            <span>
              Retrieval Breakdown — BM25, Dense, RRF &amp; Reranking ({breakdown.length})
            </span>
            <ChevronRight
              aria-hidden="true"
              className={`size-3.5 text-muted-foreground transition-transform ${
                showRetrieval ? 'rotate-90' : ''
              }`}
            />
          </button>

          {showRetrieval && (
            <div className="overflow-x-auto border-t border-border px-3 py-2.5">
              <table className="w-full min-w-[540px] border-collapse text-left text-[11px]">
                <thead>
                  <tr className="border-b border-border font-mono text-[9px] uppercase tracking-[0.1em] text-muted-foreground">
                    <th className="py-1.5 pr-2">Source</th>
                    <th className="py-1.5 pr-2">BM25</th>
                    <th className="py-1.5 pr-2">Dense</th>
                    <th className="py-1.5 pr-2">RRF</th>
                    <th className="py-1.5 pr-2">Rerank</th>
                    <th className="py-1.5">Scale</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border/70">
                  {breakdown.map((row, idx) => (
                    <tr key={`${row.source_id}-${idx}`}>
                      <td className="py-2 pr-2">
                        <span className="block font-mono text-[10px] text-evidence">
                          {row.pmid || row.source_id}
                        </span>
                        <span className="line-clamp-1 text-foreground">
                          {row.title}
                        </span>
                      </td>
                      <td className="py-2 pr-2 font-mono text-muted-foreground">
                        {fmtOptScore(row.bm25_score, 2)}
                        {row.bm25_rank ? ` (#${row.bm25_rank})` : ''}
                      </td>
                      <td className="py-2 pr-2 font-mono text-muted-foreground">
                        {fmtOptScore(row.dense_score, 3)}
                        {row.dense_rank ? ` (#${row.dense_rank})` : ''}
                      </td>
                      <td className="py-2 pr-2 font-mono text-muted-foreground">
                        {fmtOptScore(row.rrf_score, 3)}
                      </td>
                      <td className="py-2 pr-2 font-mono font-semibold text-foreground">
                        {fmtOptScore(row.rerank_score, 3)}
                        {row.rerank_rank ? ` (#${row.rerank_rank})` : ''}
                      </td>
                      <td className="py-2 font-mono text-[10px] text-muted-foreground">
                        {row.score_scale || response.score_scale || '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {(reasonCodes.length > 0 ||
        appSources.length > 0 ||
        provSources.length > 0 ||
        trace.length > 0) && (
        <div className="mt-2.5 rounded-lg border border-border bg-card">
          <button
            type="button"
            onClick={() => setShowDiagnostics((cur) => !cur)}
            aria-expanded={showDiagnostics}
            className="flex w-full items-center justify-between gap-2 px-3 py-2.5 text-left text-xs font-semibold hover:bg-muted/40"
          >
            <span>
              Reason Codes, Applicability, Provenance &amp; Decision Trace ({reasonCodes.length} codes)
            </span>
            <ChevronRight
              aria-hidden="true"
              className={`size-3.5 text-muted-foreground transition-transform ${
                showDiagnostics ? 'rotate-90' : ''
              }`}
            />
          </button>

          {showDiagnostics && (
            <div className="space-y-4 border-t border-border p-3 text-xs">
              {reasonCodes.length > 0 && (
                <div>
                  <p className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
                    Reason Codes
                  </p>
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {reasonCodes.map((code) => (
                      <span
                        key={code}
                        className="rounded-md border border-border bg-muted/60 px-2 py-0.5 font-mono text-[10px] text-foreground"
                      >
                        {code}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {provSources.length > 0 && (
                <div>
                  <p className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
                    Source Provenance &amp; Applicability
                  </p>
                  <div className="mt-1.5 space-y-1.5">
                    {provSources.map((prov) => {
                      const app = appSources.find((a) => a.source_id === prov.source_id)
                      return (
                        <div
                          key={prov.source_id}
                          className="flex flex-wrap items-center justify-between gap-2 rounded border border-border bg-background/60 px-2.5 py-2 text-[11px]"
                        >
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-mono font-semibold text-evidence">
                              {prov.source_id}
                            </span>
                            <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px]">
                              {prov.status}
                            </span>
                            <span>
                              Year: {prov.publication_year ?? 'Unknown'}{' '}
                              {prov.year_verified ? '(verified)' : '(unverified)'}
                            </span>
                            <span>· {prov.study_type || 'Unknown design'}</span>
                            {app && (
                              <span>
                                · {app.population || app.legacy_tier || 'UNKNOWN'} /{' '}
                                {app.human_subject_status || 'UNKNOWN'}
                              </span>
                            )}
                          </div>
                          <div className="flex flex-wrap gap-1 font-mono text-[10px]">
                            {prov.is_retracted && (
                              <span className="rounded bg-rose-500/15 px-1.5 py-0.5 text-rose-600">
                                RETRACTED
                              </span>
                            )}
                            {prov.expression_of_concern && (
                              <span className="rounded bg-warning/15 px-1.5 py-0.5 text-warning">
                                EXPRESSION OF CONCERN
                              </span>
                            )}
                            {!prov.retraction_verified && (
                              <span className="rounded bg-muted px-1.5 py-0.5 text-muted-foreground">
                                Retraction unverified ({prov.retraction_source || 'none'})
                              </span>
                            )}
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}

              {trace.length > 0 && (
                <div>
                  <p className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
                    Decision Trace ({trace.length} steps)
                  </p>
                  <ol className="mt-1.5 space-y-1">
                    {trace.map((step, idx) => (
                      <li
                        key={`${step.stage}-${idx}`}
                        className="rounded border border-border/70 bg-background/50 px-2.5 py-1.5 text-[11px]"
                      >
                        <span className="font-mono text-[10px] font-semibold uppercase text-evidence">
                          {step.stage}
                        </span>{' '}
                        <span className="font-mono text-[10px] text-muted-foreground">
                          [{step.outcome}]
                        </span>{' '}
                        <span className="text-foreground">{step.detail}</span>
                      </li>
                    ))}
                  </ol>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  )
}