'use client'

import { useCallback, useEffect, useState } from 'react'
import {
  AlertCircle,
  BarChart3,
  CheckCircle2,
  FlaskConical,
  LoaderCircle,
  Play,
  RefreshCw,
  ShieldCheck,
} from 'lucide-react'
import { getEvaluationReports, runSafeEvaluation } from '@/src/services/api'
import type { EvaluationReportsResponse, EvaluationRunResponse } from '@/src/types/api'

function num(obj: unknown, fallback = '—'): string {
  if (typeof obj === 'number' && Number.isFinite(obj)) {
    return Number.isInteger(obj) ? String(obj) : obj.toFixed(4)
  }
  return fallback
}

function asRec(val: unknown): Record<string, unknown> {
  return val && typeof val === 'object' ? (val as Record<string, unknown>) : {}
}

export function EvaluationDashboard() {
  const [reports, setReports] = useState<EvaluationReportsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [runningKind, setRunningKind] = useState<'synthetic_benchmark' | 'synthetic_retrieval' | null>(null)
  const [includeAblations, setIncludeAblations] = useState(false)
  const [runError, setRunError] = useState<string | null>(null)
  const [liveRun, setLiveRun] = useState<EvaluationRunResponse | null>(null)

  const loadReports = useCallback(async () => {
    try {
      setLoading(true)
      setError(null)
      const data = await getEvaluationReports()
      setReports(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load evaluation reports.')
      setReports(null)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadReports()
  }, [loadReports])

  async function triggerRun(kind: 'synthetic_benchmark' | 'synthetic_retrieval') {
    try {
      setRunningKind(kind)
      setRunError(null)
      const res = await runSafeEvaluation({ kind, include_ablations: includeAblations })
      setLiveRun(res)
    } catch (err) {
      setRunError(err instanceof Error ? err.message : 'Evaluation run failed.')
    } finally {
      setRunningKind(null)
    }
  }

  const synth = asRec(reports?.synthetic_benchmarks)
  const p11 = asRec(synth.phase11_synthetic_benchmark)
  const p11Agg = asRec(p11.aggregate_metrics)
  const p11Dec = asRec(p11Agg.decision_metrics)
  const p11Conf = asRec(p11Agg.conflict_metrics)
  const p11Meta = asRec(p11.metadata)
  const p11Cats = asRec(p11.per_category_breakdown)

  const synthRet = asRec(synth.synthetic_retrieval_qrels)
  const synthRetMethods = asRec(synthRet.methods)

  const human = asRec(reports?.human_relevance_assessments)
  const b5Ret = asRec(human.batch5_pooled_retrieval)
  const b5Strict = asRec(b5Ret.medcpt_recorded_strict_relevant_only)
  const b5Lenient = asRec(b5Ret.medcpt_recorded_relevant_or_partial)
  const b5Def = asRec(human.batch5_evidence_default_policy)
  const b5Logit = asRec(human.batch5_evidence_logit_mode)

  const realExp = asRec(reports?.real_corpus_experiments)

  return (
    <main className="mx-auto max-w-7xl px-5 py-10 lg:px-8 lg:py-12">
      <header className="flex flex-col gap-5 border-b border-border pb-6 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="inline-flex items-center gap-1.5 font-mono text-xs uppercase tracking-[0.18em] text-evidence">
            <BarChart3 className="size-3.5" aria-hidden="true" />
            Evaluation &amp; Benchmarks
          </p>
          <h1 className="mt-3 text-[2.3rem] font-semibold tracking-tight sm:text-[2.8rem]">
            Evaluation Dashboard
          </h1>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-muted-foreground">
            Inspect stored verification benchmarks, human pooled relevance diagnostics, and real-corpus pilot status — strictly separated so synthetic scores are never mistaken for clinical validation.
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadReports()}
          className="inline-flex items-center gap-2 self-start rounded-lg border border-border bg-card px-3.5 py-2.5 text-xs font-semibold hover:bg-muted lg:self-auto"
        >
          <RefreshCw className={`size-3.5 ${loading ? 'animate-spin' : ''}`} aria-hidden="true" />
          Reload Reports
        </button>
      </header>

      {/* Scientific Disclaimers */}
      <section className="mt-6 rounded-xl border border-warning/25 bg-warning/5 p-4 text-xs text-foreground">
        <p className="font-mono text-[10px] font-semibold uppercase tracking-[0.14em] text-warning">
          Methodological &amp; Clinical Boundaries
        </p>
        <ul className="mt-2 list-disc space-y-1 pl-4 text-muted-foreground">
          {(reports?.scientific_disclaimers ?? [
            'Synthetic benchmark results verify software logic and safety invariants only; they do not prove clinical efficacy or safety.',
            'Human Batch 5 annotations measure topical relevance within 5-document candidate pools rather than full-corpus PubMed recall or medical accuracy.',
          ]).map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </section>

      {loading && (
        <div className="flex items-center justify-center gap-2 py-16 text-sm text-muted-foreground">
          <LoaderCircle className="size-4 animate-spin text-evidence" aria-hidden="true" />
          Loading evaluation reports...
        </div>
      )}

      {!loading && error && (
        <div className="mt-6 flex items-center justify-between gap-4 rounded-xl border border-warning/30 bg-warning/5 p-5 text-sm text-warning">
          <span className="flex items-center gap-2">
            <AlertCircle className="size-4 shrink-0" aria-hidden="true" />
            {error}
          </span>
          <button
            type="button"
            onClick={() => void loadReports()}
            className="rounded-lg border border-border bg-card px-3 py-1.5 text-xs font-semibold text-foreground"
          >
            Retry
          </button>
        </div>
      )}

      {!loading && !error && reports && (
        <div className="mt-8 space-y-8">
          {/* Interactive Safe Synthetic Evaluation Runner */}
          <section className="rounded-2xl border border-border bg-card p-6 shadow-soft" aria-label="Safe Evaluation Runner">
            <div className="flex flex-wrap items-start justify-between gap-4 border-b border-border pb-4">
              <div>
                <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-evidence">
                  POST /evaluation/run · Deterministic In-Memory
                </p>
                <h2 className="mt-1 text-lg font-semibold">Run Supported Synthetic Evaluation</h2>
                <p className="mt-1 text-xs text-muted-foreground">
                  Executes bounded deterministic synthetic benchmarks in memory without modifying disk reports.
                </p>
              </div>

              <label className="inline-flex items-center gap-2 text-xs text-muted-foreground">
                <input
                  type="checkbox"
                  checked={includeAblations}
                  onChange={(e) => setIncludeAblations(e.target.checked)}
                />
                Include single-factor ablations (benchmark)
              </label>
            </div>

            <div className="mt-4 flex flex-wrap gap-3">
              <button
                type="button"
                disabled={runningKind !== null}
                onClick={() => void triggerRun('synthetic_benchmark')}
                className="inline-flex items-center gap-2 rounded-lg bg-primary px-4 py-2 text-xs font-semibold text-primary-foreground disabled:opacity-40"
              >
                {runningKind === 'synthetic_benchmark' ? (
                  <LoaderCircle className="size-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Play className="size-3.5" aria-hidden="true" />
                )}
                Run Synthetic Decision Benchmark (41 scenarios)
              </button>

              <button
                type="button"
                disabled={runningKind !== null}
                onClick={() => void triggerRun('synthetic_retrieval')}
                className="inline-flex items-center gap-2 rounded-lg border border-border bg-background px-4 py-2 text-xs font-semibold hover:bg-muted disabled:opacity-40"
              >
                {runningKind === 'synthetic_retrieval' ? (
                  <LoaderCircle className="size-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Play className="size-3.5" aria-hidden="true" />
                )}
                Run Synthetic Retrieval QRELs (12 queries)
              </button>
            </div>

            {runError && (
              <p className="mt-3 text-xs text-warning">{runError}</p>
            )}

            {liveRun && (
              <div className="mt-4 rounded-xl border border-verification/30 bg-verification/5 p-4 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2 font-semibold text-verification">
                  <span className="inline-flex items-center gap-1.5">
                    <CheckCircle2 className="size-4" aria-hidden="true" />
                    LIVE IN-MEMORY SYNTHETIC RUN · {liveRun.evaluation_kind}
                  </span>
                  <span className="rounded border border-amber-600/30 bg-amber-500/10 px-2 py-0.5 font-mono text-[10px] uppercase text-amber-800">
                    Synthetic Software Test Only
                  </span>
                </div>

                {liveRun.evaluation_kind === 'synthetic_benchmark' && liveRun.aggregate_metrics && (
                  <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
                    <div className="rounded border border-border bg-card p-2.5">
                      <span className="text-[10px] text-muted-foreground">Decision Accuracy</span>
                      <p className="font-mono text-sm font-semibold">
                        {num(asRec(liveRun.aggregate_metrics.decision_metrics).accuracy)}
                      </p>
                    </div>
                    <div className="rounded border border-border bg-card p-2.5">
                      <span className="text-[10px] text-muted-foreground">False Acceptance Rate</span>
                      <p className="font-mono text-sm font-semibold">
                        {num(asRec(liveRun.aggregate_metrics.decision_metrics).false_acceptance_rate)}
                      </p>
                    </div>
                    <div className="rounded border border-border bg-card p-2.5">
                      <span className="text-[10px] text-muted-foreground">Conflict F1</span>
                      <p className="font-mono text-sm font-semibold">
                        {num(asRec(liveRun.aggregate_metrics.conflict_metrics).conflict_f1)}
                      </p>
                    </div>
                    <div className="rounded border border-border bg-card p-2.5">
                      <span className="text-[10px] text-muted-foreground">Invariants Rate</span>
                      <p className="font-mono text-sm font-semibold">
                        {num(liveRun.aggregate_metrics.eligibility_invariant_rate)}
                      </p>
                    </div>
                  </div>
                )}

                {liveRun.evaluation_kind === 'synthetic_retrieval' && liveRun.methods && (
                  <div className="mt-3 overflow-x-auto">
                    <table className="w-full border-collapse text-left text-[11px]">
                      <thead>
                        <tr className="border-b border-border font-mono text-[9px] uppercase text-muted-foreground">
                          <th className="py-1 pr-3">Method</th>
                          <th className="py-1 pr-3">MRR</th>
                          <th className="py-1 pr-3">Recall@5</th>
                          <th className="py-1 pr-3">Precision@5</th>
                          <th className="py-1">nDCG@5</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-border/70">
                        {Object.entries(liveRun.methods).map(([mName, mVal]) => {
                          const mv = asRec(mVal)
                          return (
                            <tr key={mName}>
                              <td className="py-1.5 pr-3 font-mono font-semibold">{mName}</td>
                              <td className="py-1.5 pr-3 font-mono">{num(mv.mrr)}</td>
                              <td className="py-1.5 pr-3 font-mono">{num(asRec(mv.recall_at_k)['5'])}</td>
                              <td className="py-1.5 pr-3 font-mono">{num(asRec(mv.precision_at_k)['5'])}</td>
                              <td className="py-1.5 font-mono">{num(asRec(mv.ndcg_at_k)['5'])}</td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </section>

          {/* 1. Synthetic Benchmarks */}
          <section className="rounded-2xl border border-border bg-card p-6 shadow-soft" aria-label="Synthetic Benchmarks">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-4">
              <div className="flex items-center gap-2">
                <FlaskConical className="size-4 text-evidence" aria-hidden="true" />
                <h2 className="text-lg font-semibold">1. Synthetic Benchmarks</h2>
              </div>
              <span className="rounded-full border border-amber-600/30 bg-amber-500/10 px-2.5 py-0.5 font-mono text-[10px] uppercase text-amber-800">
                Researcher-Defined Synthetic Ground Truth
              </span>
            </div>

            {Object.keys(p11).length > 0 ? (
              <>
                <div className="mt-4 grid gap-3 sm:grid-cols-5">
                  <div className="rounded-xl border border-border bg-background p-3.5">
                    <p className="font-mono text-[10px] uppercase text-muted-foreground">Scenarios Scored</p>
                    <p className="mt-1 font-mono text-xl font-semibold">
                      {num(asRec(p11Meta.scenario_counts).scored_cases)} / {num(asRec(p11Meta.scenario_counts).total_cases)}
                    </p>
                  </div>
                  <div className="rounded-xl border border-border bg-background p-3.5">
                    <p className="font-mono text-[10px] uppercase text-muted-foreground">Decision Accuracy</p>
                    <p className="mt-1 font-mono text-xl font-semibold text-verification">{num(p11Dec.accuracy)}</p>
                  </div>
                  <div className="rounded-xl border border-border bg-background p-3.5">
                    <p className="font-mono text-[10px] uppercase text-muted-foreground">Macro F1</p>
                    <p className="mt-1 font-mono text-xl font-semibold">{num(p11Dec.macro_f1)}</p>
                  </div>
                  <div className="rounded-xl border border-border bg-background p-3.5">
                    <p className="font-mono text-[10px] uppercase text-muted-foreground">False Acceptance</p>
                    <p className="mt-1 font-mono text-xl font-semibold">{num(p11Dec.false_acceptance_rate)}</p>
                  </div>
                  <div className="rounded-xl border border-border bg-background p-3.5">
                    <p className="font-mono text-[10px] uppercase text-muted-foreground">Conflict F1</p>
                    <p className="mt-1 font-mono text-xl font-semibold">{num(p11Conf.conflict_f1)}</p>
                  </div>
                </div>

                {Object.keys(p11Cats).length > 0 && (
                  <div className="mt-4">
                    <p className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
                      Categories Covered ({Object.keys(p11Cats).length})
                    </p>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {Object.entries(p11Cats).map(([cat, stats]) => (
                        <span
                          key={cat}
                          className="rounded-md border border-border bg-muted/50 px-2 py-1 font-mono text-[10px]"
                        >
                          {cat}: {num(asRec(stats).correct)}/{num(asRec(stats).scored_cases ?? asRec(stats).total_cases)}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <p className="mt-4 text-xs text-muted-foreground">
                No Phase 11 synthetic benchmark JSON found on disk. Use the live runner above to execute it.
              </p>
            )}

            {Object.keys(synthRetMethods).length > 0 && (
              <div className="mt-6 border-t border-border pt-4">
                <h3 className="text-sm font-semibold">Synthetic Retrieval QRELs Comparison (12 queries / 24 docs)</h3>
                <div className="mt-2 overflow-x-auto">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-border font-mono text-[10px] uppercase text-muted-foreground">
                        <th className="py-1.5 pr-4">Retriever</th>
                        <th className="py-1.5 pr-4">MRR</th>
                        <th className="py-1.5 pr-4">Recall@1</th>
                        <th className="py-1.5 pr-4">Recall@5</th>
                        <th className="py-1.5 pr-4">Precision@5</th>
                        <th className="py-1.5">nDCG@5</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-border/70">
                      {Object.entries(synthRetMethods).map(([mName, mVal]) => {
                        const mv = asRec(mVal)
                        return (
                          <tr key={mName}>
                            <td className="py-2 pr-4 font-mono font-medium">{mName}</td>
                            <td className="py-2 pr-4 font-mono">{num(mv.mrr)}</td>
                            <td className="py-2 pr-4 font-mono">{num(asRec(mv.recall_at_k)['1'])}</td>
                            <td className="py-2 pr-4 font-mono">{num(asRec(mv.recall_at_k)['5'])}</td>
                            <td className="py-2 pr-4 font-mono">{num(asRec(mv.precision_at_k)['5'])}</td>
                            <td className="py-2 font-mono">{num(asRec(mv.ndcg_at_k)['5'])}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>

          {/* 2. Human Pooled Relevance Assessments */}
          <section className="rounded-2xl border border-border bg-card p-6 shadow-soft" aria-label="Human Relevance Assessments">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-4">
              <div className="flex items-center gap-2">
                <ShieldCheck className="size-4 text-verification" aria-hidden="true" />
                <h2 className="text-lg font-semibold">2. Human-Annotated Pooled Relevance Assessments (Batch 5)</h2>
              </div>
              <span className="rounded-full border border-verification/30 bg-verification/10 px-2.5 py-0.5 font-mono text-[10px] uppercase text-verification">
                20 Queries × 5 MedCPT-Pooled PubMed Docs
              </span>
            </div>

            {Object.keys(b5Ret).length > 0 ? (
              <>
                <div className="mt-4 grid gap-3 sm:grid-cols-4">
                  <div className="rounded-xl border border-border bg-background p-3.5">
                    <p className="font-mono text-[10px] uppercase text-muted-foreground">MedCPT MRR (N=18)</p>
                    <p className="mt-1 font-mono text-xl font-semibold">{num(b5Strict.mrr)}</p>
                  </div>
                  <div className="rounded-xl border border-border bg-background p-3.5">
                    <p className="font-mono text-[10px] uppercase text-muted-foreground">Pool Recall@5 (N=18)</p>
                    <p className="mt-1 font-mono text-xl font-semibold">{num(asRec(b5Strict.recall_at_k)['5'])}</p>
                  </div>
                  <div className="rounded-xl border border-border bg-background p-3.5">
                    <p className="font-mono text-[10px] uppercase text-muted-foreground">Precision@5 (N=20)</p>
                    <p className="mt-1 font-mono text-xl font-semibold">{num(asRec(b5Strict.precision_at_k)['5'])}</p>
                  </div>
                  <div className="rounded-xl border border-border bg-background p-3.5">
                    <p className="font-mono text-[10px] uppercase text-muted-foreground">Graded nDCG@5 (N=20)</p>
                    <p className="mt-1 font-mono text-xl font-semibold">{num(asRec(b5Strict.ndcg_at_k)['5'])}</p>
                  </div>
                </div>

                <div className="mt-4 grid gap-3 sm:grid-cols-2">
                  <div className="rounded-xl border border-border bg-background p-4 text-xs">
                    <p className="font-semibold">Lenient Ranking (Relevant or Partially Relevant)</p>
                    <p className="mt-1 font-mono text-muted-foreground">
                      MRR={num(b5Lenient.mrr)} · Precision@5={num(asRec(b5Lenient.precision_at_k)['5'])} · nDCG@5={num(asRec(b5Lenient.ndcg_at_k)['5'])}
                    </p>
                  </div>
                  <div className="rounded-xl border border-border bg-background p-4 text-xs">
                    <p className="font-semibold">Exploratory Gate Topical-Proxy Decisions</p>
                    <p className="mt-1 font-mono text-muted-foreground">
                      Default: ANSWER {num(asRec(b5Def.gate_decision_counts).ANSWER)} / ABSTAIN {num(asRec(b5Def.gate_decision_counts).ABSTAIN)} (ProxyAcc {num(asRec(b5Def.topical_proxy_classification).accuracy)})
                      {Object.keys(b5Logit).length > 0 && ` · Logit mode: ANSWER ${num(asRec(b5Logit.gate_decision_counts).ANSWER)} / ABSTAIN ${num(asRec(b5Logit.gate_decision_counts).ABSTAIN)}`}
                    </p>
                  </div>
                </div>

                <p className="mt-4 rounded-lg border border-border bg-muted/40 p-3 text-xs leading-5 text-muted-foreground">
                  <strong>Dataset limitations:</strong> Each Batch 5 query contains only its top-5 pooled documents; Precision@5 (`0.45`) equals dataset prevalence (`45 / 100` strict Relevant) and Pool Recall@5 (`1.0`) is bounded to that 5-doc pool rather than full 39,994-abstract recall. `MRR`/`Recall@K` (`N=18`) exclude 2 queries lacking strict Relevant labels while `Precision@K`/`nDCG@K` evaluate all `20` queries.
                </p>
              </>
            ) : (
              <p className="mt-4 text-xs text-muted-foreground">
                No Batch 5 evaluation report loaded from disk.
              </p>
            )}
          </section>

          {/* 3. Real-Corpus Pilot Experiments */}
          <section className="rounded-2xl border border-border bg-card p-6 shadow-soft" aria-label="Real-Corpus Pilot Experiments">
            <h2 className="text-lg font-semibold">3. Real-Corpus &amp; Metadata Pilot Experiments</h2>
            <p className="mt-2 text-xs leading-5 text-muted-foreground">
              {typeof realExp.note === 'string'
                ? realExp.note
                : 'Offline ~39,994-abstract PubMed experiments run separately via offline CLI scripts.'}
            </p>
            <div className="mt-4 grid gap-3 sm:grid-cols-3 text-xs">
              {[
                ['NCBI Metadata Enrichment Pilot Report', Boolean(realExp.metadata_enrichment_pilot_report_available)],
                ['Human Batch 5 CSV (100 rows)', Boolean(realExp.batch5_csv_available)],
                ['PubMed Pilot Corpus JSON (6 docs)', Boolean(realExp.pilot_corpus_available)],
              ].map(([label, avail]) => (
                <div key={String(label)} className="flex items-center justify-between rounded-lg border border-border bg-background px-3 py-2.5">
                  <span>{label}</span>
                  <span className={`font-mono text-[10px] uppercase ${avail ? 'text-verification' : 'text-muted-foreground'}`}>
                    {avail ? 'Available' : 'Absent'}
                  </span>
                </div>
              ))}
            </div>
            <p className="mt-3 font-mono text-[10px] text-muted-foreground">
              Loaded reports ({reports.available_reports.length}): {reports.available_reports.join(', ') || 'none'}
              {reports.missing_reports.length > 0 ? ` · Missing: ${reports.missing_reports.join(', ')}` : ''}
            </p>
          </section>
        </div>
      )}
    </main>
  )
}
