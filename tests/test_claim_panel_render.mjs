import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import Module from 'node:module'
import { createRequire } from 'node:module'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import ts from 'typescript'

const requireFromTest = createRequire(import.meta.url)
const jsxRuntime = requireFromTest('react/jsx-runtime')

function loadWorkspaceExports() {
  const filePath = path.resolve('src/components/workspace/clinical-workspace.tsx')
  const source = fs.readFileSync(filePath, 'utf8')
  const { outputText } = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      jsx: ts.JsxEmit.ReactJSX,
      target: ts.ScriptTarget.ES2020,
      esModuleInterop: true,
    },
  })

  const mod = new Module(filePath)
  const originalRequire = Module.prototype.require
  const dummyIcon = (props) => React.createElement('svg', props)

  Module.prototype.require = function patchedRequire(id) {
    if (id === 'react') return React
    if (id === 'react/jsx-runtime') return jsxRuntime
    if (id === 'next/navigation') {
      return { useSearchParams: () => ({ get: () => null }) }
    }
    if (id === 'next/dynamic') {
      return () => () => null
    }
    if (id === 'framer-motion') {
      return {
        AnimatePresence: ({ children }) => React.createElement(React.Fragment, null, children),
        motion: new Proxy({}, { get: () => (props) => React.createElement('div', props) }),
      }
    }
    if (id === 'lucide-react') {
      return new Proxy({}, { get: () => dummyIcon })
    }
    if (id === '@/src/services/api') {
      return { submitClinicalQuery: async () => ({}) }
    }
    return originalRequire.call(this, id)
  }

  try {
    mod._compile(outputText, filePath)
    return mod.exports
  } finally {
    Module.prototype.require = originalRequire
  }
}

test('ClaimIntelligencePanel renders skipped state clearly on ABSTAIN response', () => {
  const { ClaimIntelligencePanel } = loadWorkspaceExports()
  assert.equal(typeof ClaimIntelligencePanel, 'function')

  const html = renderToStaticMarkup(
    React.createElement(ClaimIntelligencePanel, {
      gateState: 'ABSTAIN',
      claimAnalysis: {
        status: 'skipped',
        reason:
          'Claim extraction was not performed because the evidence gate abstained (no qualifying verified evidence available).',
        documents_analyzed: 0,
        claims_extracted: 0,
        claims: [],
        comparisons: [],
        extraction_status: [],
      },
    })
  )

  assert.match(html, /Claim Intelligence/)
  assert.match(html, /evidence gate abstained/i)
  assert.match(html, /0 paper\(s\)/)
  assert.match(html, /0 claim\(s\)/)
  assert.match(html, /not clinically validated/i)
})

test('ClaimIntelligencePanel falls back to explicit ABSTAIN skipped message when reason is omitted', () => {
  const { ClaimIntelligencePanel } = loadWorkspaceExports()

  const html = renderToStaticMarkup(
    React.createElement(ClaimIntelligencePanel, {
      gateState: 'ABSTAIN',
      claimAnalysis: {
        status: 'skipped',
      },
    })
  )

  assert.match(html, /Claim Intelligence/)
  assert.match(html, /Claim extraction was not performed because the evidence gate abstained\./)
})

test('ClaimIntelligencePanel renders claims, Not reported fallbacks, and comparisons safely', () => {
  const { ClaimIntelligencePanel } = loadWorkspaceExports()

  const html = renderToStaticMarkup(
    React.createElement(ClaimIntelligencePanel, {
      gateState: 'ANSWER',
      claimAnalysis: {
        status: 'success',
        documents_analyzed: 2,
        claims_extracted: 2,
        claims: [
          {
            source_pmid: '42545711',
            source_title: 'TESLA Randomized Clinical Trial',
            intervention: 'intra-arterial thrombectomy',
            comparator: 'medical management',
            population: 'acute ischemic stroke with large-core infarcts',
            outcome: '1-year safety and efficacy',
            effect_direction: 'UNCERTAIN',
            effect_measure: null,
            confidence_interval: null,
            p_value: null,
            study_design: 'Randomized clinical trial',
            sample_size: null,
            timepoint: '1 year',
            supporting_text: 'Examines 1-year outcomes.',
          },
        ],
        comparisons: [
          {
            source_a: { pmid: '42545711', title: 'TESLA' },
            source_b: { pmid: '42536796', title: 'EVT AF' },
            claim_a: {},
            claim_b: {},
            comparison: {
              decision: 'POTENTIAL_CONTRADICTION',
              category: 'CONFLICTING',
              reasons: ['Opposing effect directions on matched endpoint.'],
            },
          },
        ],
        extraction_status: [],
      },
    })
  )

  assert.match(html, /PMID 42545711/)
  assert.match(html, /Randomized clinical trial/)
  assert.match(html, /Not reported/)
  assert.match(html, /CONFLICTING/)
  assert.match(html, /Opposing effect directions on matched endpoint\./)
})

test('ClaimIntelligencePanel does not crash on malformed non-array fields', () => {
  const { ClaimIntelligencePanel } = loadWorkspaceExports()

  const html = renderToStaticMarkup(
    React.createElement(ClaimIntelligencePanel, {
      gateState: 'ANSWER',
      claimAnalysis: {
        status: 'success',
        claims: null,
        comparisons: null,
        extraction_status: null,
      },
    })
  )

  assert.match(html, /Claim Intelligence/)
  assert.match(html, /No extractable clinical claims/)
})

test('EvidenceTelemetryPanel renders eligibility counts, score scale disclaimer, and toggles cleanly', () => {
  const { EvidenceTelemetryPanel } = loadWorkspaceExports()
  assert.equal(typeof EvidenceTelemetryPanel, 'function')

  const html = renderToStaticMarkup(
    React.createElement(EvidenceTelemetryPanel, {
      response: {
        answer: 'Grounded demo answer.',
        citations: [],
        insufficient_evidence: false,
        gate_state: 'ANSWER',
        risk_level: 'MEDIUM',
        score_scale: 'normalized',
        eligibility_counts: {
          retrieved: 4,
          invalid: 0,
          quarantined: 2,
          valid: 2,
          eligible: 2,
          ineligible: 0,
          quorum: 2,
          verified: 2,
        },
        reason_codes: ['MEDIUM_RISK_QUERY', 'SUFFICIENT_VERIFIED_EVIDENCE'],
        retrieval_breakdown: [
          {
            source_id: 'DEMO-8002',
            pmid: 'DEMO-8002',
            title: 'SGLT2 Meta-Analysis',
            bm25_score: 7.29,
            bm25_rank: 1,
            dense_score: 0.637,
            dense_rank: 1,
            rrf_score: 1.0,
            rerank_score: 1.0,
            rerank_rank: 1,
            score_scale: 'normalized',
          },
        ],
        applicability: {
          enforcement_mode: 'configurable',
          sources: [],
        },
      },
    })
  )

  assert.match(html, /Evidence Verification Telemetry/)
  assert.match(html, /not clinical probability/i)
  assert.match(html, /Retrieval Breakdown/)
  assert.match(html, /Reason Codes, Applicability, Provenance/)
  assert.match(html, /Applicability: configurable/)
})
