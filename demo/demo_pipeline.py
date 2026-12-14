"""
Lightweight CPU-friendly DEMO pipeline reusing `medisphere_evidence` components via
`backend.retrieval_adapter.UnifiedRetrievalAdapter`.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from backend.retrieval_adapter import UnifiedRetrievalAdapter
from backend.telemetry import extract_gate_telemetry, format_calibration_note
from medisphere_evidence.config import GateConfig, ValidityConfig
from medisphere_evidence.gate import GateDecision, TriStateEvidenceGate
from medisphere_evidence.ingestion import load_documents_json
from medisphere_evidence.pipeline import BiomedicalRAGPipeline, PipelineConfig


logger = logging.getLogger(__name__)


def _build_retrieval_breakdown_from_candidates(reranked_candidates: Sequence[Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in reranked_candidates:
        doc = item.document
        meta = dict(getattr(item, "metadata", {}) or {})
        r_scores = dict(meta.get("retriever_scores") or {})
        r_ranks = dict(meta.get("retriever_ranks") or {})
        rows.append(
            {
                "source_id": doc.doc_id,
                "pmid": doc.pmid or doc.doc_id,
                "title": doc.title,
                "bm25_score": r_scores.get("sparse"),
                "bm25_rank": r_ranks.get("sparse"),
                "dense_score": r_scores.get("dense"),
                "dense_rank": r_ranks.get("dense"),
                "rrf_score": meta.get("pre_rerank_score"),
                "rrf_raw_score": meta.get("rrf_raw_score"),
                "rerank_score": round(float(item.score), 6),
                "rerank_rank": int(item.rank),
                "score_scale": item.score_scale,
                "retriever_name": item.retriever_name,
            }
        )
    return rows


class _DemoAnswerGenerator:
    """Deterministic offline generator implementing `AnswerGenerator` for DEMO mode."""

    def generate(
        self,
        query: str,
        evidence: Sequence[Dict[str, Any]],
        gate_result: Any,
    ) -> str:
        pmids = ", ".join(
            str(d.get("pmid") or d.get("source_id") or "unknown")
            for d in evidence
        )
        if gate_result.decision == GateDecision.CONFLICT:
            summary = ""
            if getattr(gate_result, "conflict_assessment", None) is not None:
                summary = gate_result.conflict_assessment.conflict_summary or ""
            return (
                "[SYNTHETIC DEMO MODE — NOT CLINICAL EVIDENCE] "
                f"Conflicting findings were identified across synthetic demo sources ({pmids}). "
                f"{summary} No consensus recommendation is synthesized."
            ).strip()

        titles = "; ".join(
            str(d.get("title") or d.get("pmid") or "")
            for d in evidence[:2]
        )
        return (
            "[SYNTHETIC DEMO MODE — NOT CLINICAL EVIDENCE] "
            f"Offline grounded summary based on verified synthetic demo records ({pmids}): {titles}."
        )


def _build_demo_answer_generator(enable_llm: bool):
    if enable_llm:
        from generation.llm import generate_conflict_explanation, generate_grounded_answer

        class _OptionalQwenGenerator:
            def generate(self, query, evidence, gate_result):
                if gate_result.decision == GateDecision.CONFLICT:
                    conflict_summary = (
                        gate_result.conflict_assessment.conflict_summary
                        if getattr(gate_result, "conflict_assessment", None)
                        else gate_result.reason
                    )
                    return generate_conflict_explanation(
                        query=query,
                        conflicting_docs=list(evidence),
                        conflict_summary=conflict_summary or "",
                    )
                return generate_grounded_answer(
                    query=query,
                    evidence_results=list(evidence),
                )

        return _OptionalQwenGenerator()
    return _DemoAnswerGenerator()


def _to_api_citation(item: Dict[str, Any], rank: int) -> Dict[str, Any]:
    return {
        "pmid": str(item.get("pmid") or item.get("source_id") or f"DEMO-{rank}"),
        "title": str(item.get("title") or ""),
        "abstract": str(item.get("abstract") or item.get("text") or ""),
        "score": float(item.get("score", 0.0)),
        "rank": int(item.get("rank", rank)),
    }


class DemoRAGPipeline:
    """
    Lightweight MediRAG-compatible pipeline backed by `UnifiedRetrievalAdapter` and
    `medisphere_evidence.pipeline.BiomedicalRAGPipeline`.
    """

    runtime_mode = "demo"

    def __init__(
        self,
        corpus_path: Path,
        *,
        candidate_k: int = 8,
        top_k: int = 4,
        enable_llm: bool = False,
        reference_year: int = 2026,
    ) -> None:
        self.corpus_path = Path(corpus_path)
        if not self.corpus_path.exists():
            raise FileNotFoundError(
                f"Synthetic demo corpus not found at {self.corpus_path}"
            )

        payload = json.loads(self.corpus_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("documents"), list):
            raw_docs = []
            top_synth = bool(payload.get("is_synthetic", False))
            for item in payload["documents"]:
                row = dict(item)
                if row.get("is_synthetic", top_synth):
                    meta = dict(row.get("metadata") or {})
                    meta["is_synthetic"] = True
                    row["metadata"] = meta
                raw_docs.append(row)
        else:
            raw_docs = load_documents_json(self.corpus_path)
        if not raw_docs:
            raise ValueError(f"Synthetic demo corpus at {self.corpus_path} contains no valid documents.")

        self.candidate_k = int(candidate_k)
        self.top_k = int(top_k)
        self.enable_llm = bool(enable_llm)
        self.adapter = UnifiedRetrievalAdapter(raw_docs, mode="demo", deduplicate=True)
        self.documents = self.adapter.documents
        self.bm25_retriever = self.adapter.sparse_retriever
        self.dense_encoder = self.adapter.dense_encoder
        self.dense_retriever = self.adapter.dense_retriever
        self.hybrid_retriever = self.adapter.hybrid_retriever
        self.reranker = self.adapter.reranker

        self.tri_state_gate = TriStateEvidenceGate(
            config=GateConfig(
                validity=ValidityConfig(reference_year=reference_year),
            )
        )
        self._sync_toolkit_pipeline()

    def _sync_toolkit_pipeline(self) -> None:
        self.documents = self.adapter.documents
        self.bm25_retriever = self.adapter.sparse_retriever
        self.dense_retriever = self.adapter.dense_retriever
        self.hybrid_retriever = self.adapter.hybrid_retriever
        self.toolkit_pipeline = BiomedicalRAGPipeline(
            retriever=self.adapter.hybrid_retriever,
            reranker=self.adapter.reranker,
            gate=self.tri_state_gate,
            generator=_build_demo_answer_generator(self.enable_llm),
            config=PipelineConfig(candidate_k=self.candidate_k, top_k=self.top_k),
        )

    def ingest_documents(
        self,
        records: Sequence[Any],
        *,
        chunk: bool = False,
        max_words: int = 250,
        overlap_words: int = 40,
        deduplicate: bool = True,
    ) -> Dict[str, Any]:
        result = self.adapter.ingest_documents(
            records,
            chunk=chunk,
            max_words=max_words,
            overlap_words=overlap_words,
            deduplicate=deduplicate,
        )
        self._sync_toolkit_pipeline()
        return result

    def search_evidence(
        self,
        query: str = "",
        *,
        method: str = "all",
        limit: int = 20,
        include_retracted: bool = True,
        applicability: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.adapter.search_evidence(
            query,
            method=method,
            limit=limit,
            include_retracted=include_retracted,
            applicability=applicability,
        )

    def get_gate_metadata(self) -> Dict[str, Any]:
        cfg = self.tri_state_gate.config
        return {
            "mode": "demo",
            "total_indexed": len(self.documents),
            "score_scale": self.adapter.score_scale,
            "require_calibrated_contract_for_high_risk": cfg.require_calibrated_contract_for_high_risk,
            "applicability_mode": cfg.applicability_policy.mode.value,
            "enable_llm": self.enable_llm,
        }

    def _run_claim_analysis(self, decision: GateDecision, verified: List[Dict[str, Any]]) -> Dict[str, Any]:
        if decision == GateDecision.ABSTAIN:
            return {
                "status": "skipped",
                "reason": "Claim extraction was not performed because the evidence gate abstained.",
                "documents_analyzed": 0,
                "claims_extracted": 0,
                "claims": [],
                "comparisons": [],
                "extraction_status": [],
            }
        if not self.enable_llm:
            return {
                "status": "skipped",
                "reason": (
                    "Claim extraction is disabled in offline DEMO mode "
                    "(set MEDISPHERE_ENABLE_LLM=true with a local llama.cpp server to enable)."
                ),
                "documents_analyzed": 0,
                "claims_extracted": 0,
                "claims": [],
                "comparisons": [],
                "extraction_status": [],
            }
        from evidence.claim_intelligence import analyze_claim_evidence

        try:
            return analyze_claim_evidence(verified, max_documents=3)
        except Exception as exc:
            logger.warning("Claim analysis failed in demo mode: %s", exc)
            return {
                "status": "failed",
                "reason": f"Claim analysis failed: {exc}",
                "documents_analyzed": 0,
                "claims_extracted": 0,
                "claims": [],
                "comparisons": [],
                "extraction_status": [],
            }

    def query_with_tristate(self, question: str) -> Dict[str, Any]:
        result = self.toolkit_pipeline.run(question)
        gate_res = result.gate_result
        decision = result.decision
        verified = list(gate_res.verified_evidence)
        quarantined = list(gate_res.quarantined_evidence)
        citations = [_to_api_citation(c, idx) for idx, c in enumerate(result.citations, start=1)]
        claim_analysis = self._run_claim_analysis(decision, verified)
        breakdown = _build_retrieval_breakdown_from_candidates(result.reranked_candidates)
        telemetry = extract_gate_telemetry(
            gate_res,
            breakdown,
            score_scale=self.adapter.score_scale,
        )

        if decision == GateDecision.ANSWER:
            payload = {
                "answer": result.generated_answer or "",
                "citations": citations,
                "insufficient_evidence": False,
                "gate_state": "ANSWER",
                "risk_level": result.risk_level.value,
                "evidence_sufficiency": gate_res.reason,
                "conflict_status": False,
                "supporting_evidence": citations,
                "conflicting_evidence": [],
                "abstention_reason": None,
                "legacy_gate_accepted": gate_res.legacy_gate_accepted,
                "claim_analysis": claim_analysis,
                "quarantined_count": len(quarantined),
            }
            payload.update(telemetry)
            return payload

        if decision == GateDecision.CONFLICT:
            conflict = gate_res.conflict_assessment
            pair_pmids = set()
            if conflict and conflict.conflicting_pairs:
                for a, b in conflict.conflicting_pairs:
                    pair_pmids.add(str(a))
                    pair_pmids.add(str(b))
            if pair_pmids:
                conflict_docs = [
                    _to_api_citation(d, idx)
                    for idx, d in enumerate(verified, start=1)
                    if str(d.get("pmid") or d.get("source_id") or "") in pair_pmids
                ]
            else:
                conflict_docs = citations
            payload = {
                "answer": result.generated_answer or "",
                "citations": citations,
                "insufficient_evidence": False,
                "gate_state": "CONFLICT",
                "risk_level": result.risk_level.value,
                "evidence_sufficiency": gate_res.reason,
                "conflict_status": True,
                "supporting_evidence": citations,
                "conflicting_evidence": conflict_docs,
                "abstention_reason": None,
                "legacy_gate_accepted": gate_res.legacy_gate_accepted,
                "claim_analysis": claim_analysis,
                "quarantined_count": len(quarantined),
            }
            payload.update(telemetry)
            return payload

        quarantine_note = (
            f" {len(quarantined)} source(s) were quarantined due to retraction or editorial concern flags."
            if quarantined
            else ""
        )
        cal_note = format_calibration_note(telemetry["reason_codes"])
        answer = (
            "[SYNTHETIC DEMO MODE — NOT CLINICAL EVIDENCE] "
            "Insufficient reliable evidence is available to answer this question safely."
            + quarantine_note
            + cal_note
        )
        payload = {
            "answer": answer,
            "citations": [],
            "insufficient_evidence": True,
            "gate_state": "ABSTAIN",
            "risk_level": result.risk_level.value,
            "evidence_sufficiency": gate_res.reason,
            "conflict_status": False,
            "supporting_evidence": [],
            "conflicting_evidence": [],
            "abstention_reason": gate_res.reason,
            "legacy_gate_accepted": gate_res.legacy_gate_accepted,
            "claim_analysis": claim_analysis,
            "quarantined_count": len(quarantined),
        }
        payload.update(telemetry)
        return payload

    def query(self, question: str) -> Dict[str, Any]:
        full = self.query_with_tristate(question)
        return {
            "answer": full["answer"],
            "citations": full["citations"],
            "insufficient_evidence": full["insufficient_evidence"],
        }
