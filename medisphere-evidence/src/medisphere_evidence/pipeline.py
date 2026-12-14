"""
End-to-End Reusable Biomedical RAG Pipeline for medisphere-evidence.

Orchestrates:
  Document input -> preprocessing -> BM25 / dense retrieval -> hybrid ranking (RRF)
  -> optional reranking -> evidence verification -> risk-aware tri-state decision
  (ANSWER / CONFLICT / ABSTAIN) -> deterministic citations & optional generation.

Works cleanly with built-in zero-dependency components or caller-injected custom
retrievers, encoders, rerankers, metadata validators, conflict detectors, and generators.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from medisphere_evidence.config import GateConfig, ScoreNormalizationConfig, ScoreScale
from medisphere_evidence.gate import GateDecision, TriStateEvidenceGate, TriStateGateResult
from medisphere_evidence.ingestion import BiomedicalDocument, preprocess_corpus
from medisphere_evidence.reason_codes import ReasonCode
from medisphere_evidence.retrieval.bm25 import BM25Retriever
from medisphere_evidence.retrieval.dense import DenseRetriever
from medisphere_evidence.retrieval.hybrid import HybridRetriever
from medisphere_evidence.retrieval.types import RetrievedDocument
from medisphere_evidence.risk import RiskLevel
from medisphere_evidence.schemas import EvidenceItem, UncertaintyInfo, _sanitize_json_value


def build_citations(evidence_results: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Deterministic citation builder generalized from MediRAG-Trust (`citations/citation_builder.py`)."""
    citations: List[Dict[str, Any]] = []
    for rank, res in enumerate(evidence_results, start=1):
        sid = str(res.get("source_id") or res.get("pmid") or res.get("id") or f"source_{rank}")
        citations.append(
            {
                "source_id": sid,
                "pmid": str(res.get("pmid") or sid),
                "title": str(res.get("title") or ""),
                "abstract": str(res.get("abstract") or res.get("text") or ""),
                "score": float(res.get("score", 0.0)),
                "normalized_relevance": res.get("normalized_relevance"),
                "validity_weight": res.get("validity_weight"),
                "composite_validity": res.get("composite_validity"),
                "rank": rank,
            }
        )
    return citations


@dataclass
class PipelineConfig:
    """Configuration for `BiomedicalRAGPipeline`."""

    candidate_k: int = 10
    top_k: int = 5
    rrf_k: int = 60
    auto_sync_score_scale: bool = True
    generate_on_answer: bool = True
    generate_on_conflict: bool = True
    never_generate_on_abstain: bool = True


@dataclass
class PipelineResult:
    """Structured end-to-end retrieval-to-evidence-to-decision output."""

    query: str
    decision: GateDecision
    risk_level: RiskLevel
    gate_result: TriStateGateResult
    retrieved_candidates: List[RetrievedDocument]
    reranked_candidates: List[RetrievedDocument]
    evidence_items: List[EvidenceItem]
    verified_evidence: List[dict]
    quarantined_evidence: List[dict]
    citations: List[dict]
    reason: str
    reason_codes: List[ReasonCode] = field(default_factory=list)
    uncertainty: UncertaintyInfo = field(default_factory=UncertaintyInfo)
    generated_answer: Optional[str] = None
    generation_status: str = "not_configured"
    pipeline_trace: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "decision": self.decision.value,
            "risk_level": self.risk_level.value,
            "reason": self.reason,
            "reason_codes": [rc.value for rc in self.reason_codes],
            "generated_answer": self.generated_answer,
            "generation_status": self.generation_status,
            "retrieved_count": len(self.retrieved_candidates),
            "reranked_count": len(self.reranked_candidates),
            "verified_count": len(self.verified_evidence),
            "quarantined_count": len(self.quarantined_evidence),
            "retrieved_candidates": [c.to_dict() for c in self.retrieved_candidates],
            "reranked_candidates": [c.to_dict() for c in self.reranked_candidates],
            "citations": _sanitize_json_value(self.citations),
            "gate_result": self.gate_result.to_dict(),
            "pipeline_trace": _sanitize_json_value(self.pipeline_trace),
        }


def _wrap_raw_candidate(raw: Any, rank: int, default_scale: str) -> RetrievedDocument:
    if isinstance(raw, RetrievedDocument):
        return raw
    if isinstance(raw, EvidenceItem):
        doc = BiomedicalDocument(
            doc_id=raw.source_id,
            title=raw.title,
            text=raw.text,
            pmid=raw.metadata.get("pmid") if raw.source_type == "pubmed" else None,
            abstract=raw.text,
            metadata=raw.metadata,
        )
        return RetrievedDocument(
            doc_id=raw.source_id,
            score=float(raw.score),
            score_scale=raw.score_scale or default_scale,
            document=doc,
            rank=rank,
            retriever_name="external",
        )
    if isinstance(raw, Mapping):
        from medisphere_evidence.ingestion import normalize_document
        doc = normalize_document(raw, default_id=f"cand_{rank}")
        sc = raw.get("score", 0.0)
        try:
            fscore = float(sc)
        except (TypeError, ValueError):
            fscore = float("nan")
        scale = str(raw.get("score_scale") or default_scale)
        return RetrievedDocument(
            doc_id=doc.doc_id,
            score=fscore,
            score_scale=scale,
            document=doc,
            rank=rank,
            retriever_name=str(raw.get("retriever_name") or "external"),
        )
    raise TypeError(f"Unsupported retrieved candidate type: {type(raw).__name__}")


def _infer_scale_name(scale: Optional[str]) -> ScoreScale:
    if not scale:
        return ScoreScale.CROSS_ENCODER_LOGIT
    s = str(scale).strip().lower()
    for member in ScoreScale:
        if member.value == s:
            return member
    return ScoreScale.RAW_UNCALIBRATED


class BiomedicalRAGPipeline:
    """
    Composable biomedical RAG pipeline combining document ingestion, retrieval
    (BM25 / Dense / Hybrid RRF), optional reranking, risk-aware tri-state evidence
    verification, deterministic citation formatting, and optional generation.
    """

    def __init__(
        self,
        *,
        retriever: Optional[Any] = None,
        sparse_retriever: Optional[Any] = None,
        dense_retriever: Optional[Any] = None,
        reranker: Optional[Any] = None,
        gate: Optional[TriStateEvidenceGate] = None,
        generator: Optional[Any] = None,
        config: Optional[PipelineConfig] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        if retriever is not None:
            self.retriever = retriever
        elif sparse_retriever is not None and dense_retriever is not None:
            self.retriever = HybridRetriever(
                sparse_retriever=sparse_retriever,
                dense_retriever=dense_retriever,
                rrf_k=self.config.rrf_k,
            )
        elif sparse_retriever is not None:
            self.retriever = sparse_retriever
        elif dense_retriever is not None:
            self.retriever = dense_retriever
        else:
            self.retriever = None

        self.sparse_retriever = sparse_retriever
        self.dense_retriever = dense_retriever
        self.reranker = reranker
        self.gate = gate or TriStateEvidenceGate()
        self.generator = generator
        self.documents: List[BiomedicalDocument] = []

    @classmethod
    def from_corpus(
        cls,
        documents: Iterable[Any],
        *,
        use_bm25: bool = True,
        use_dense: bool = True,
        dense_encoder: Optional[Any] = None,
        reranker: Optional[Any] = None,
        gate: Optional[TriStateEvidenceGate] = None,
        gate_config: Optional[GateConfig] = None,
        generator: Optional[Any] = None,
        config: Optional[PipelineConfig] = None,
        deduplicate: bool = True,
    ) -> "BiomedicalRAGPipeline":
        """Build a ready-to-run pipeline directly from any corpus iterable."""
        if not use_bm25 and not use_dense:
            raise ValueError("At least one of use_bm25 or use_dense must be True.")

        cfg = config or PipelineConfig()
        docs = preprocess_corpus(documents, require_id=False, require_text=False, deduplicate=deduplicate)

        sparse = BM25Retriever(docs) if use_bm25 else None
        dense = DenseRetriever(docs, encoder=dense_encoder) if use_dense else None

        active_gate = gate
        if active_gate is None:
            gcfg = gate_config
            if gcfg is None and cfg.auto_sync_score_scale:
                if reranker is not None:
                    rscale = _infer_scale_name(getattr(reranker, "score_scale", ScoreScale.CROSS_ENCODER_LOGIT.value))
                elif use_bm25 and use_dense:
                    rscale = ScoreScale.NORMALIZED
                elif use_dense:
                    rscale = ScoreScale.COSINE_SIMILARITY
                else:
                    rscale = ScoreScale.BM25
                gcfg = GateConfig(score_normalization=ScoreNormalizationConfig(scale=rscale))
            active_gate = TriStateEvidenceGate(config=gcfg)

        inst = cls(
            sparse_retriever=sparse,
            dense_retriever=dense,
            reranker=reranker,
            gate=active_gate,
            generator=generator,
            config=cfg,
        )
        inst.documents = docs
        return inst

    def run(
        self,
        query: str,
        *,
        candidate_k: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> PipelineResult:
        """Execute retrieval -> optional reranking -> evidence gate -> optional generation."""
        cand_k = int(candidate_k if candidate_k is not None else self.config.candidate_k)
        final_k = int(top_k if top_k is not None else self.config.top_k)
        if cand_k < 1 or final_k < 1:
            raise ValueError("candidate_k and top_k must be >= 1.")

        trace: List[Dict[str, Any]] = []
        if not isinstance(query, str):
            raise TypeError(f"query must be str; got {type(query).__name__}.")

        # Stage 1: Retrieval
        retrieved_raw: Sequence[Any] = []
        if self.retriever is not None and query.strip():
            retrieved_raw = list(self.retriever.retrieve(query, top_k=cand_k))
        default_ret_scale = getattr(self.retriever, "score_scale", ScoreScale.NORMALIZED.value)
        retrieved_candidates = [
            _wrap_raw_candidate(raw, rank, default_ret_scale)
            for rank, raw in enumerate(retrieved_raw, start=1)
        ]
        trace.append({
            "stage": "retrieval",
            "retriever": type(self.retriever).__name__ if self.retriever is not None else "none",
            "retrieved_count": len(retrieved_candidates),
            "candidate_k": cand_k,
        })

        # Stage 2: Optional Reranking
        if self.reranker is not None and retrieved_candidates and query.strip():
            reranked_raw = list(self.reranker.rerank(query, retrieved_candidates, top_k=final_k))
            default_rr_scale = getattr(self.reranker, "score_scale", ScoreScale.CROSS_ENCODER_LOGIT.value)
            reranked_candidates = [
                _wrap_raw_candidate(raw, rank, default_rr_scale)
                for rank, raw in enumerate(reranked_raw, start=1)
            ]
            trace.append({
                "stage": "reranking",
                "reranker": type(self.reranker).__name__,
                "reranked_count": len(reranked_candidates),
                "top_k": final_k,
            })
        else:
            reranked_candidates = list(retrieved_candidates[:final_k])
            trace.append({
                "stage": "reranking",
                "reranker": "skipped",
                "reranked_count": len(reranked_candidates),
                "top_k": final_k,
            })

        # Stage 3: Evidence Gate Verification
        evidence_items = [cand.to_evidence_item() for cand in reranked_candidates]
        gate_result = self.gate.evaluate(query, evidence_items)
        trace.append({
            "stage": "evidence_verification",
            "decision": gate_result.decision.value,
            "risk_level": gate_result.risk_level.value,
            "verified_count": len(gate_result.verified_evidence),
            "quarantined_count": len(gate_result.quarantined_evidence),
            "reason_codes": [rc.value for rc in gate_result.reason_codes],
        })

        citations = build_citations(gate_result.verified_evidence)

        # Stage 4: Optional Controlled Generation (strictly skipped on ABSTAIN)
        generated_answer: Optional[str] = None
        gen_status = "not_configured"
        if gate_result.decision == GateDecision.ABSTAIN and self.config.never_generate_on_abstain:
            gen_status = "skipped_abstain"
        elif self.generator is not None:
            should_gen = (
                (gate_result.decision == GateDecision.ANSWER and self.config.generate_on_answer)
                or (gate_result.decision == GateDecision.CONFLICT and self.config.generate_on_conflict)
            )
            if should_gen:
                try:
                    generated_answer = str(
                        self.generator.generate(query, gate_result.verified_evidence, gate_result)
                    )
                    gen_status = "completed"
                except Exception as exc:
                    gen_status = f"failed:{type(exc).__name__}"
                    gate_result.uncertainty.warnings.append(
                        f"Optional answer generator failed ({type(exc).__name__}: {exc}); gate decision preserved."
                    )
            else:
                gen_status = "skipped_by_config"

        trace.append({"stage": "generation", "status": gen_status})

        return PipelineResult(
            query=query,
            decision=gate_result.decision,
            risk_level=gate_result.risk_level,
            gate_result=gate_result,
            retrieved_candidates=retrieved_candidates,
            reranked_candidates=reranked_candidates,
            evidence_items=evidence_items,
            verified_evidence=gate_result.verified_evidence,
            quarantined_evidence=gate_result.quarantined_evidence,
            citations=citations,
            reason=gate_result.reason,
            reason_codes=gate_result.reason_codes,
            uncertainty=gate_result.uncertainty,
            generated_answer=generated_answer,
            generation_status=gen_status,
            pipeline_trace=trace,
        )

    def query(self, question: str) -> PipelineResult:
        """Convenience alias matching `MediRAGPipeline.query` semantics."""
        return self.run(question)
