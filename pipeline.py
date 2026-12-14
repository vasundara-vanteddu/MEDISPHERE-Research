"""
MEDISPHERE Central Pipeline — MediRAGPipeline.

Integrates:
- Hybrid BM25 + MedCPT dense retrieval
- Reciprocal Rank Fusion (RRF)
- MedCPT Cross-Encoder reranking
- Risk-Aware Tri-State Evidence Gate (ANSWER / CONFLICT / ABSTAIN)
- Qwen2.5-7B-Instruct generation via llama.cpp
- Citation builder

The legacy query() method is preserved for backward compatibility.
The new query_with_tristate() method returns an enriched response schema.
"""

from backend.retrieval_adapter import UnifiedRetrievalAdapter
from backend.telemetry import extract_gate_telemetry, format_calibration_note
from retrieval.reranked_retrieval import retrieve_and_rerank
from evidence.verification import verify_evidence
from evidence.tri_state_gate import GateConfig, TriStateEvidenceGate, GateDecision
from generation.llm import generate_grounded_answer, generate_conflict_explanation
from citations.citation_builder import build_citations
from evidence.claim_intelligence import analyze_claim_evidence


class MediRAGPipeline:
    """
    Central MediSphere AI pipeline.

    Query
      ↓
    Hybrid Retrieval (BM25 + MedCPT Dense)
      ↓
    Reciprocal Rank Fusion
      ↓
    MedCPT Cross-Encoder Reranking
      ↓
    Risk-Aware Tri-State Evidence Gate
      ↓
    Decision Routing
      ├── ANSWER  → Grounded Qwen generation
      ├── CONFLICT → Neutral conflict explanation from Qwen
      └── ABSTAIN → Structured abstention (no LLM call)
      ↓
    Citation Builder
    """

    runtime_mode = "full"

    def __init__(
        self,
        bm25,
        query_tokenizer,
        query_model,
        faiss_index,
        reranker_tokenizer,
        reranker_model,
        corpus,
        device,
        candidate_k=10,
        top_k=5,
        evidence_threshold=5.0,
        min_evidence=2,
        gate_config: GateConfig | None = None,
    ):
        # ------------------------------------------
        # Retrieval components
        # ------------------------------------------

        self.bm25 = bm25
        self.query_tokenizer = query_tokenizer
        self.query_model = query_model
        self.faiss_index = faiss_index

        # ------------------------------------------
        # Reranking components
        # ------------------------------------------

        self.reranker_tokenizer = reranker_tokenizer
        self.reranker_model = reranker_model

        # ------------------------------------------
        # Corpus + device
        # ------------------------------------------

        self.corpus = corpus
        self.device = device

        # ------------------------------------------
        # Retrieval configuration
        # ------------------------------------------

        self.candidate_k = candidate_k
        self.top_k = top_k

        # ------------------------------------------
        # Legacy evidence verification configuration
        # ------------------------------------------

        self.evidence_threshold = evidence_threshold
        self.min_evidence = min_evidence

        # ------------------------------------------
        # Tri-State Evidence Gate & Unified Adapter
        # ------------------------------------------

        self.tri_state_gate = TriStateEvidenceGate(config=gate_config)
        self._last_retrieval_breakdown = []
        self.adapter = None
        if corpus:
            try:
                self.adapter = UnifiedRetrievalAdapter(
                    corpus,
                    mode="full",
                    bm25_pickle=bm25,
                    faiss_index=faiss_index,
                    query_tokenizer=query_tokenizer,
                    query_model=query_model,
                    reranker_tokenizer=reranker_tokenizer,
                    reranker_model=reranker_model,
                    device=device,
                )
            except Exception:
                self.adapter = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _retrieve(self, question):
        """Run unified hybrid retrieval + reranking and capture stage breakdown."""
        if self.adapter is not None:
            docs, breakdown = self.adapter.retrieve_with_breakdown(
                question,
                candidate_k=self.candidate_k,
                top_k=self.top_k,
            )
            self._last_retrieval_breakdown = breakdown
            return docs

        docs = retrieve_and_rerank(
            query=question,
            bm25=self.bm25,
            query_tokenizer=self.query_tokenizer,
            query_model=self.query_model,
            faiss_index=self.faiss_index,
            reranker_tokenizer=self.reranker_tokenizer,
            reranker_model=self.reranker_model,
            corpus=self.corpus,
            device=self.device,
            candidate_k=self.candidate_k,
            top_k=self.top_k,
        )
        self._last_retrieval_breakdown = [
            {
                "source_id": str(d.get("pmid") or f"doc_{i}"),
                "pmid": str(d.get("pmid") or ""),
                "title": str(d.get("title") or ""),
                "rerank_score": d.get("score"),
                "rerank_rank": i,
                "score_scale": str(d.get("score_scale") or "cross_encoder_logit"),
            }
            for i, d in enumerate(docs, start=1)
        ]
        return docs

    def ingest_documents(
        self,
        records,
        *,
        chunk: bool = False,
        max_words: int = 250,
        overlap_words: int = 40,
        deduplicate: bool = True,
    ):
        """Ingest additional biomedical documents into the runtime adapter cleanly."""
        if self.adapter is None:
            self.adapter = UnifiedRetrievalAdapter(
                self.corpus or [],
                mode="full",
                bm25_pickle=self.bm25,
                faiss_index=self.faiss_index,
                query_tokenizer=self.query_tokenizer,
                query_model=self.query_model,
                reranker_tokenizer=self.reranker_tokenizer,
                reranker_model=self.reranker_model,
                device=self.device,
            )
        return self.adapter.ingest_documents(
            records,
            chunk=chunk,
            max_words=max_words,
            overlap_words=overlap_words,
            deduplicate=deduplicate,
        )

    def search_evidence(
        self,
        query: str = "",
        *,
        method: str = "all",
        limit: int = 20,
        include_retracted: bool = True,
        applicability: str | None = None,
    ):
        """Browse or search indexed FULL-mode documents with provenance."""
        if self.adapter is None:
            raise RuntimeError("No indexed corpus adapter is initialized.")
        return self.adapter.search_evidence(
            query,
            method=method,
            limit=limit,
            include_retracted=include_retracted,
            applicability=applicability,
        )

    def get_gate_metadata(self):
        cfg = self.tri_state_gate.config
        return {
            "mode": "full",
            "total_indexed": len(self.adapter.documents) if self.adapter else len(self.corpus or []),
            "score_scale": self.adapter.score_scale if self.adapter else "cross_encoder_logit",
            "require_calibrated_contract_for_high_risk": cfg.require_calibrated_contract_for_high_risk,
            "applicability_mode": cfg.applicability_policy.mode.value,
        }

    def _run_claim_analysis(self, decision, verified):
        """
        Run claim-level evidence analysis safely for ANSWER and CONFLICT states.
        Never raises or alters gate decisions/answers.
        """
        if decision == GateDecision.ABSTAIN:
            reason = (
                "Claim extraction was not performed because the evidence gate abstained."
                if verified
                else "Claim extraction was not performed because the evidence gate abstained (no qualifying verified evidence available)."
            )
            return {
                "status": "skipped",
                "reason": reason,
                "documents_analyzed": 0,
                "claims_extracted": 0,
                "claims": [],
                "comparisons": [],
                "extraction_status": [],
            }

        if not verified:
            return {
                "status": "skipped",
                "reason": "No verified evidence available.",
                "documents_analyzed": 0,
                "claims_extracted": 0,
                "claims": [],
                "comparisons": [],
                "extraction_status": [],
            }

        try:
            result = analyze_claim_evidence(verified, max_documents=3)
            if not isinstance(result, dict):
                return {
                    "status": "failed",
                    "reason": "Claim analysis returned an unexpected result format.",
                    "documents_analyzed": 0,
                    "claims_extracted": 0,
                    "claims": [],
                    "comparisons": [],
                    "extraction_status": [],
                }

            extraction_status = result.get("extraction_status") or []
            docs_analyzed = result.get("documents_analyzed", 0)
            if docs_analyzed > 0 and extraction_status:
                failed_entries = [
                    s for s in extraction_status if s.get("status") == "failed"
                ]
                success_entries = [
                    s for s in extraction_status if s.get("status") == "success"
                ]
                skipped_entries = [
                    s for s in extraction_status
                    if s.get("status") in ("skipped", "invalid_input")
                ]
                if failed_entries and not success_entries:
                    first_err = (
                        failed_entries[0].get("error")
                        or "Claim extraction failed for all analyzed documents."
                    )
                    result["status"] = "failed"
                    result["reason"] = first_err
                elif (failed_entries or skipped_entries) and success_entries:
                    result["status"] = "partial"
                    result["reason"] = (
                        f"Analyzed {len(success_entries)}/{len(extraction_status)} paper(s); "
                        f"{len(failed_entries)} failed, {len(skipped_entries)} skipped."
                    )

            return result
        except Exception as exc:
            return {
                "status": "failed",
                "reason": f"Claim analysis failed: {str(exc)}",
                "documents_analyzed": 0,
                "claims_extracted": 0,
                "claims": [],
                "comparisons": [],
                "extraction_status": [],
            }

    # ------------------------------------------------------------------
    # Primary method: Tri-State Pipeline
    # ------------------------------------------------------------------

    def query_with_tristate(self, question):
        """
        Process a medical question through the full tri-state evidence pipeline.

        Returns an enriched response dict with all gate metadata included.
        New frontend and API consumers should use this method.

        Response schema:
            answer              str   — Generated answer or explanation
            citations           list  — Citation objects (empty for ABSTAIN)
            insufficient_evidence bool — True for ABSTAIN (backward compat)
            gate_state          str   — "ANSWER" | "CONFLICT" | "ABSTAIN"
            risk_level          str   — "HIGH" | "MEDIUM" | "LOW"
            evidence_sufficiency str  — Human-readable gate decision reason
            conflict_status     bool  — True if conflict detected
            supporting_evidence list  — Citations for ANSWER; empty for ABSTAIN
            conflicting_evidence list — Citations for CONFLICT pairs; else empty
            abstention_reason   str|None — Reason string for ABSTAIN; else None
            legacy_gate_accepted bool — What the legacy binary gate would have decided
            claim_analysis      dict  — Structured claim extraction and comparison summary
            quarantined_count   int   — Number of documents quarantined (retracted/flagged)
        """

        # 1. Retrieval + reranking
        reranked_results = self._retrieve(question)

        # 2. Tri-State Evidence Gate evaluation
        gate_result = self.tri_state_gate.evaluate(question, reranked_results)
        decision = gate_result.decision
        verified = gate_result.verified_evidence
        quarantined = gate_result.quarantined_evidence

        # Build citations from verified docs (empty for ABSTAIN)
        citations = build_citations(verified) if verified else []

        # Claim-level evidence intelligence (skipped on ABSTAIN, never blocks /query)
        claim_analysis = self._run_claim_analysis(decision, verified)
        scale = self.adapter.score_scale if self.adapter is not None else "cross_encoder_logit"
        telemetry = extract_gate_telemetry(
            gate_result,
            getattr(self, "_last_retrieval_breakdown", []),
            score_scale=scale,
        )

        # ------------------------------------------------------------------
        # Route based on gate decision
        # ------------------------------------------------------------------

        if decision == GateDecision.ANSWER:
            # ANSWER: Grounded Qwen generation from verified evidence
            answer = generate_grounded_answer(
                query=question,

                evidence_results=verified,
                max_new_tokens=400,
            )
            payload = {
                "answer": answer,
                "citations": citations,
                "insufficient_evidence": False,
                "gate_state": "ANSWER",
                "risk_level": gate_result.risk_level.value,
                "evidence_sufficiency": gate_result.reason,
                "conflict_status": False,
                "supporting_evidence": citations,
                "conflicting_evidence": [],
                "abstention_reason": None,
                "legacy_gate_accepted": gate_result.legacy_gate_accepted,
                "claim_analysis": claim_analysis,
                "quarantined_count": len(quarantined),
            }
            payload.update(telemetry)
            return payload

        elif decision == GateDecision.CONFLICT:
            # CONFLICT: Neutral conflict explanation, no consensus-seeking
            conflict = gate_result.conflict_assessment

            # Gather the conflicting documents (use all verified if pairs not resolvable)
            conflicting_pmid_pairs = set()
            for p1_pmid, p2_pmid in conflict.conflicting_pairs:
                conflicting_pmid_pairs.add(str(p1_pmid))
                conflicting_pmid_pairs.add(str(p2_pmid))

            if conflicting_pmid_pairs:
                conflict_docs = [
                    d for d in verified
                    if str(d.get("pmid", "")) in conflicting_pmid_pairs
                ]
            else:
                conflict_docs = verified  # Fallback: all verified docs

            conflict_summary = conflict.conflict_summary or gate_result.reason

            answer = generate_conflict_explanation(
                query=question,
                conflicting_docs=conflict_docs,
                conflict_summary=conflict_summary,
                max_new_tokens=400,
            )

            conflicting_citations = build_citations(conflict_docs)

            payload = {
                "answer": answer,
                "citations": citations,
                "insufficient_evidence": False,
                "gate_state": "CONFLICT",
                "risk_level": gate_result.risk_level.value,
                "evidence_sufficiency": gate_result.reason,
                "conflict_status": True,
                "supporting_evidence": citations,
                "conflicting_evidence": conflicting_citations,
                "abstention_reason": None,
                "legacy_gate_accepted": gate_result.legacy_gate_accepted,
                "claim_analysis": claim_analysis,
                "quarantined_count": len(quarantined),
            }
            payload.update(telemetry)
            return payload

        else:
            # ABSTAIN: No LLM call. Return structured abstention message.
            abstention_reason = gate_result.reason

            # Note quarantined sources in the message if any were excluded
            quarantine_note = ""
            if quarantined:
                quarantine_note = (
                    f" {len(quarantined)} source(s) were excluded from consideration "
                    f"due to retraction or editorial concern flags."
                )
            cal_note = format_calibration_note(telemetry["reason_codes"])

            answer = (
                "Insufficient reliable evidence is available to answer this question safely."
                + quarantine_note
                + cal_note +
                " Please consult current clinical guidelines and a qualified healthcare professional."
            )

            payload = {
                "answer": answer,
                "citations": [],
                "insufficient_evidence": True,
                "gate_state": "ABSTAIN",
                "risk_level": gate_result.risk_level.value,
                "evidence_sufficiency": gate_result.reason,
                "conflict_status": False,
                "supporting_evidence": [],
                "conflicting_evidence": [],
                "abstention_reason": abstention_reason,
                "legacy_gate_accepted": gate_result.legacy_gate_accepted,
                "claim_analysis": claim_analysis,
                "quarantined_count": len(quarantined),
            }
            payload.update(telemetry)
            return payload

    # ------------------------------------------------------------------
    # Legacy method — preserved for backward compatibility
    # ------------------------------------------------------------------

    def query(self, question):
        """
        Legacy pipeline interface.

        Delegates to query_with_tristate() internally and strips the
        response to the original 3-field schema for backward compatibility.

        Returns:
            {answer, citations, insufficient_evidence}
        """
        full_response = self.query_with_tristate(question)

        return {
            "answer": full_response["answer"],
            "citations": full_response["citations"],
            "insufficient_evidence": full_response["insufficient_evidence"],
        }
