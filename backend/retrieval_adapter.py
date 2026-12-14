"""
Unified retrieval, reranking, ingestion, and live evidence search adapter built
strictly atop `medisphere_evidence` (`BM25Retriever`, `TfidfDenseEncoder`,
`DenseRetriever`, `HybridRetriever`, `CrossEncoderReranker`, `LexicalOverlapReranker`).

Supports both lightweight CPU DEMO mode and FULL PubMed/FAISS/MedCPT mode without
duplicating retrieval or ranking logic.
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from medisphere_evidence.config import ScoreScale
from medisphere_evidence.ingestion import (
    BiomedicalDocument,
    chunk_document,
    preprocess_corpus,
)
from medisphere_evidence.reason_codes import ReasonCode
from medisphere_evidence.reranking import CrossEncoderReranker, LexicalOverlapReranker
from medisphere_evidence.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    MedCPTEncoder,
    RetrievedDocument,
    TfidfDenseEncoder,
)
from medisphere_evidence.retrieval.bm25 import bm25_search as toolkit_bm25_search
from medisphere_evidence.validation import MetadataExtractor


class PickledBM25Retriever:
    """
    Adapter wrapping a precomputed FULL-mode pickled `BM25Okapi` index inside the
    toolkit `Retriever` protocol (`retrieve(query, top_k) -> List[RetrievedDocument]`).
    """

    def __init__(self, bm25_index: Any, documents: Sequence[BiomedicalDocument]) -> None:
        self._bm25 = bm25_index
        self.documents = list(documents)

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievedDocument]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not isinstance(query, str) or not query.strip() or not self.documents or self._bm25 is None:
            return []

        from medisphere_evidence.retrieval.bm25 import tokenize

        q_tokens = tokenize(query)
        raw_scores = (
            [float(s) for s in self._bm25.get_scores(q_tokens)]
            if q_tokens and hasattr(self._bm25, "get_scores")
            else []
        )
        ranked_indices = toolkit_bm25_search(self._bm25, query, top_k=min(top_k, len(self.documents)))
        results: List[RetrievedDocument] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            score = raw_scores[idx] if idx < len(raw_scores) else 0.0
            if score <= 0.0 and raw_scores:
                continue
            results.append(
                RetrievedDocument(
                    doc_id=doc.doc_id,
                    score=float(score),
                    score_scale=ScoreScale.BM25.value,
                    document=doc,
                    rank=rank,
                    retriever_name="bm25_precomputed",
                    metadata={"corpus_index": int(idx)},
                )
            )
        return results


class UnifiedRetrievalAdapter:
    """
    Single retrieval/reranking/ingestion coordinator used by DEMO and FULL modes.

    - DEMO mode: `BM25Retriever` + `DenseRetriever(TfidfDenseEncoder)` + `HybridRetriever`
      + `LexicalOverlapReranker`.
    - FULL mode: precomputed `PickledBM25Retriever` (or `BM25Retriever`) +
      `DenseRetriever(MedCPTEncoder, faiss_index)` + `HybridRetriever` + `CrossEncoderReranker`.
      Runtime `/ingest` additions in FULL mode are indexed into an auxiliary pure-Python
      hybrid retriever merged alongside the static base indexes so prebuilt `artifacts/` on
      disk are never corrupted.
    """

    def __init__(
        self,
        documents: Iterable[Any],
        *,
        mode: str = "demo",
        bm25_pickle: Any = None,
        faiss_index: Any = None,
        query_tokenizer: Any = None,
        query_model: Any = None,
        reranker_tokenizer: Any = None,
        reranker_model: Any = None,
        device: Optional[str] = None,
        rrf_k: int = 60,
        deduplicate: bool = True,
    ) -> None:
        self.mode = str(mode).lower()
        self.rrf_k = int(rrf_k)
        self.deduplicate = bool(deduplicate)
        self.bm25_pickle = bm25_pickle
        self.faiss_index = faiss_index
        self._has_static_indexes = bm25_pickle is not None or faiss_index is not None

        # Preserve exact 0..N-1 corpus index alignment whenever prebuilt BM25/FAISS indexes are supplied.
        base_dedup = False if self._has_static_indexes else self.deduplicate
        self.documents: List[BiomedicalDocument] = preprocess_corpus(
            documents, require_id=False if self._has_static_indexes else True, require_text=False, deduplicate=base_dedup
        )
        self._doc_map: Dict[str, BiomedicalDocument] = {d.doc_id: d for d in self.documents}
        self._extra_docs: List[BiomedicalDocument] = []
        self._metadata_extractor = MetadataExtractor()

        if bm25_pickle is not None:
            self.sparse_retriever: Any = PickledBM25Retriever(bm25_pickle, self.documents)
        else:
            self.sparse_retriever = BM25Retriever(self.documents, backend="pure_python")

        if faiss_index is not None and query_tokenizer is not None and query_model is not None:
            self.dense_encoder: Any = MedCPTEncoder(
                query_tokenizer=query_tokenizer,
                query_model=query_model,
                device=device,
            )
            self.dense_retriever: Any = DenseRetriever(
                self.documents,
                encoder=self.dense_encoder,
                faiss_index=faiss_index,
            )
        else:
            self.dense_encoder = TfidfDenseEncoder()
            self.dense_retriever = DenseRetriever(self.documents, encoder=self.dense_encoder)

        if reranker_tokenizer is not None and reranker_model is not None:
            self.reranker: Any = CrossEncoderReranker(
                tokenizer=reranker_tokenizer,
                model=reranker_model,
                device=device,
            )
        else:
            self.reranker = LexicalOverlapReranker()

        self._aux_sparse: Optional[BM25Retriever] = None
        self._aux_dense: Optional[DenseRetriever] = None
        self.hybrid_retriever = self._build_hybrid_retriever()

    def _build_hybrid_retriever(self) -> HybridRetriever:
        extras: List[Any] = []
        if self._aux_sparse is not None:
            extras.append(self._aux_sparse)
        if self._aux_dense is not None:
            extras.append(self._aux_dense)
        return HybridRetriever(
            sparse_retriever=self.sparse_retriever,
            dense_retriever=self.dense_retriever,
            additional_retrievers=extras or None,
            rrf_k=self.rrf_k,
        )

    @property
    def score_scale(self) -> str:
        return str(getattr(self.reranker, "score_scale", ScoreScale.NORMALIZED.value))

    def _rebuild_dynamic_indexes(self) -> None:
        if self._has_static_indexes:
            self._aux_sparse = BM25Retriever(self._extra_docs, backend="pure_python") if self._extra_docs else None
            self._aux_dense = (
                DenseRetriever(self._extra_docs, encoder=TfidfDenseEncoder())
                if self._extra_docs
                else None
            )
        else:
            self.sparse_retriever = BM25Retriever(self.documents, backend="pure_python")
            self.dense_retriever = DenseRetriever(self.documents, encoder=self.dense_encoder)
        self.hybrid_retriever = self._build_hybrid_retriever()

    def ingest_documents(
        self,
        raw_records: Sequence[Any],
        *,
        chunk: bool = False,
        max_words: int = 250,
        overlap_words: int = 40,
        deduplicate: bool = True,
    ) -> Dict[str, Any]:
        """Validate, normalize, optionally chunk, and index biomedical records into the live store."""
        if not raw_records:
            raise ValueError("At least one biomedical document record is required.")
        if max_words < 1:
            raise ValueError("max_words must be >= 1.")
        if overlap_words < 0 or overlap_words >= max_words:
            raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words.")

        warnings: List[str] = []
        skipped_records: List[Dict[str, Any]] = []
        preprocessed: List[BiomedicalDocument] = []

        for idx, rec in enumerate(raw_records):
            try:
                batch = preprocess_corpus([rec], require_id=True, require_text=True, deduplicate=False)
                if not batch:
                    skipped_records.append({"index": idx, "reason": "Empty or invalid biomedical record"})
                    continue
                preprocessed.extend(batch)
            except Exception as exc:
                skipped_records.append({"index": idx, "reason": str(exc)})

        to_add: List[BiomedicalDocument] = []
        chunks_created = 0
        for doc in preprocessed:
            if chunk:
                chunked = chunk_document(doc, max_words=max_words, overlap_words=overlap_words)
                chunks_created += max(0, len(chunked) - 1)
                to_add.extend(chunked)
            else:
                to_add.append(doc)

        added_ids: List[str] = []
        duplicate_ids: List[str] = []
        for doc in to_add:
            if deduplicate and doc.doc_id in self._doc_map:
                duplicate_ids.append(doc.doc_id)
                continue
            if doc.doc_id in self._doc_map:
                # Overwrite existing record cleanly
                self.documents = [d for d in self.documents if d.doc_id != doc.doc_id]
                self._extra_docs = [d for d in self._extra_docs if d.doc_id != doc.doc_id]
            self.documents.append(doc)
            self._doc_map[doc.doc_id] = doc
            if self._has_static_indexes:
                self._extra_docs.append(doc)
            added_ids.append(doc.doc_id)

        if added_ids:
            self._rebuild_dynamic_indexes()

        if self._has_static_indexes and added_ids:
            warnings.append(
                "FULL mode keeps static prebuilt BM25/FAISS indexes read-only; newly ingested documents "
                "are indexed in an auxiliary hybrid index alongside base retrieval."
            )

        return {
            "received_count": len(raw_records),
            "accepted_count": len(added_ids),
            "skipped_count": len(skipped_records),
            "duplicate_count": len(duplicate_ids),
            "chunks_created": chunks_created,
            "total_indexed": len(self.documents),
            "accepted_doc_ids": added_ids,
            "duplicate_doc_ids": duplicate_ids,
            "skipped": skipped_records,
            "warnings": warnings,
        }

    def retrieve_with_breakdown(
        self,
        query: str,
        *,
        candidate_k: int = 10,
        top_k: int = 5,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Execute hybrid retrieval + reranking via toolkit modules and return
        `(evidence_dicts, retrieval_breakdown)`.
        """
        hybrid_hits = self.hybrid_retriever.retrieve(
            query, top_k=candidate_k, per_retriever_k=candidate_k
        )
        if not hybrid_hits:
            return [], []

        reranked = self.reranker.rerank(query, hybrid_hits, top_k=top_k)

        evidence_dicts: List[Dict[str, Any]] = []
        breakdown: List[Dict[str, Any]] = []
        for item in reranked:
            doc = item.document
            meta = dict(item.metadata)
            r_scores = dict(meta.get("retriever_scores") or {})
            r_ranks = dict(meta.get("retriever_ranks") or {})

            d = doc.to_evidence_item(score=float(item.score), score_scale=item.score_scale).to_legacy_doc()
            d["score_scale"] = item.score_scale
            d["rank"] = int(item.rank)
            evidence_dicts.append(d)

            breakdown.append(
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
        return evidence_dicts, breakdown

    def _enrich_record_summary(
        self,
        doc: BiomedicalDocument,
        *,
        rank: int,
        method: str,
        score: Optional[float] = None,
        score_scale: Optional[str] = None,
    ) -> Dict[str, Any]:
        raw = doc.to_evidence_item(
            score=score if score is not None else 0.0,
            score_scale=score_scale or ScoreScale.NORMALIZED.value,
        )
        meta = self._metadata_extractor.extract(raw)
        app_assess = getattr(meta, "applicability_assessment", None)
        human_status = (
            app_assess.human_subject_status.value
            if app_assess is not None and getattr(app_assess, "human_subject_status", None) is not None
            else None
        )
        return {
            "doc_id": doc.doc_id,
            "pmid": doc.pmid or doc.doc_id,
            "title": doc.title,
            "abstract": doc.abstract or doc.text,
            "rank": rank,
            "retrieval_method": method,
            "score": round(float(score), 6) if score is not None else None,
            "score_scale": score_scale,
            "publication_year": meta.publication_year,
            "year_verified": bool(meta.is_year_verified),
            "study_type": meta.publication_type,
            "validity_weight": round(float(meta.validity_weight), 4),
            "is_retracted": bool(meta.is_retracted),
            "retraction_verified": bool(meta.retraction_verified),
            "retraction_source": meta.retraction_source,
            "expression_of_concern": bool(meta.has_expression_of_concern),
            "applicability": meta.evidence_applicability,
            "human_subject_status": human_status,
            "is_synthetic": bool(doc.metadata.get("is_synthetic", False)),
        }

    def search_evidence(
        self,
        query: str = "",
        *,
        method: str = "all",
        limit: int = 20,
        include_retracted: bool = True,
        applicability: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Browse or search live indexed documents with provenance and retraction metadata."""
        norm_method = (method or "all").strip().lower()
        if norm_method not in ("all", "bm25", "dense", "hybrid", "reranked"):
            raise ValueError(
                f"Unsupported method={method!r}; expected one of 'all', 'bm25', 'dense', 'hybrid', 'reranked'."
            )
        if limit < 1 or limit > 200:
            raise ValueError("limit must be between 1 and 200.")

        clean_q = (query or "").strip()
        rows: List[Dict[str, Any]] = []

        if not clean_q:
            for idx, doc in enumerate(self.documents, start=1):
                rec = self._enrich_record_summary(doc, rank=idx, method="indexed")
                rows.append(rec)
        else:
            fetch_k = min(max(limit * 2, 10), max(1, len(self.documents)))
            if norm_method == "bm25":
                hits = self.sparse_retriever.retrieve(clean_q, top_k=fetch_k)
            elif norm_method == "dense":
                hits = self.dense_retriever.retrieve(clean_q, top_k=fetch_k)
            elif norm_method == "hybrid":
                hits = self.hybrid_retriever.retrieve(clean_q, top_k=fetch_k, per_retriever_k=fetch_k)
            else:
                hyb = self.hybrid_retriever.retrieve(clean_q, top_k=fetch_k, per_retriever_k=fetch_k)
                hits = self.reranker.rerank(clean_q, hyb, top_k=fetch_k) if hyb else []

            for rank, h in enumerate(hits, start=1):
                rows.append(
                    self._enrich_record_summary(
                        h.document,
                        rank=rank,
                        method=norm_method if norm_method != "all" else "reranked",
                        score=h.score,
                        score_scale=h.score_scale,
                    )
                )

        if not include_retracted:
            rows = [r for r in rows if not r["is_retracted"]]
        if applicability:
            target_app = applicability.strip().upper()
            rows = [r for r in rows if (r.get("applicability") or "").upper() == target_app]

        return {
            "total_indexed": len(self.documents),
            "returned_count": len(rows[:limit]),
            "mode": self.mode,
            "method": norm_method,
            "query": clean_q,
            "records": rows[:limit],
        }
