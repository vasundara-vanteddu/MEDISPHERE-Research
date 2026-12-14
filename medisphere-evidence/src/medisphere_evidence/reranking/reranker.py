"""
Biomedical Reranking Modules for medisphere-evidence.

Extracted and generalized from MediRAG-Trust (`reranking/reranker.py`).
Supports:
  - `CrossEncoderReranker` (lazy-imports `torch` & `transformers`; default `ncbi/MedCPT-Cross-Encoder`,
    configurable `model_name`, `device`, `max_length`, and injected tokenizer/model).
  - `CallableReranker` for arbitrary custom reranking functions or APIs.
  - `LexicalOverlapReranker` zero-dependency deterministic reference reranker.
"""

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from medisphere_evidence.config import ScoreScale
from medisphere_evidence.ingestion import BiomedicalDocument, normalize_document
from medisphere_evidence.retrieval.bm25 import tokenize
from medisphere_evidence.retrieval.types import RetrievedDocument


MODEL_NAME = "ncbi/MedCPT-Cross-Encoder"


def _coerce_candidate(raw: Any, idx: int) -> RetrievedDocument:
    if isinstance(raw, RetrievedDocument):
        return raw
    doc: BiomedicalDocument = normalize_document(raw, default_id=f"cand_{idx}")
    score = float(getattr(raw, "score", raw.get("score", 0.0) if isinstance(raw, Mapping) else 0.0))
    scale = (
        getattr(raw, "score_scale", None)
        or (raw.get("score_scale") if isinstance(raw, Mapping) else None)
        or ScoreScale.NORMALIZED.value
    )
    return RetrievedDocument(
        doc_id=doc.doc_id or f"cand_{idx}",
        score=score,
        score_scale=str(scale),
        document=doc,
        rank=idx + 1,
        retriever_name="external",
    )


from collections.abc import Mapping  # noqa: E402


class CallableReranker:
    """Reranks candidates using a caller-supplied scoring function `score_fn(query, doc_text) -> float`."""

    def __init__(
        self,
        score_fn: Callable[[str, str], float],
        *,
        score_scale: str = ScoreScale.NORMALIZED.value,
        name: str = "callable_reranker",
    ) -> None:
        if not callable(score_fn):
            raise TypeError("score_fn must be callable.")
        self.score_fn = score_fn
        self.score_scale = str(score_scale)
        self.name = name

    def rerank(
        self,
        query: str,
        candidates: Sequence[Any],
        top_k: int = 5,
    ) -> List[RetrievedDocument]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not isinstance(query, str) or not query.strip() or not candidates:
            return []

        scored: List[Tuple[RetrievedDocument, float]] = []
        for idx, raw in enumerate(candidates):
            cand = _coerce_candidate(raw, idx)
            doc_text = cand.document.combined_text
            val = float(self.score_fn(query, doc_text))
            scored.append((cand, val))

        scored.sort(key=lambda pair: (-pair[1] if math.isfinite(pair[1]) else float("inf"), pair[0].doc_id))

        results: List[RetrievedDocument] = []
        for rank, (cand, sc) in enumerate(scored[:top_k], start=1):
            meta = dict(cand.metadata)
            meta["pre_rerank_score"] = cand.score
            meta["pre_rerank_scale"] = cand.score_scale
            results.append(
                RetrievedDocument(
                    doc_id=cand.doc_id,
                    score=sc,
                    score_scale=self.score_scale,
                    document=cand.document,
                    rank=rank,
                    retriever_name=self.name,
                    metadata=meta,
                )
            )
        return results


class LexicalOverlapReranker:
    """
    Lightweight zero-dependency reranker based on biomedical term overlap + prior rank.
    Outputs bounded scores in [0, 1] (`ScoreScale.NORMALIZED`).
    """

    def __init__(self, *, score_scale: str = ScoreScale.NORMALIZED.value) -> None:
        self.score_scale = str(score_scale)

    def rerank(
        self,
        query: str,
        candidates: Sequence[Any],
        top_k: int = 5,
    ) -> List[RetrievedDocument]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        q_tokens = set(tokenize(query))
        if not q_tokens or not candidates:
            return []

        scored: List[Tuple[RetrievedDocument, float]] = []
        for idx, raw in enumerate(candidates):
            cand = _coerce_candidate(raw, idx)
            title_tokens = set(tokenize(cand.document.title))
            body_tokens = set(tokenize(cand.document.combined_text))
            title_overlap = len(q_tokens & title_tokens) / max(1, len(q_tokens))
            body_overlap = len(q_tokens & body_tokens) / max(1, len(q_tokens))
            score = min(1.0, 0.45 * title_overlap + 0.55 * body_overlap)
            scored.append((cand, round(score, 6)))

        scored.sort(key=lambda pair: (-pair[1], pair[0].rank, pair[0].doc_id))

        results: List[RetrievedDocument] = []
        for rank, (cand, sc) in enumerate(scored[:top_k], start=1):
            meta = dict(cand.metadata)
            meta["pre_rerank_score"] = cand.score
            meta["pre_rerank_scale"] = cand.score_scale
            results.append(
                RetrievedDocument(
                    doc_id=cand.doc_id,
                    score=sc,
                    score_scale=self.score_scale,
                    document=cand.document,
                    rank=rank,
                    retriever_name="lexical_overlap_reranker",
                    metadata=meta,
                )
            )
        return results


class CrossEncoderReranker:
    """
    HuggingFace cross-encoder reranker (default `ncbi/MedCPT-Cross-Encoder`).

    Lazy-imports `torch` and `transformers` only when `rerank()` or `load()` is called,
    preserving zero-dependency imports for users who do not install `[rerank]`.
    """

    def __init__(
        self,
        *,
        model_name: str = MODEL_NAME,
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 16,
        tokenizer: Any = None,
        model: Any = None,
        score_scale: str = ScoreScale.CROSS_ENCODER_LOGIT.value,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.max_length = int(max_length)
        self.batch_size = max(1, int(batch_size))
        self.tokenizer = tokenizer
        self.model = model
        self.score_scale = str(score_scale)

    def _ensure_loaded(self) -> Tuple[Any, Any, str]:
        import torch  # lazy optional dependency
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.tokenizer is None or self.model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # lazy optional dependency
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self.model.to(self.device)
            self.model.eval()
        return self.tokenizer, self.model, self.device

    def score_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        """Compute raw cross-encoder logit scores for `(query, document_text)` pairs."""
        if not pairs:
            return []
        import torch  # lazy optional dependency
        tok, mod, dev = self._ensure_loaded()
        all_scores: List[float] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = [list(p) for p in pairs[start : start + self.batch_size]]
            inputs = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(dev) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = mod(**inputs)
            logits = outputs.logits
            if logits.shape[-1] == 1:
                vec = logits[:, 0]
            else:
                vec = logits[:, -1]
            all_scores.extend(float(x) for x in vec.cpu().tolist())
        return all_scores

    def rerank(
        self,
        query: str,
        candidates: Sequence[Any],
        top_k: int = 5,
    ) -> List[RetrievedDocument]:
        """Score and sort candidates in descending cross-encoder logit order."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not isinstance(query, str) or not query.strip() or not candidates:
            return []

        coerced = [_coerce_candidate(raw, idx) for idx, raw in enumerate(candidates)]
        pairs = [(query, cand.document.combined_text) for cand in coerced]
        scores = self.score_pairs(pairs)

        paired = list(zip(coerced, scores))
        paired.sort(key=lambda item: (-item[1], item[0].doc_id))

        results: List[RetrievedDocument] = []
        for rank, (cand, sc) in enumerate(paired[:top_k], start=1):
            meta = dict(cand.metadata)
            meta["pre_rerank_score"] = cand.score
            meta["pre_rerank_scale"] = cand.score_scale
            results.append(
                RetrievedDocument(
                    doc_id=cand.doc_id,
                    score=float(sc),
                    score_scale=self.score_scale,
                    document=cand.document,
                    rank=rank,
                    retriever_name=f"cross_encoder:{self.model_name}",
                    metadata=meta,
                )
            )
        return results


MedCPTReranker = CrossEncoderReranker


def load_reranker(
    device: Optional[str] = None,
    *,
    model_name: str = MODEL_NAME,
) -> Tuple[Any, Any, str]:
    """Functional helper mirroring MediRAG-Trust's `reranking.reranker.load_reranker`."""
    reranker = CrossEncoderReranker(model_name=model_name, device=device)
    return reranker._ensure_loaded()


def rerank_candidates(
    query: str,
    candidate_indices: Sequence[int],
    corpus: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    model: Any,
    device: str,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Functional helper mirroring MediRAG-Trust's `reranking.reranker.rerank_candidates`.
    Returns legacy-compatible list of dicts with `index`, `pmid`, `title`, `abstract`, `score`.
    """
    if not candidate_indices:
        return []
    reranker = CrossEncoderReranker(tokenizer=tokenizer, model=model, device=device)
    candidates = []
    for idx in candidate_indices:
        i = int(idx)
        raw_doc = corpus[i]
        doc = normalize_document(raw_doc, default_id=str(i))
        candidates.append(
            RetrievedDocument(
                doc_id=doc.doc_id or str(i),
                score=0.0,
                score_scale=ScoreScale.CROSS_ENCODER_LOGIT.value,
                document=doc,
                metadata={"corpus_index": i},
            )
        )
    reranked = reranker.rerank(query, candidates, top_k=top_k)
    return [
        {
            "index": int(item.metadata.get("corpus_index", 0)),
            "pmid": str(item.document.pmid or item.doc_id),
            "title": item.document.title,
            "abstract": item.document.abstract or item.document.text,
            "score": float(item.score),
        }
        for item in reranked
    ]
