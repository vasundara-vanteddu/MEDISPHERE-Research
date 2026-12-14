"""
BM25 Lexical Retrieval for medisphere-evidence.

Extracted and generalized from MediRAG-Trust (`retrieval/bm25.py`).
Uses a built-in zero-dependency pure-Python Okapi BM25 implementation by default,
with an optional lazy-loaded `rank_bm25` backend (`backend="rank_bm25"`).
"""

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from medisphere_evidence.config import ScoreScale
from medisphere_evidence.ingestion import BiomedicalDocument, preprocess_corpus
from medisphere_evidence.retrieval.types import RetrievedDocument


_TOKEN_RE = re.compile(r"\b\w+\b")


def tokenize(text: str) -> List[str]:
    """Biomedical regex tokenizer extracted from MediRAG-Trust BM25 pipeline."""
    if not text:
        return []
    return _TOKEN_RE.findall(str(text).lower())


class PureOkapiBM25:
    """Pure Python standard-library Okapi BM25 index (compatible with BM25Okapi)."""

    def __init__(
        self,
        tokenized_corpus: Sequence[Sequence[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.epsilon = float(epsilon)
        self.corpus_size = len(tokenized_corpus)
        self.doc_freqs: List[Dict[str, int]] = []
        self.doc_len: List[int] = []
        self.idf: Dict[str, float] = {}

        nd: Dict[str, int] = {}
        total_len = 0
        for tokens in tokenized_corpus:
            tok_list = list(tokens)
            self.doc_len.append(len(tok_list))
            total_len += len(tok_list)
            freqs = dict(Counter(tok_list))
            self.doc_freqs.append(freqs)
            for word in freqs:
                nd[word] = nd.get(word, 0) + 1

        self.avgdl = (total_len / self.corpus_size) if self.corpus_size > 0 else 0.0
        idf_sum = 0.0
        negative_idfs: List[str] = []
        for word, freq in nd.items():
            idf_val = math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
            self.idf[word] = idf_val
            idf_sum += idf_val
            if idf_val < 0:
                negative_idfs.append(word)

        average_idf = (idf_sum / len(self.idf)) if self.idf else 0.0
        eps = self.epsilon * average_idf
        for word in negative_idfs:
            self.idf[word] = eps

    def get_scores(self, query_tokens: Sequence[str]) -> List[float]:
        """Compute Okapi BM25 scores for all indexed documents."""
        if self.corpus_size == 0 or not query_tokens:
            return [0.0] * self.corpus_size

        scores = [0.0] * self.corpus_size
        avgdl = self.avgdl if self.avgdl > 0 else 1.0
        for token in query_tokens:
            idf = self.idf.get(token)
            if idf is None:
                continue
            for idx, (freqs, dl) in enumerate(zip(self.doc_freqs, self.doc_len)):
                tf = freqs.get(token, 0)
                if tf <= 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                scores[idx] += idf * (tf * (self.k1 + 1.0) / denom)
        return scores


class BM25Retriever:
    """
    Standalone BM25 biomedical retriever satisfying the `Retriever` Protocol.
    """

    def __init__(
        self,
        documents: Optional[Iterable[Any]] = None,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        backend: str = "pure_python",
    ) -> None:
        if backend not in ("pure_python", "rank_bm25", "auto"):
            raise ValueError(f"Unsupported BM25 backend={backend!r}; expected 'pure_python', 'rank_bm25', or 'auto'.")
        self.k1 = float(k1)
        self.b = float(b)
        self.backend = backend
        self.documents: List[BiomedicalDocument] = []
        self._index: Any = None
        if documents is not None:
            self.index_documents(documents)

    def _build_index_from_tokens(self, tokenized_corpus: List[List[str]]) -> Any:
        if self.backend == "rank_bm25":
            from rank_bm25 import BM25Okapi  # lazy optional dependency
            return BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
        if self.backend == "auto":
            try:
                from rank_bm25 import BM25Okapi  # optional speedup if installed
                return BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
            except ImportError:
                pass
        return PureOkapiBM25(tokenized_corpus, k1=self.k1, b=self.b)

    def index_documents(self, documents: Iterable[Any]) -> int:
        """Normalize and index biomedical documents. Returns count indexed."""
        self.documents = preprocess_corpus(documents, require_id=False, require_text=False, deduplicate=False)
        tokenized = [tokenize(doc.combined_text) for doc in self.documents]
        self._index = self._build_index_from_tokens(tokenized)
        return len(self.documents)

    def score_all(self, query: str) -> List[float]:
        """Return raw BM25 scores aligned with `self.documents`."""
        if self._index is None or not self.documents:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return [0.0] * len(self.documents)
        raw_scores = self._index.get_scores(q_tokens)
        return [float(s) for s in raw_scores]

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        *,
        include_non_positive: bool = False,
    ) -> List[RetrievedDocument]:
        """Retrieve the top-k highest-scoring documents for `query`."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not isinstance(query, str) or not query.strip() or not self.documents:
            return []

        scores = self.score_all(query)
        candidate_indices = [
            i for i, sc in enumerate(scores)
            if include_non_positive or sc > 0.0
        ]
        ranked_indices = sorted(
            candidate_indices,
            key=lambda i: (-scores[i], i),
        )[:top_k]

        results: List[RetrievedDocument] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            doc = self.documents[idx]
            results.append(
                RetrievedDocument(
                    doc_id=doc.doc_id or f"doc_{idx}",
                    score=float(scores[idx]),
                    score_scale=ScoreScale.BM25.value,
                    document=doc,
                    rank=rank,
                    retriever_name="bm25",
                    metadata={"corpus_index": idx},
                )
            )
        return results

    def save(self, path: str | Path) -> str:
        """Persist corpus + BM25 parameters safely as JSON (no arbitrary pickle loading)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "medisphere_bm25_json_v1",
            "k1": self.k1,
            "b": self.b,
            "backend": "pure_python",
            "documents": [d.to_dict() for d in self.documents],
        }
        target.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        return str(target)

    @classmethod
    def load(cls, path: str | Path, *, backend: Optional[str] = None) -> "BM25Retriever":
        """Load a previously saved JSON BM25 index."""
        p = Path(path)
        payload = json.loads(p.read_text(encoding="utf-8"))
        if payload.get("format") != "medisphere_bm25_json_v1":
            raise ValueError(f"Unsupported BM25 index file format at {p}.")
        inst = cls(
            k1=float(payload.get("k1", 1.5)),
            b=float(payload.get("b", 0.75)),
            backend=backend or str(payload.get("backend", "pure_python")),
        )
        inst.index_documents(payload.get("documents", []))
        return inst


def build_bm25_index(
    corpus: Sequence[Mapping[str, Any]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
    backend: str = "pure_python",
) -> BM25Retriever:
    """Functional helper mirroring `retrieval.bm25.build_bm25_index`."""
    return BM25Retriever(corpus, k1=k1, b=b, backend=backend)


def bm25_search(bm25: Any, query: str, top_k: int = 10) -> List[int]:
    """
    Functional helper mirroring `retrieval.bm25.bm25_search`.

    Supports both `BM25Retriever` and raw `BM25Okapi` / `PureOkapiBM25` objects.
    Returns ranked corpus integer indices.
    """
    if isinstance(bm25, BM25Retriever):
        return [
            int(res.metadata["corpus_index"])
            for res in bm25.retrieve(query, top_k=top_k)
        ]
    q_tokens = tokenize(query)
    if not q_tokens:
        return []
    scores = [float(s) for s in bm25.get_scores(q_tokens)]
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:top_k]
