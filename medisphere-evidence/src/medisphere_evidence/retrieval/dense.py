"""
Dense Biomedical Retrieval for medisphere-evidence.

Generalized from MediRAG-Trust (`retrieval/dense_retrieval.py` and `build_faiss_index.py`).
Supports:
  1. Pure-Python in-memory cosine similarity index (zero dependencies) with a
     lightweight built-in `TfidfDenseEncoder` or any custom `TextEncoder` Protocol.
  2. Optional lazy-loaded HuggingFace / MedCPT encoders (`ncbi/MedCPT-Query-Encoder`
     and `ncbi/MedCPT-Article-Encoder`) when `torch` and `transformers` are installed.
  3. Optional lazy-loaded FAISS vector index backend when `faiss` is installed.
"""

from collections import Counter
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from medisphere_evidence.config import ScoreScale
from medisphere_evidence.ingestion import BiomedicalDocument, preprocess_corpus
from medisphere_evidence.retrieval.bm25 import tokenize
from medisphere_evidence.retrieval.types import RetrievedDocument


def _l2_normalize(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(float(v) * float(v) for v in vec))
    if norm <= 0.0 or not math.isfinite(norm):
        return [0.0 for _ in vec]
    return [float(v) / norm for v in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


class TfidfDenseEncoder:
    """
    Deterministic zero-dependency L2-normalized TF-IDF encoder for dense cosine search.
    Suitable for offline development, testing, and lightweight retrieval without GPU models.
    """

    def __init__(self, *, max_features: int = 4096) -> None:
        self.max_features = int(max_features)
        self.vocab: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

    def fit(self, documents: Sequence[str]) -> "TfidfDenseEncoder":
        df: Dict[str, int] = {}
        n_docs = len(documents)
        for text in documents:
            for tok in set(tokenize(text)):
                df[tok] = df.get(tok, 0) + 1
        top_terms = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))[: self.max_features]
        self.vocab = {term: idx for idx, (term, _) in enumerate(top_terms)}
        self.idf = {
            term: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0
            for term, count in top_terms
        }
        return self

    def _encode_one(self, text: str) -> List[float]:
        vec = [0.0] * len(self.vocab)
        if not vec:
            return vec
        counts = Counter(tokenize(text))
        total = sum(counts.values()) or 1
        for tok, tf in counts.items():
            idx = self.vocab.get(tok)
            if idx is not None:
                vec[idx] = (tf / total) * self.idf[tok]
        return _l2_normalize(vec)

    def encode_documents(self, documents: Sequence[str]) -> List[List[float]]:
        if not self.vocab:
            self.fit(documents)
        return [self._encode_one(d) for d in documents]

    def encode_queries(self, queries: Sequence[str]) -> List[List[float]]:
        return [self._encode_one(q) for q in queries]


class CallableTextEncoder:
    """Adapter wrapping separate query/document callables or a single embedding callable."""

    def __init__(
        self,
        query_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]],
        doc_fn: Optional[Callable[[Sequence[str]], Sequence[Sequence[float]]]] = None,
    ) -> None:
        self._query_fn = query_fn
        self._doc_fn = doc_fn or query_fn

    def encode_queries(self, queries: Sequence[str]) -> Sequence[Sequence[float]]:
        return self._query_fn(queries)

    def encode_documents(self, documents: Sequence[str]) -> Sequence[Sequence[float]]:
        return self._doc_fn(documents)


class MedCPTEncoder:
    """
    Optional HuggingFace / MedCPT dual-encoder wrapper.
    Lazy-imports `torch` and `transformers` only when loaded/encoded so core imports
    remain zero-dependency.
    """

    def __init__(
        self,
        *,
        query_model_name: str = "ncbi/MedCPT-Query-Encoder",
        article_model_name: str = "ncbi/MedCPT-Article-Encoder",
        device: Optional[str] = None,
        max_length: int = 512,
        query_max_length: int = 64,
        query_tokenizer: Any = None,
        query_model: Any = None,
        article_tokenizer: Any = None,
        article_model: Any = None,
    ) -> None:
        self.query_model_name = query_model_name
        self.article_model_name = article_model_name
        self.device = device
        self.max_length = int(max_length)
        self.query_max_length = int(query_max_length)
        self._query_tokenizer = query_tokenizer
        self._query_model = query_model
        self._article_tokenizer = article_tokenizer
        self._article_model = article_model

    def _ensure_device(self) -> str:
        if self.device is not None:
            return self.device
        import torch  # lazy optional dependency
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def _ensure_query_encoder(self) -> Tuple[Any, Any, str]:
        dev = self._ensure_device()
        if self._query_tokenizer is None or self._query_model is None:
            from transformers import AutoModel, AutoTokenizer  # lazy optional dependency
            self._query_tokenizer = AutoTokenizer.from_pretrained(self.query_model_name)
            self._query_model = AutoModel.from_pretrained(self.query_model_name).to(dev)
            self._query_model.eval()
        return self._query_tokenizer, self._query_model, dev

    def _ensure_article_encoder(self) -> Tuple[Any, Any, str]:
        dev = self._ensure_device()
        if self._article_tokenizer is None or self._article_model is None:
            from transformers import AutoModel, AutoTokenizer  # lazy optional dependency
            self._article_tokenizer = AutoTokenizer.from_pretrained(self.article_model_name)
            self._article_model = AutoModel.from_pretrained(self.article_model_name).to(dev)
            self._article_model.eval()
        return self._article_tokenizer, self._article_model, dev

    def encode_queries(self, queries: Sequence[str]) -> List[List[float]]:
        import torch  # lazy optional dependency
        tok, mod, dev = self._ensure_query_encoder()
        inputs = tok(
            list(queries),
            padding=True,
            truncation=True,
            max_length=self.query_max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = mod(**inputs)
        embs = outputs.last_hidden_state[:, 0, :].cpu().tolist()
        return [_l2_normalize(vec) for vec in embs]

    def encode_documents(self, documents: Sequence[str]) -> List[List[float]]:
        import torch  # lazy optional dependency
        tok, mod, dev = self._ensure_article_encoder()
        inputs = tok(
            list(documents),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = mod(**inputs)
        embs = outputs.last_hidden_state[:, 0, :].cpu().tolist()
        return [_l2_normalize(vec) for vec in embs]


class DenseRetriever:
    """
    Retriever-agnostic dense vector search supporting pure-Python cosine similarity
    or an externally supplied FAISS index (`faiss_index`).
    """

    def __init__(
        self,
        documents: Optional[Iterable[Any]] = None,
        *,
        encoder: Optional[Any] = None,
        embeddings: Optional[Sequence[Sequence[float]]] = None,
        faiss_index: Optional[Any] = None,
        normalize_vectors: bool = True,
        score_scale: str = ScoreScale.COSINE_SIMILARITY.value,
    ) -> None:
        self.encoder = encoder if encoder is not None else TfidfDenseEncoder()
        self.normalize_vectors = bool(normalize_vectors)
        self.score_scale = str(score_scale)
        self.documents: List[BiomedicalDocument] = []
        self.embeddings: List[List[float]] = []
        self.faiss_index = faiss_index

        if documents is not None:
            self.index_documents(documents, embeddings=embeddings, faiss_index=faiss_index)

    def index_documents(
        self,
        documents: Iterable[Any],
        *,
        embeddings: Optional[Sequence[Sequence[float]]] = None,
        faiss_index: Optional[Any] = None,
    ) -> int:
        """Index normalized documents using precomputed vectors, FAISS index, or `self.encoder`."""
        self.documents = preprocess_corpus(documents, require_id=False, require_text=False, deduplicate=False)
        self.faiss_index = faiss_index if faiss_index is not None else self.faiss_index

        if self.faiss_index is not None:
            self.embeddings = [list(map(float, v)) for v in embeddings] if embeddings is not None else []
            return len(self.documents)

        if embeddings is not None:
            vecs = [[float(x) for x in v] for v in embeddings]
            if len(vecs) != len(self.documents):
                raise ValueError("embeddings length must match documents length.")
        elif self.documents:
            texts = [d.combined_text for d in self.documents]
            vecs = [[float(x) for x in v] for v in self.encoder.encode_documents(texts)]
        else:
            vecs = []

        self.embeddings = [_l2_normalize(v) if self.normalize_vectors else v for v in vecs]
        return len(self.documents)

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievedDocument]:
        """Retrieve top-k documents by cosine/inner-product similarity."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not isinstance(query, str) or not query.strip() or not self.documents:
            return []

        q_vecs = self.encoder.encode_queries([query])
        q_vec = [float(x) for x in q_vecs[0]]
        if self.normalize_vectors:
            q_vec = _l2_normalize(q_vec)
        if not any(v != 0.0 for v in q_vec):
            return []

        if self.faiss_index is not None:
            import numpy as np  # lazy optional dependency
            q_arr = np.asarray([q_vec], dtype="float32")
            scores_arr, indices_arr = self.faiss_index.search(q_arr, min(top_k, len(self.documents)))
            scored_pairs: List[Tuple[int, float]] = []
            for idx, sc in zip(indices_arr[0], scores_arr[0]):
                i_idx = int(idx)
                if i_idx != -1 and 0 <= i_idx < len(self.documents):
                    val = float(sc)
                    if self.score_scale == ScoreScale.COSINE_SIMILARITY.value:
                        val = max(-1.0, min(1.0, val))
                    scored_pairs.append((i_idx, val))
        else:
            if not self.embeddings:
                return []
            raw_scores = [_dot(q_vec, d_vec) for d_vec in self.embeddings]
            if self.score_scale == ScoreScale.COSINE_SIMILARITY.value:
                raw_scores = [max(-1.0, min(1.0, s)) for s in raw_scores]
            require_positive = isinstance(self.encoder, TfidfDenseEncoder)
            candidate_indices = [
                i for i, sc in enumerate(raw_scores)
                if (not require_positive) or sc > 0.0
            ]
            ranked = sorted(candidate_indices, key=lambda i: (-raw_scores[i], i))[:top_k]
            scored_pairs = [(i, float(raw_scores[i])) for i in ranked]

        results: List[RetrievedDocument] = []
        for rank, (idx, score_val) in enumerate(scored_pairs, start=1):
            doc = self.documents[idx]
            results.append(
                RetrievedDocument(
                    doc_id=doc.doc_id or f"doc_{idx}",
                    score=float(score_val),
                    score_scale=self.score_scale,
                    document=doc,
                    rank=rank,
                    retriever_name="dense",
                    metadata={"corpus_index": idx},
                )
            )
        return results


def encode_query(query: str, tokenizer: Any, model: Any, device: str) -> Any:
    """Functional helper mirroring MediRAG-Trust's `dense_retrieval.encode_query`."""
    encoder = MedCPTEncoder(device=device, query_tokenizer=tokenizer, query_model=model)
    import numpy as np  # lazy optional dependency
    vec = encoder.encode_queries([query])[0]
    return np.asarray([vec], dtype="float32")


def dense_search(
    query: str,
    tokenizer: Any,
    model: Any,
    index: Any,
    device: str,
    top_k: int = 10,
) -> List[Tuple[int, float]]:
    """Functional helper mirroring MediRAG-Trust's `dense_retrieval.dense_search`."""
    q_emb = encode_query(query, tokenizer, model, device)
    scores, indices = index.search(q_emb, top_k)
    return [
        (int(idx), float(sc))
        for idx, sc in zip(indices[0], scores[0])
        if int(idx) != -1
    ]
