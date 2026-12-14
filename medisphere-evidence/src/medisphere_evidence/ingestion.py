"""
Biomedical Document Ingestion and Preprocessing for medisphere-evidence.

Pure Python standard library (zero dependencies). Generalized from MEDISPHERE's
PubMed preprocessing utilities without hardcoded corpus paths.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from medisphere_evidence.schemas import EvidenceItem, _clone_metadata_value, _sanitize_json_value


def clean_text(text: Any) -> str:
    """Normalize line breaks and collapse redundant whitespace safely."""
    if text is None:
        return ""
    cleaned = str(text).replace("\r", " ").replace("\n", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


@dataclass
class BiomedicalDocument:
    """Normalized biomedical document representation for indexing and retrieval."""

    doc_id: str
    title: str
    text: str
    pmid: Optional[str] = None
    abstract: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.doc_id = str(self.doc_id).strip()
        self.title = clean_text(self.title)
        self.abstract = clean_text(self.abstract or self.text)
        self.text = clean_text(self.text or self.abstract)
        if self.pmid is not None:
            pmid_clean = str(self.pmid).strip()
            self.pmid = pmid_clean or None
        if isinstance(self.metadata, Mapping):
            self.metadata = _clone_metadata_value(dict(self.metadata))
        else:
            self.metadata = {}

    @property
    def combined_text(self) -> str:
        """Combined title + body string used by lexical and dense retrievers."""
        if self.title and self.text and not self.text.startswith(self.title):
            return f"{self.title}. {self.text}"
        return self.text or self.title

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "pmid": self.pmid,
            "title": self.title,
            "abstract": self.abstract,
            "text": self.text,
            "metadata": _sanitize_json_value(self.metadata),
        }

    def to_evidence_item(
        self,
        *,
        score: float = 0.0,
        score_scale: Optional[str] = None,
        source_type: Optional[str] = None,
    ) -> EvidenceItem:
        """Convert to a gate-ready EvidenceItem preserving provenance metadata."""
        meta = _clone_metadata_value(self.metadata)
        if self.pmid and "pmid" not in meta:
            meta["pmid"] = self.pmid
        return EvidenceItem(
            source_id=self.doc_id or (self.pmid or ""),
            title=self.title,
            text=self.abstract or self.text,
            score=score,
            source_type=source_type or ("pubmed" if self.pmid else "generic"),
            score_scale=score_scale,
            metadata=meta,
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, default_id: Optional[str] = None) -> "BiomedicalDocument":
        return normalize_document(raw, default_id=default_id)


_METADATA_KEYS = (
    "publication_year",
    "year",
    "YEAR",
    "publication_type",
    "study_type",
    "study_design",
    "pub_type",
    "pubtype",
    "publication_types",
    "is_retracted",
    "has_expression_of_concern",
    "retraction_verified",
    "retraction_checked",
    "retraction_source",
    "retraction_signal",
    "comments_corrections",
    "journal",
    "population",
    "setting",
    "human_subject_status",
    "evidence_applicability",
    "applicability",
    "organism",
    "species",
    "mesh_terms",
    "MESHES",
    "intervention",
    "comparator",
    "outcome",
    "duration",
    "source",
)


def normalize_document(
    raw: Any,
    *,
    default_id: Optional[str] = None,
) -> BiomedicalDocument:
    """
    Normalize heterogeneous document formats into a `BiomedicalDocument`.

    Supports `BiomedicalDocument`, `EvidenceItem`, PubMed dicts (`pmid`, `title`,
    `abstract`), generic dicts (`doc_id`/`id`/`source_id`, `text`/`content`/`passage`),
    and PubMedQA-style records (`CONTEXTS` list, `QUESTION`, `MESHES`, `YEAR`).
    """
    if isinstance(raw, BiomedicalDocument):
        return BiomedicalDocument(
            doc_id=raw.doc_id,
            title=raw.title,
            text=raw.text,
            pmid=raw.pmid,
            abstract=raw.abstract,
            metadata=raw.metadata,
        )

    if isinstance(raw, EvidenceItem):
        return BiomedicalDocument(
            doc_id=raw.source_id,
            title=raw.title,
            text=raw.text,
            pmid=raw.metadata.get("pmid") if raw.source_type == "pubmed" else None,
            abstract=raw.text,
            metadata=raw.metadata,
        )

    if not isinstance(raw, Mapping):
        raise TypeError(f"Unsupported document record type: {type(raw).__name__}")

    raw_doc_id = (
        raw.get("doc_id")
        or raw.get("source_id")
        or raw.get("pmid")
        or raw.get("id")
        or default_id
        or ""
    )
    doc_id = str(raw_doc_id).strip()
    raw_pmid = raw.get("pmid")
    pmid = str(raw_pmid).strip() if raw_pmid is not None and str(raw_pmid).strip() else None

    title = clean_text(raw.get("title") or raw.get("QUESTION") or "")

    raw_text = (
        raw.get("abstract")
        or raw.get("text")
        or raw.get("content")
        or raw.get("passage")
    )
    if raw_text is None and isinstance(raw.get("CONTEXTS"), Sequence) and not isinstance(raw.get("CONTEXTS"), str):
        raw_text = " ".join(str(part) for part in raw["CONTEXTS"] if part)
    text_clean = clean_text(raw_text or "")

    nested_meta = raw.get("metadata")
    meta: Dict[str, Any] = _clone_metadata_value(dict(nested_meta)) if isinstance(nested_meta, Mapping) else {}
    for key in _METADATA_KEYS:
        if key not in raw or raw[key] is None:
            continue
        target_key = "year" if key == "YEAR" else ("mesh_terms" if key == "MESHES" else key)
        if target_key in meta:
            continue
        val = raw[key]
        if isinstance(val, str) and not val.strip():
            continue
        if isinstance(val, (list, tuple, set)) and len(val) == 0:
            continue
        meta[target_key] = _clone_metadata_value(val)

    return BiomedicalDocument(
        doc_id=doc_id,
        title=title,
        text=text_clean,
        pmid=pmid,
        abstract=text_clean,
        metadata=meta,
    )


def preprocess_corpus(
    records: Iterable[Any],
    *,
    require_id: bool = True,
    require_text: bool = True,
    deduplicate: bool = True,
) -> List[BiomedicalDocument]:
    """
    Clean and normalize a stream of raw biomedical records into `BiomedicalDocument`s.
    Optionally deduplicates on `doc_id` preserving first occurrence.
    """
    docs: List[BiomedicalDocument] = []
    seen_ids = set()

    for idx, rec in enumerate(records):
        doc = normalize_document(rec, default_id=None if require_id else f"doc_{idx}")
        if require_id and not doc.doc_id:
            continue
        if require_text and not (doc.text or doc.title):
            continue
        if deduplicate and doc.doc_id:
            if doc.doc_id in seen_ids:
                continue
            seen_ids.add(doc.doc_id)
        docs.append(doc)

    return docs


def chunk_document(
    doc: Any,
    *,
    max_words: int = 250,
    overlap_words: int = 40,
) -> List[BiomedicalDocument]:
    """
    Split a long biomedical document deterministically by word window while
    preserving parent `doc_id`, `pmid`, `title`, and bibliographic `metadata`.
    """
    if max_words < 1:
        raise ValueError("max_words must be >= 1.")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words.")

    norm = normalize_document(doc)
    words = norm.text.split()
    if len(words) <= max_words:
        return [norm]

    chunks: List[BiomedicalDocument] = []
    step = max_words - overlap_words
    start = 0
    chunk_idx = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        chunk_text = " ".join(words[start:end])
        meta = _clone_metadata_value(norm.metadata)
        meta["parent_doc_id"] = norm.doc_id
        meta["chunk_index"] = chunk_idx
        chunks.append(
            BiomedicalDocument(
                doc_id=f"{norm.doc_id}#chunk{chunk_idx}",
                title=norm.title,
                text=chunk_text,
                pmid=norm.pmid,
                abstract=chunk_text,
                metadata=meta,
            )
        )
        if end >= len(words):
            break
        start += step
        chunk_idx += 1

    return chunks


def load_documents_json(path: str | Path, *, require_id: bool = True, require_text: bool = True) -> List[BiomedicalDocument]:
    """Load and preprocess a JSON corpus list or PMID-keyed mapping."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, Mapping):
        records: List[Dict[str, Any]] = []
        for k, v in payload.items():
            if isinstance(v, Mapping):
                row = dict(v)
                row.setdefault("doc_id", str(k))
                records.append(row)
        return preprocess_corpus(records, require_id=require_id, require_text=require_text)
    if isinstance(payload, list):
        return preprocess_corpus(payload, require_id=require_id, require_text=require_text)
    raise ValueError(f"Unsupported JSON corpus structure at {p}: expected list or mapping.")


def load_documents_jsonl(path: str | Path, *, require_id: bool = True, require_text: bool = True) -> List[BiomedicalDocument]:
    """Load and preprocess a newline-delimited JSON (JSONL) biomedical corpus."""
    p = Path(path)
    records: List[Any] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return preprocess_corpus(records, require_id=require_id, require_text=require_text)
