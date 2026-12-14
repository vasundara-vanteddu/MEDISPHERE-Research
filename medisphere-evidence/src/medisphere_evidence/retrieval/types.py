"""
Common retrieval output record for medisphere-evidence.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from medisphere_evidence.ingestion import BiomedicalDocument
from medisphere_evidence.schemas import EvidenceItem, _sanitize_json_value


@dataclass
class RetrievedDocument:
    """Scored candidate returned by any sparse, dense, hybrid, or reranking stage."""

    doc_id: str
    score: float
    score_scale: str
    document: BiomedicalDocument
    rank: int = 1
    retriever_name: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_evidence_item(self) -> EvidenceItem:
        """Convert into a TriStateEvidenceGate-ready EvidenceItem with provenance."""
        meta = dict(self.document.metadata)
        for k, v in self.metadata.items():
            meta.setdefault(k, v)
        if self.document.pmid and "pmid" not in meta:
            meta["pmid"] = self.document.pmid
        meta.setdefault("retrieval_rank", self.rank)
        meta.setdefault("retriever", self.retriever_name)
        return EvidenceItem(
            source_id=self.doc_id or (self.document.pmid or ""),
            title=self.document.title,
            text=self.document.abstract or self.document.text,
            score=float(self.score),
            source_type="pubmed" if self.document.pmid else "generic",
            score_scale=self.score_scale,
            metadata=meta,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "pmid": self.document.pmid,
            "title": self.document.title,
            "abstract": self.document.abstract or self.document.text,
            "score": round(float(self.score), 6),
            "score_scale": self.score_scale,
            "rank": self.rank,
            "retriever_name": self.retriever_name,
            "metadata": _sanitize_json_value(self.document.metadata),
        }
