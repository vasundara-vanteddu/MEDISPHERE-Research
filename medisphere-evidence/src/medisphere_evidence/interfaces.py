"""
Dependency injection interfaces (Protocols) for medisphere-evidence.

External users and host applications can replace any stage of the gate
without subclassing internal implementations.
"""

from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, runtime_checkable

from medisphere_evidence.config import NormalizedScore
from medisphere_evidence.schemas import EvidenceItem


@runtime_checkable
class ScoreNormalizer(Protocol):
    """Transforms a raw retriever score into a NormalizedScore."""

    def normalize(self, raw_score: float, item: Optional[EvidenceItem] = None) -> NormalizedScore:
        ...


@runtime_checkable
class RiskClassifier(Protocol):
    """Classifies a user query into a clinical risk tier."""

    def classify(self, query: str) -> Any:
        ...


@runtime_checkable
class MetadataValidator(Protocol):
    """Extracts and scores bibliographic/integrity metadata for an evidence document."""

    def extract(self, doc: Mapping[str, Any]) -> Any:
        ...


@runtime_checkable
class ConflictDetector(Protocol):
    """Assesses pairwise clinical conflict across verified documents."""

    def detect_conflicts(self, verified_docs: Sequence[Mapping[str, Any]]) -> Any:
        ...


@runtime_checkable
class ClaimLLMClient(Protocol):
    """Abstract chat/completion interface for optional experimental Claim Intelligence."""

    def complete(self, system_prompt: str, user_prompt: str, *, max_tokens: int = 850, timeout: int = 90) -> str:
        ...


@runtime_checkable
class ClaimExtractorProtocol(Protocol):
    """Extracts structured claims from a document title and text."""

    def extract(self, title: str, abstract: str, pmid: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        ...


@runtime_checkable
class ClaimComparatorProtocol(Protocol):
    """Compares two extracted claims conservatively."""

    def compare(self, claim_a: Mapping[str, Any], claim_b: Mapping[str, Any]) -> Dict[str, Any]:
        ...


@runtime_checkable
class TextEncoder(Protocol):
    """Encodes biomedical queries or documents into dense numeric vectors."""

    def encode_queries(self, queries: Sequence[str]) -> Sequence[Sequence[float]]:
        ...

    def encode_documents(self, documents: Sequence[str]) -> Sequence[Sequence[float]]:
        ...


@runtime_checkable
class Retriever(Protocol):
    """Retrieves scored candidate documents for a query."""

    def retrieve(self, query: str, top_k: int = 10) -> Sequence[Any]:
        ...


@runtime_checkable
class Reranker(Protocol):
    """Reranks retrieved candidate documents for a query."""

    def rerank(self, query: str, candidates: Sequence[Any], top_k: int = 5) -> Sequence[Any]:
        ...


@runtime_checkable
class AnswerGenerator(Protocol):
    """Generates an optional grounded response from verified evidence and gate state."""

    def generate(self, query: str, evidence: Sequence[Any], gate_result: Any) -> str:
        ...
