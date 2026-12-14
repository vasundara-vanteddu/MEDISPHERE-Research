"""Compatibility wrapper delegating document metadata validation to medisphere_evidence."""

from medisphere_evidence.validation import (
    DEFAULT_MIN_RECENCY_WEIGHT,
    DEFAULT_RECENCY_DECAY,
    DEFAULT_REFERENCE_YEAR,
    DEFAULT_TYPE_WEIGHTS,
    DEFAULT_UNKNOWN_RECENCY_WEIGHT,
    EXPRESSION_OF_CONCERN_PATTERNS,
    RETRACTION_PATTERNS,
    STUDY_TYPE_PATTERNS,
    YEAR_SEARCH_PATTERNS,
    DocumentMetadata,
    MetadataConfig,
    MetadataExtractor,
    StudyType,
    extract_document_metadata,
)

__all__ = [
    "DEFAULT_MIN_RECENCY_WEIGHT",
    "DEFAULT_RECENCY_DECAY",
    "DEFAULT_REFERENCE_YEAR",
    "DEFAULT_TYPE_WEIGHTS",
    "DEFAULT_UNKNOWN_RECENCY_WEIGHT",
    "DocumentMetadata",
    "EXPRESSION_OF_CONCERN_PATTERNS",
    "MetadataConfig",
    "MetadataExtractor",
    "RETRACTION_PATTERNS",
    "STUDY_TYPE_PATTERNS",
    "StudyType",
    "YEAR_SEARCH_PATTERNS",
    "extract_document_metadata",
]
