"""Compatibility wrapper delegating citation construction to `medisphere_evidence.pipeline`."""

from pathlib import Path
import sys

try:
    import medisphere_evidence  # noqa: F401
except ImportError:
    _TOOLKIT_SRC = Path(__file__).resolve().parent.parent / "medisphere-evidence" / "src"
    if _TOOLKIT_SRC.is_dir() and str(_TOOLKIT_SRC) not in sys.path:
        sys.path.insert(0, str(_TOOLKIT_SRC))

from medisphere_evidence.pipeline import build_citations as _toolkit_build_citations


def build_citations(evidence_results):
    """Preserve exact host CitationModel keys while delegating formatting to `medisphere_evidence`."""
    return [
        {
            "pmid": str(c["pmid"]),
            "title": c["title"],
            "abstract": c["abstract"],
            "score": float(c["score"]),
            "rank": int(c["rank"]),
        }
        for c in _toolkit_build_citations(evidence_results)
    ]


__all__ = ["build_citations"]
