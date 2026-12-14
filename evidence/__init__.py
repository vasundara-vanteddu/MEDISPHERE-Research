"""
MEDISPHERE Evidence Compatibility Layer.

Re-exports core evidence verification primitives from the standalone
`medisphere_evidence` toolkit so the MEDISPHERE FastAPI/Next.js application
retains 100% backward compatibility without logic duplication.
"""

from pathlib import Path
import sys

try:
    import medisphere_evidence  # noqa: F401
except ImportError:
    _TOOLKIT_SRC = Path(__file__).resolve().parent.parent / "medisphere-evidence" / "src"
    if _TOOLKIT_SRC.is_dir() and str(_TOOLKIT_SRC) not in sys.path:
        sys.path.insert(0, str(_TOOLKIT_SRC))
