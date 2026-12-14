import logging
import os
from pathlib import Path


logger = logging.getLogger(__name__)


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DEMO_DIR = PROJECT_ROOT / "demo"

DEMO_CORPUS_PATH = Path(
    os.getenv(
        "MEDISPHERE_DEMO_CORPUS_PATH",
        str(DEMO_DIR / "synthetic_biomedical_corpus.json"),
    )
)


# --------------------------------------------------
# Runtime mode helpers
# --------------------------------------------------

def get_runtime_mode(mode: str | None = None) -> str:
    """Resolve MEDISPHERE runtime mode ('demo' or 'full'), defaulting safely to 'demo'."""
    raw = (mode if mode is not None else os.getenv("MEDISPHERE_MODE", "demo")).strip().lower()
    if not raw:
        return "demo"
    if raw in ("demo", "full"):
        return raw
    logger.warning("Unknown MEDISPHERE_MODE=%r; falling back safely to 'demo'.", raw)
    return "demo"


def is_env_flag_enabled(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# --------------------------------------------------
# Model names
# --------------------------------------------------

MEDCPT_QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"

MEDCPT_ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"

MEDCPT_RERANKER_MODEL = "ncbi/MedCPT-Cross-Encoder"

LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"


# --------------------------------------------------
# Retrieval configuration
# --------------------------------------------------

DEFAULT_CANDIDATE_K = 10

DEFAULT_TOP_K = 5

RRF_K = 60


# --------------------------------------------------
# Evidence verification
# --------------------------------------------------

EVIDENCE_THRESHOLD = 5.0

MIN_EVIDENCE = 2


# --------------------------------------------------
# Generation
# --------------------------------------------------

MAX_NEW_TOKENS = 400

# --------------------------------------------------
# Retrieval artifacts
# --------------------------------------------------

CORPUS_PATH = Path(
    os.getenv(
        "MEDISPHERE_CORPUS_PATH",
        str(DATA_DIR / "pubmed_corpus" / "pubmed_abstracts_final.json"),
    )
)

BM25_INDEX_PATH = Path(
    os.getenv(
        "MEDISPHERE_BM25_INDEX_PATH",
        str(ARTIFACTS_DIR / "bm25_index.pkl"),
    )
)

FAISS_INDEX_PATH = Path(
    os.getenv(
        "MEDISPHERE_FAISS_INDEX_PATH",
        str(ARTIFACTS_DIR / "faiss_index.bin"),
    )
)