"""
MEDISPHERE Compatibility Wrapper for Claim Extraction.

Binds the host application's `LLAMA_SERVER_URL` and `requests.post` while
delegating parsing and orchestration to `medisphere_evidence.experimental`.
"""

import requests

from generation.llm import LLAMA_SERVER_URL
from medisphere_evidence.experimental.claim_extractor import (
    _clean_claim_dict,
    _extract_complete_claim_objects,
    _parse_json_response,
    extract_claims as _toolkit_extract_claims,
)


def extract_claims(
    title,
    abstract,
    pmid=None,
    max_tokens=850,
    timeout=120,
):
    """Extract structured clinical claims using the configured local Qwen endpoint."""
    result = _toolkit_extract_claims(
        title=title,
        abstract=abstract,
        pmid=pmid,
        max_tokens=max_tokens,
        timeout=timeout,
        endpoint_url=LLAMA_SERVER_URL,
        post_fn=requests.post,
    )
    if result.get("error") == "Local LLM server is unavailable.":
        result["error"] = "Local Qwen server is unavailable."
    elif result.get("error") == "LLM claim extraction timed out.":
        result["error"] = "Qwen claim extraction timed out."
    return result


__all__ = [
    "_clean_claim_dict",
    "_extract_complete_claim_objects",
    "_parse_json_response",
    "extract_claims",
    "requests",
]
