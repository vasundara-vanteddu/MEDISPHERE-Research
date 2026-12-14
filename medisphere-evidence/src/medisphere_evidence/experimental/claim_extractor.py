"""
Experimental Claim-Level Evidence Extractor (Dependency-Injected).

Does NOT bind to a hardcoded local LLM server or require `requests` at import time.
Callers may inject any `ClaimLLMClient`, HTTP `endpoint_url`, or `post_fn`.
"""

import json
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Optional

from medisphere_evidence.interfaces import ClaimLLMClient

_NULL_STRINGS = {"null", "none", "n/a", "na", "not reported", "unknown", ""}


def _clean_claim_dict(raw_claim):
    """Normalize LLM-returned null-like placeholders to None while preserving real data."""
    if not isinstance(raw_claim, dict):
        return None
    cleaned = {}
    for k, v in raw_claim.items():
        if isinstance(v, str) and v.strip().lower() in _NULL_STRINGS:
            cleaned[k] = None
        else:
            cleaned[k] = v
    return cleaned


def _extract_complete_claim_objects(text):
    """
    Recover complete JSON objects from a possibly truncated `"claims": [ ...` array.
    Tracks string literals and escape sequences so braces inside strings are ignored.
    """
    match = re.search(r'"claims"\s*:\s*\[', text)
    if not match:
        return []

    i = match.end()
    n = len(text)
    recovered = []

    while i < n:
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n or text[i] == "]":
            break
        if text[i] != "{":
            break

        start = i
        depth = 0
        in_string = False
        escaped = False

        while i < n:
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        obj_str = text[start:i + 1]
                        obj_str = re.sub(r",\s*([\]}])", r"\1", obj_str)
                        try:
                            parsed_obj = json.loads(obj_str)
                            if isinstance(parsed_obj, dict):
                                recovered.append(parsed_obj)
                        except json.JSONDecodeError:
                            pass
                        i += 1
                        break
            i += 1
        else:
            break

    return recovered


def _parse_json_response(content):
    """Safely parse JSON returned by an LLM, recovering complete claims if truncated."""
    if not content or not isinstance(content, str):
        raise ValueError("Empty model response.")

    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    if start == -1:
        raise ValueError("No valid JSON object found in model response.")

    snippet = cleaned[start:]
    end = snippet.rfind("}")
    if end != -1:
        candidate = snippet[:end + 1]
        candidate = re.sub(r",\s*([\]}])", r"\1", candidate)
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and isinstance(parsed.get("claims"), list):
                return {
                    "claims": [c for c in (_clean_claim_dict(x) for x in parsed["claims"]) if c is not None],
                    "truncated": False,
                }
        except json.JSONDecodeError:
            pass

    recovered = _extract_complete_claim_objects(snippet)
    if recovered:
        return {
            "claims": [c for c in (_clean_claim_dict(x) for x in recovered) if c is not None],
            "truncated": True,
        }

    raise ValueError("No valid JSON object found in model response.")


def build_extraction_prompts(title: str, abstract: str, pmid: Optional[Any] = None):
    """Construct the clinical claim extraction system and user prompts."""
    system_prompt = """You are a clinical research evidence extraction system.

Extract ONLY information explicitly supported by the supplied title and abstract.
Do not invent or infer unstated statistics, populations, interventions, comparators, or outcomes.
Do NOT confuse association with causation.

Extraction rules:
- Populate intervention, comparator, population, and outcome whenever explicitly named in the title or abstract, regardless of wording (e.g. "A or B", "A versus B", "compared with", "with vs without").
- For descriptive, design, or protocol abstracts that name the intervention, comparator, population, and target outcomes without reporting final results yet, populate those fields and set "effect_direction" to "UNCERTAIN" with statistical fields as null.
- Preserve exact reported effect measures (e.g. "OR 0.79", "RR 1.41", "HR 0.62"), confidence intervals, p-values, study design, sample size, and timepoints verbatim when stated.
- Keep "supporting_text" concise (1 short sentence or verbatim clause from the abstract).
- Extract at most 4 primary claims (one per distinct clinical outcome).
- Return compact, valid JSON only (no Markdown fences, no commentary). Use null when a field is genuinely unreported.

Required JSON structure:
{"claims":[{"intervention":null,"comparator":null,"population":null,"outcome":null,"effect_direction":"BENEFICIAL | HARMFUL | NEUTRAL | UNCERTAIN","effect_measure":null,"confidence_interval":null,"p_value":null,"study_design":null,"sample_size":null,"timepoint":null,"supporting_text":null}]}"""

    user_prompt = f"""Extract clinical claims from this research paper.

PMID: {pmid}

TITLE:
{title}

ABSTRACT:
{abstract}

Remember:
- Use null only when information is genuinely absent from title and abstract.
- Preserve exact reported numbers, effect measures, CIs, p-values, and follow-up timepoints.
- Output compact valid JSON only."""
    return system_prompt, user_prompt


def _stdlib_http_complete(
    endpoint_url: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 850,
    timeout: int = 120,
) -> str:
    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def extract_claims(
    title: str,
    abstract: str,
    pmid: Optional[Any] = None,
    max_tokens: int = 850,
    timeout: int = 120,
    *,
    llm_client: Optional[ClaimLLMClient] = None,
    endpoint_url: Optional[str] = None,
    post_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """
    Extract structured clinical claims from a research abstract using an injected
    LLM client or HTTP endpoint.
    """
    if not title or not abstract:
        return {
            "status": "invalid_input",
            "pmid": str(pmid) if pmid is not None else None,
            "claims": [],
            "error": "Title and abstract are required.",
        }

    system_prompt, user_prompt = build_extraction_prompts(title, abstract, pmid=pmid)

    try:
        if llm_client is not None:
            content = llm_client.complete(
                system_prompt,
                user_prompt,
                max_tokens=max_tokens,
                timeout=timeout,
            )
        elif post_fn is not None:
            if not endpoint_url:
                raise ValueError("endpoint_url is required when using post_fn.")
            payload = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            response = post_fn(endpoint_url, json=payload, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        elif endpoint_url is not None:
            content = _stdlib_http_complete(
                endpoint_url,
                system_prompt,
                user_prompt,
                max_tokens=max_tokens,
                timeout=timeout,
            )
        else:
            return {
                "status": "failed",
                "pmid": str(pmid) if pmid is not None else None,
                "claims": [],
                "error": "No LLM client or endpoint_url configured for claim extraction.",
            }

        parsed = _parse_json_response(content)
        claims = parsed.get("claims", [])
        if not isinstance(claims, list):
            raise ValueError("Model returned an invalid claims structure.")

        return {
            "status": "success",
            "pmid": str(pmid) if pmid is not None else None,
            "claims": claims,
            "error": None,
        }

    except Exception as exc:
        cls_name = type(exc).__name__
        if "ConnectionError" in cls_name or isinstance(exc, (urllib.error.URLError, ConnectionError)):
            error = "Local LLM server is unavailable."
        elif "Timeout" in cls_name or isinstance(exc, TimeoutError):
            error = "LLM claim extraction timed out."
        elif isinstance(exc, (ValueError, KeyError, json.JSONDecodeError)):
            error = f"Invalid model response: {str(exc)}"
        elif "RequestException" in cls_name or isinstance(exc, urllib.error.HTTPError):
            error = f"HTTP request failed: {str(exc)}"
        else:
            error = f"Unexpected extraction error: {str(exc)}"

    return {
        "status": "failed",
        "pmid": str(pmid) if pmid is not None else None,
        "claims": [],
        "error": error,
    }
