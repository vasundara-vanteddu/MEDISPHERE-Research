"""
LLM generation module for MEDISPHERE.

Provides two generation modes:
1. generate_grounded_answer()   — ANSWER state: evidence-grounded response.
2. generate_conflict_explanation() — CONFLICT state: neutral presentation of disagreement.

Both call Qwen2.5-7B-Instruct via llama.cpp at http://127.0.0.1:8080.
Both handle server unavailability, timeouts, and errors gracefully.
"""

import requests

LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1/chat/completions"


def generate_grounded_answer(
    query,
    evidence_results,
    max_new_tokens=400,
):
    """
    Generate a clinically grounded answer using verified evidence.
    Called only when the tri-state gate returns ANSWER.
    """
    evidence_text = ""

    for i, result in enumerate(evidence_results, start=1):
        evidence_text += (
            f"\n[EVIDENCE {i}]\n"
            f"PMID: {result['pmid']}\n"
            f"Title: {result['title']}\n"
            f"Abstract: {result['abstract']}\n"
        )

    system_prompt = (
        "You are a medical evidence assistant supporting a clinician. "
        "Use ONLY the supplied evidence. "
        "Do not invent medical facts, citations, statistics, diagnoses, "
        "treatments, or patient information. "
        "Clearly distinguish evidence from uncertainty."
    )

    user_prompt = f"""
Answer the user's question using ONLY the supplied evidence.

If the evidence does not adequately support an answer, state:
"Insufficient evidence in the retrieved sources."

Provide a concise, clinically useful answer.

USER QUESTION:
{query}

RETRIEVED EVIDENCE:
{evidence_text}

ANSWER:
"""

    payload = {
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "temperature": 0.2,
        "max_tokens": max_new_tokens,
    }

    try:
        response = requests.post(
            LLAMA_SERVER_URL,
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except requests.exceptions.ConnectionError:
        return (
            "Evidence retrieved and verified successfully. "
            "However, the local Qwen generation server at http://127.0.0.1:8080 is currently unavailable. "
            "See the supporting PubMed citations below."
        )
    except requests.exceptions.Timeout:
        return (
            "Evidence retrieved and verified successfully. "
            "However, the local Qwen generation server timed out while generating the response. "
            "See the supporting PubMed citations below."
        )
    except Exception as e:
        return (
            f"Evidence retrieved and verified successfully. "
            f"Generation service error: {str(e)}. "
            f"See the supporting PubMed citations below."
        )


def generate_conflict_explanation(
    query,
    conflicting_docs,
    conflict_summary,
    max_new_tokens=400,
):
    """
    Generate a neutral, balanced explanation of conflicting clinical evidence.
    Called only when the tri-state gate returns CONFLICT.

    Does NOT seek a consensus. Does NOT recommend one study over another.
    Presents both sides and explicitly notes that the evidence is contradictory.

    Parameters:
        query:            The original user question.
        conflicting_docs: List of evidence documents (all verified, conflicting pairs included).
        conflict_summary: Textual summary of the detected contradiction from ConflictAssessment.
        max_new_tokens:   Maximum tokens for the response.

    Returns:
        A string explaining the conflict (from Qwen if available, or a structured fallback).
    """
    evidence_text = ""

    for i, result in enumerate(conflicting_docs, start=1):
        evidence_text += (
            f"\n[STUDY {i}]\n"
            f"PMID: {result.get('pmid', 'unknown')}\n"
            f"Title: {result.get('title', '')}\n"
            f"Abstract: {result.get('abstract', '')}\n"
        )

    system_prompt = (
        "You are a medical evidence analyst. "
        "You have been given two or more research studies that reach opposing conclusions "
        "on the same clinical question. "
        "Your task is to neutrally describe what each study found — without declaring either correct. "
        "Do NOT recommend one study over another. "
        "Do NOT invent a consensus that does not exist in the evidence. "
        "Do NOT add medical facts beyond what is in the supplied studies. "
        "End with a clear statement that the evidence is contradictory and clinical judgement is required."
    )

    user_prompt = f"""
The following question has retrieved research studies with CONTRADICTORY findings.

USER QUESTION:
{query}

CONFLICT DETECTED:
{conflict_summary}

CONFLICTING STUDIES:
{evidence_text}

Present each study's finding neutrally. Do not synthesise a recommendation.
State clearly that the retrieved evidence is contradictory.

CONFLICT EXPLANATION:
"""

    payload = {
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "temperature": 0.1,
        "max_tokens": max_new_tokens,
    }

    # Build PMIDs for fallback message
    pmid_list = ", ".join(
        str(d.get("pmid", "unknown"))
        for d in conflicting_docs
        if d.get("pmid")
    )

    try:
        response = requests.post(
            LLAMA_SERVER_URL,
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except requests.exceptions.ConnectionError:
        return (
            f"The retrieved evidence contains contradictory findings for your question. "
            f"{conflict_summary} "
            f"The generation server is currently unavailable. "
            f"Please review the conflicting source studies directly (PMIDs: {pmid_list})."
        )
    except requests.exceptions.Timeout:
        return (
            f"The retrieved evidence contains contradictory findings for your question. "
            f"{conflict_summary} "
            f"The generation server timed out. "
            f"Please review the conflicting source studies directly (PMIDs: {pmid_list})."
        )
    except Exception as e:
        return (
            f"The retrieved evidence contains contradictory findings for your question. "
            f"{conflict_summary} "
            f"Generation service error: {str(e)}. "
            f"Please review the conflicting source studies directly (PMIDs: {pmid_list})."
        )
