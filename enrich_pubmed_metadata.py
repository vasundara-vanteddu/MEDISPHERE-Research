"""
Offline Metadata Enrichment Script for MEDISPHERE.

Fetches or pre-generates document metadata (publication year, study design/type,
retraction status, journal) for the PubMed corpus.

Features:
1. Online NCBI E-utilities mode: Queries PubMed esummary API in batches (200 PMIDs/batch)
   with exponential backoff, rate limiting, and incremental checkpointing.
2. Offline / Local Corpus mode: Pre-populates the cache directly from title and
   abstract text using the rule-based extractor (100% offline, zero network required).
3. Incremental caching: Preserves existing entries in pubmed_metadata_cache.json
   and only enriches missing PMIDs.

Usage:
    # 1. Offline pre-population from local corpus (instant, zero network required):
    python enrich_pubmed_metadata.py --mode offline

    # 2. Online enrichment for a test batch of 50 PMIDs:
    python enrich_pubmed_metadata.py --mode online --limit 50

    # 3. Full online enrichment with NCBI API key:
    python enrich_pubmed_metadata.py --mode online --api-key YOUR_NCBI_KEY
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Optional
import urllib.request
import urllib.error

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evidence.metadata_extractor import (
    MetadataExtractor,
    StudyType,
    DEFAULT_REFERENCE_YEAR,
)

CORPUS_PATH = Path("data/pubmed_corpus/pubmed_abstracts_final.json")
CACHE_PATH = Path("data/pubmed_corpus/pubmed_metadata_cache.json")

# Publication type mapping from NCBI MeSH / PubType strings to MEDISPHERE StudyType
PUBMED_PUBTYPE_MAPPING = {
    "systematic review": StudyType.META_ANALYSIS.value,
    "meta-analysis": StudyType.META_ANALYSIS.value,
    "randomized controlled trial": StudyType.RCT.value,
    "clinical trial": StudyType.CLINICAL_TRIAL.value,
    "clinical trial, phase i": StudyType.CLINICAL_TRIAL.value,
    "clinical trial, phase ii": StudyType.CLINICAL_TRIAL.value,
    "clinical trial, phase iii": StudyType.RCT.value,
    "clinical trial, phase iv": StudyType.CLINICAL_TRIAL.value,
    "controlled clinical trial": StudyType.CLINICAL_TRIAL.value,
    "observational study": StudyType.COHORT.value,
    "cohort study": StudyType.COHORT.value,
    "case-control study": StudyType.CASE_CONTROL.value,
    "case reports": StudyType.CASE_REPORT.value,
    "review": StudyType.REVIEW.value,
    "practice guideline": StudyType.META_ANALYSIS.value,
    "guideline": StudyType.REVIEW.value,
    "retracted publication": StudyType.UNKNOWN.value,
}


def load_corpus(corpus_path: Path) -> List[dict]:
    """Load the PubMed JSON corpus."""
    if not corpus_path.exists():
        print(f"Error: Corpus not found at {corpus_path}")
        return []
    with corpus_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_cache(cache_path: Path) -> Dict[str, dict]:
    """Load existing metadata cache if present."""
    if cache_path.exists():
        try:
            with cache_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: Could not read existing cache: {e}")
            return {}
    return {}


def save_cache(cache: Dict[str, dict], cache_path: Path):
    """Save metadata cache to JSON with atomic write."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    temp_path.replace(cache_path)


def parse_ncbi_esummary_item(item: dict) -> dict:
    """Extract structured metadata from an NCBI eSummary JSON item."""
    pmid = str(item.get("uid", "")).strip()

    # 1. Parse publication year from pubdate (e.g. "2024 Mar 15", "2023", "2021 Winter")
    pubdate = str(item.get("pubdate", ""))
    year_match = re.search(r"\b(19[5-9]\d|20[0-2]\d)\b", pubdate)
    pub_year = int(year_match.group(1)) if year_match else None

    # 2. Check for retraction
    pubtypes = [str(pt).strip().lower() for pt in item.get("pubtype", [])]
    title = str(item.get("title", ""))
    has_ret_pubtype = "retracted publication" in pubtypes
    is_retracted = (
        has_ret_pubtype
        or "retraction of:" in title.lower()
        or item.get("hasabstract") == 0 and "retraction" in title.lower()
    )

    # 3. Classify study type from pubtypes list
    resolved_type = StudyType.UNKNOWN.value
    # Check in order of methodological hierarchy
    for pt in pubtypes:
        for key, val in PUBMED_PUBTYPE_MAPPING.items():
            if key == pt:
                # Prioritize higher evidence if already set to something generic
                if resolved_type == StudyType.UNKNOWN.value or val in [
                    StudyType.META_ANALYSIS.value,
                    StudyType.RCT.value,
                ]:
                    resolved_type = val

    journal = item.get("source") or item.get("fulljournalname")

    return {
        "pmid": pmid,
        "publication_year": pub_year,
        "publication_type": resolved_type,
        "pubtype": item.get("pubtype", []),
        "is_retracted": is_retracted,
        "retraction_checked": bool(has_ret_pubtype),
        "retraction_verified": bool(has_ret_pubtype),
        "retraction_source": "ncbi_esummary",
        "retraction_signal": (
            "esummary_pubtype_retracted_publication"
            if has_ret_pubtype
            else "esummary_metadata_only"
        ),
        "journal": journal,
        "pubdate_raw": pubdate,
        "source": "ncbi_esummary",
        "updated_at": datetime.now().isoformat(),
    }


def fetch_ncbi_batch(
    pmids: List[str],
    api_key: Optional[str] = None,
    max_retries: int = 4,
) -> Dict[str, dict]:
    """Fetch metadata for a batch of PMIDs from NCBI eSummary."""
    if not pmids:
        return {}

    pmid_str = ",".join(pmids)
    url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        f"?db=pubmed&id={pmid_str}&retmode=json"
    )
    if api_key:
        url += f"&api_key={api_key}"

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "MediSphere-EvidenceGate/1.0 (Clinical-RAG)"},
    )

    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            results = {}
            result_block = data.get("result", {})
            for pmid in pmids:
                if pmid in result_block:
                    results[pmid] = parse_ncbi_esummary_item(result_block[pmid])
            return results
        except urllib.error.URLError as e:
            if attempt == max_retries:
                print(f"Failed batch after {max_retries} attempts: {e}")
                return {}
            time.sleep(2 ** attempt)
        except Exception as e:
            if attempt == max_retries:
                print(f"Unexpected error on batch: {e}")
                return {}
            time.sleep(2 ** attempt)

    return {}


def enrich_offline_from_corpus(
    corpus: List[dict],
    cache: Dict[str, dict],
    limit: Optional[int] = None,
) -> Dict[str, dict]:
    """
    Offline pre-population: Runs rule-based metadata extraction over local abstracts
    and populates the cache for fast O(1) lookups.
    """
    extractor = MetadataExtractor()
    total = len(corpus) if limit is None else min(limit, len(corpus))
    print(f"\n--- Running Offline Rule-Based Extraction for {total} documents ---")

    enriched_count = 0
    t0 = time.time()

    for idx, doc in enumerate(corpus[:total], start=1):
        pmid = str(doc.get("pmid", "")).strip()
        if not pmid:
            continue

        # If already cached from an online NCBI source, do not overwrite
        if pmid in cache and cache[pmid].get("source") == "ncbi_esummary":
            continue

        meta = extractor.extract(doc)
        cache[pmid] = {
            "pmid": pmid,
            "publication_year": meta.publication_year,
            "publication_type": meta.publication_type,
            "is_retracted": meta.is_retracted,
            "retraction_checked": False,
            "retraction_verified": False,
            "retraction_source": "offline_rule_based",
            "retraction_signal": "offline_rule_based",
            "journal": None,
            "source": "offline_rule_based",
            "updated_at": datetime.now().isoformat(),
        }
        enriched_count += 1

        if idx % 5000 == 0 or idx == total:
            elapsed = time.time() - t0
            print(f"Processed {idx}/{total} documents ({elapsed:.1f}s)...")

    return cache


def enrich_online_from_ncbi(
    corpus: List[dict],
    cache: Dict[str, dict],
    api_key: Optional[str] = None,
    limit: Optional[int] = None,
    batch_size: int = 100,
    cache_path: Path = CACHE_PATH,
) -> Dict[str, dict]:
    """
    Online enrichment: Queries NCBI eSummary for PMIDs that do not yet have NCBI metadata.
    """
    all_pmids = [
        str(doc.get("pmid", "")).strip()
        for doc in corpus
        if str(doc.get("pmid", "")).strip()
    ]
    if limit:
        all_pmids = all_pmids[:limit]

    # Find PMIDs missing online NCBI metadata
    pending_pmids = [
        p for p in all_pmids
        if p not in cache or cache[p].get("source") != "ncbi_esummary"
    ]

    print(f"\nTotal corpus PMIDs target: {len(all_pmids)}")
    print(f"PMIDs needing online NCBI metadata: {len(pending_pmids)}")

    if not pending_pmids:
        print("All target PMIDs already have online metadata in cache.")
        return cache

    delay = 0.15 if api_key else 0.40  # Respect NCBI rate limits (3/s or 10/s)

    for i in range(0, len(pending_pmids), batch_size):
        batch = pending_pmids[i:i + batch_size]
        print(f"Fetching NCBI batch {i + 1}-{i + len(batch)} / {len(pending_pmids)}...")

        batch_results = fetch_ncbi_batch(batch, api_key=api_key)

        for pmid, ncbi_meta in batch_results.items():
            existing = cache.get(pmid, {})
            merged = dict(ncbi_meta)

            existing_type = existing.get("publication_type")
            ncbi_type = ncbi_meta.get("publication_type")

            preserve_existing = (
                existing_type
                and existing_type != "Unknown / General Biomedical"
                and (
                    ncbi_type == "Unknown / General Biomedical"
                    or (
                        ncbi_type == "Review Article"
                        and existing_type == "Systematic Review / Meta-Analysis"
                    )
                )
            )

            if preserve_existing:
                merged["publication_type"] = existing_type
                merged["publication_type_source"] = "offline_rule_based_preserved"
            else:
                merged["publication_type_source"] = "ncbi_esummary"

            cache[pmid] = merged

        # Save checkpoint after each batch
        save_cache(cache, cache_path)
        time.sleep(delay)

    return cache


def main():
    parser = argparse.ArgumentParser(description="Enrich PubMed metadata cache for MEDISPHERE.")
    parser.add_argument(
        "--mode",
        choices=["offline", "online"],
        default="offline",
        help="Enrichment mode: 'offline' parses local corpus; 'online' queries NCBI API.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of documents to process (useful for testing).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional NCBI API key for higher rate limits.",
    )
    parser.add_argument(
        "--corpus-path",
        type=str,
        default=str(CORPUS_PATH),
        help="Path to pubmed_abstracts_final.json",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=str(CACHE_PATH),
        help="Path to pubmed_metadata_cache.json output",
    )

    args = parser.parse_args()

    corpus_path = Path(args.corpus_path)
    cache_path = Path(args.cache_path)

    print("==================================================")
    print("MEDISPHERE METADATA ENRICHMENT")
    print(f"Mode        : {args.mode.upper()}")
    print(f"Corpus Path : {corpus_path}")
    print(f"Cache Path  : {cache_path}")
    print("==================================================")

    corpus = load_corpus(corpus_path)
    if not corpus:
        sys.exit(1)

    cache = load_cache(cache_path)
    print(f"Existing cached records: {len(cache)}")

    if args.mode == "offline":
        cache = enrich_offline_from_corpus(corpus, cache, limit=args.limit)
    else:
        cache = enrich_online_from_ncbi(
    corpus,
    cache,
    api_key=args.api_key,
    limit=args.limit,
    cache_path=cache_path,
)

    save_cache(cache, cache_path)

    print("\n==================================================")
    print(f"ENRICHMENT COMPLETED")
    print(f"Total Cached Records: {len(cache)}")
    print(f"Saved to: {cache_path}")
    print("==================================================")


if __name__ == "__main__":
    main()

