import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import json
from pathlib import Path
from datetime import datetime

from backend.app import pipeline
from evidence.metadata_extractor import MetadataExtractor
from evidence.tri_state_gate import TriStateEvidenceGate


BASELINE_CACHE = "data/pubmed_corpus/pubmed_metadata_cache.json"
ENRICHED_CACHE = "data/pubmed_corpus/pubmed_metadata_cache_fixed_test.json"

OUTPUT_FILE = "experiments/metadata_gate_comparison_fixed_real_retrieval.json"

QUERIES = [
    "What are the risk factors for cardiovascular disease?",
    "What is the effectiveness of randomized controlled trials for type 2 diabetes treatment?",
    "What are the clinical outcomes of immunotherapy in cancer patients?",
    "What are the causes and treatment options for chronic kidney disease?",
    "What is the relationship between obesity and hypertension?"
]


def main():
    baseline_extractor = MetadataExtractor(cache_path=BASELINE_CACHE)
    enriched_extractor = MetadataExtractor(cache_path=ENRICHED_CACHE)

    if not baseline_extractor.cache or not enriched_extractor.cache:
        raise RuntimeError("One or both metadata caches failed to load.")

    baseline_gate = TriStateEvidenceGate(
        metadata_extractor=baseline_extractor
    )

    enriched_gate = TriStateEvidenceGate(
        metadata_extractor=enriched_extractor
    )

    results = []

    for index, query in enumerate(QUERIES, start=1):
        print(f"\n[{index}/{len(QUERIES)}] Retrieving: {query}")

        retrieved = pipeline._retrieve(query)

        if not retrieved:
            print("No retrieval results. Skipping query.")
            continue

        baseline_result = baseline_gate.evaluate(query, retrieved)
        enriched_result = enriched_gate.evaluate(query, retrieved)

        results.append({
            "query": query,
            "retrieved_count": len(retrieved),
            "retrieved_pmids": [
                str(doc.get("pmid", "")) for doc in retrieved
            ],
            "baseline": {
                "decision": baseline_result.decision.value,
                "risk_level": baseline_result.risk_level.value,
                "cumulative_validity": baseline_result.cumulative_validity,
                "verified_count": len(baseline_result.verified_evidence),
                "quarantined_count": len(baseline_result.quarantined_evidence),
                "reason": baseline_result.reason
            },
            "enriched": {
                "decision": enriched_result.decision.value,
                "risk_level": enriched_result.risk_level.value,
                "cumulative_validity": enriched_result.cumulative_validity,
                "verified_count": len(enriched_result.verified_evidence),
                "quarantined_count": len(enriched_result.quarantined_evidence),
                "reason": enriched_result.reason
            },
            "decision_changed": (
                baseline_result.decision.value
                != enriched_result.decision.value
            )
        })

        print(
            "Baseline:", baseline_result.decision.value,
            "| Enriched:", enriched_result.decision.value
        )

    summary = {
        "experiment": "Baseline vs NCBI-enriched metadata gate comparison",
        "created_at": datetime.now().isoformat(),
        "queries_requested": len(QUERIES),
        "queries_evaluated": len(results),
        "baseline_cache": BASELINE_CACHE,
        "enriched_cache": ENRICHED_CACHE,
        "results": results
    }

    output_path = Path(OUTPUT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\nEvaluation completed.")
    print("Queries evaluated:", len(results))
    print("Decision changes:", sum(r["decision_changed"] for r in results))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
