import csv
import json
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evidence.tri_state_gate import TriStateEvidenceGate

ROOT = Path(__file__).resolve().parent.parent
CSV_FILE = ROOT / "experiments" / "relevance_threshold_100_doc_labels_batch5.csv"
OUTPUT_FILE = ROOT / "experiments" / "baseline_vs_tristate_20q_100docs.json"

if not CSV_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {CSV_FILE}")

if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_FILE}. "
        "Rename the output target before running to preserve existing results."
    )

grouped = defaultdict(list)
labels = Counter()

with CSV_FILE.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    required = {
        "query_id", "query", "pmid", "title",
        "abstract", "score", "relevance_label"
    }

    missing = required - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")

    for row in reader:
        doc = {
            "pmid": row["pmid"],
            "title": row["title"],
            "abstract": row["abstract"],
            "score": float(row["score"])
        }

        grouped[row["query_id"]].append({
            "query": row["query"],
            "document": doc,
            "label": row["relevance_label"]
        })

        labels[row["relevance_label"]] += 1

total_documents = sum(len(items) for items in grouped.values())

if len(grouped) != 20 or total_documents != 100:
    raise ValueError(
        f"Expected 20 queries and 100 documents; "
        f"found {len(grouped)} queries and {total_documents} documents."
    )

gate = TriStateEvidenceGate()

results = []
legacy_decisions = Counter()
new_decisions = Counter()

legacy_document_count = 0
improved_verified_count = 0
improved_quarantined_count = 0
agreements = 0

for query_id, items in grouped.items():
    query = items[0]["query"]
    documents = [item["document"] for item in items]

    legacy_accepted = gate.evaluate_legacy_baseline(
        documents,
        threshold=5.0,
        min_evidence=2
    )

    result = gate.evaluate(query, documents)

    legacy_decision = "ACCEPT" if legacy_accepted else "ABSTAIN"
    new_decision = result.decision.value

    legacy_passed = [
        doc for doc in documents if doc["score"] >= 5.0
    ]

    legacy_document_count += len(legacy_passed)
    improved_verified_count += len(result.verified_evidence)
    improved_quarantined_count += len(result.quarantined_evidence)

    legacy_decisions[legacy_decision] += 1
    new_decisions[new_decision] += 1

    agrees = (
        (legacy_decision == "ACCEPT" and new_decision == "ANSWER")
        or
        (legacy_decision == "ABSTAIN" and new_decision == "ABSTAIN")
    )

    if agrees:
        agreements += 1

    results.append({
        "query_id": query_id,
        "query": query,
        "document_count": len(documents),
        "risk_level": result.risk_level.value,
        "legacy": {
            "decision": legacy_decision,
            "accepted_document_count": len(legacy_passed),
            "accepted_pmids": [d["pmid"] for d in legacy_passed]
        },
        "improved": {
            "decision": new_decision,
            "verified_document_count": len(result.verified_evidence),
            "quarantined_document_count": len(result.quarantined_evidence),
            "cumulative_validity": round(result.cumulative_validity, 3),
            "verified_pmids": [
                d.get("pmid") for d in result.verified_evidence
            ],
            "reason": result.reason,
            "conflict_detected": result.conflict_assessment.has_conflict
        },
        "decisions_agree": agrees
    })

summary = {
    "experiment": "Legacy Binary Gate vs Improved Tri-State Gate",
    "created_at": datetime.now().isoformat(),
    "dataset": CSV_FILE.name,
    "total_queries": len(grouped),
    "total_documents": total_documents,
    "legacy_threshold": 5.0,
    "legacy_minimum_evidence": 2,
    "legacy_decisions": dict(legacy_decisions),
    "improved_decisions": dict(new_decisions),
    "decision_agreements": agreements,
    "decision_disagreements": len(grouped) - agreements,
    "agreement_percentage": round(agreements / len(grouped) * 100, 2),
    "legacy_accepted_documents_total": legacy_document_count,
    "improved_verified_documents_total": improved_verified_count,
    "improved_quarantined_documents_total": improved_quarantined_count,
    "relevance_label_distribution": dict(labels),
    "interpretation_note": (
        "This is a controlled gate-behavior comparison, not a clinical "
        "accuracy evaluation. Relevance labels were not used by either gate."
    ),
    "results": results
}

OUTPUT_FILE.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n========== BASELINE VS TRISTATE COMPARISON ==========")
print("Queries evaluated:", len(grouped))
print("Documents evaluated:", total_documents)
print("\nLEGACY DECISIONS:", dict(legacy_decisions))
print("IMPROVED DECISIONS:", dict(new_decisions))
print("\nDecision agreements:", agreements)
print("Decision disagreements:", len(grouped) - agreements)
print("Agreement percentage:", summary["agreement_percentage"], "%")
print("\nLegacy accepted documents:", legacy_document_count)
print("Improved verified documents:", improved_verified_count)
print("Improved quarantined documents:", improved_quarantined_count)
print("\nResults saved to:", OUTPUT_FILE)
