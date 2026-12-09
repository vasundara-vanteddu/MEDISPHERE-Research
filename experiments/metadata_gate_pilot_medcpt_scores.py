import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from backend.app import pipeline
from evidence.metadata_extractor import MetadataExtractor
from evidence.tri_state_gate import TriStateEvidenceGate


CORPUS_PATH = Path("experiments/metadata_pilot_corpus.json")
BASELINE_CACHE = "data/pubmed_corpus/pubmed_metadata_cache.json"
FIXED_CACHE = "data/pubmed_corpus/pubmed_metadata_cache_fixed_test.json"
OUTPUT_PATH = Path("experiments/metadata_gate_pilot_medcpt_scores.json")

QUERIES = {
    "42680109": "Does nemolizumab improve chronic kidney disease associated pruritus in hemodialysis patients?",
    "42579064": "Does immunoadsorption improve autoantibodies and physical performance in post-COVID patients?",
    "42545069": "Can retinal and choroidal vascular metrics predict cerebral atrophy and cognitive impairment in large artery stenosis?",
    "42563568": "Is the C-reactive protein triglyceride glucose index associated with cardiovascular disease in people with hypertension?",
    "42667547": "Does prehabilitation exercise improve outcomes in patients undergoing oncologic surgery?",
    "42645374": "What is the safety of immune checkpoint inhibitors in hepatitis B virus positive cancer patients?"
}


def main():
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. Rename it before running to preserve previous results."
        )

    documents = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))

    baseline_extractor = MetadataExtractor(cache_path=BASELINE_CACHE)
    fixed_extractor = MetadataExtractor(cache_path=FIXED_CACHE)

    baseline_gate = TriStateEvidenceGate(
        metadata_extractor=baseline_extractor
    )
    fixed_gate = TriStateEvidenceGate(
        metadata_extractor=fixed_extractor
    )

    pairs = [
        [
            QUERIES[str(doc["pmid"])],
            f'{doc["title"]} {doc["abstract"]}'
        ]
        for doc in documents
    ]

    inputs = pipeline.reranker_tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(pipeline.device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = pipeline.reranker_model(**inputs)

    logits = outputs.logits
    scores = (
        logits[:, 0] if logits.shape[-1] == 1
        else logits[:, -1]
    ).cpu().tolist()

    results = []

    for doc, score in zip(documents, scores):
        candidate = dict(doc)
        candidate["score"] = float(score)

        query = QUERIES[str(doc["pmid"])]

        old_result = baseline_gate.evaluate(query, [candidate])
        new_result = fixed_gate.evaluate(query, [candidate])

        old_evidence = (
            old_result.verified_evidence
            + old_result.quarantined_evidence
        )
        new_evidence = (
            new_result.verified_evidence
            + new_result.quarantined_evidence
        )

        old_meta = old_evidence[0]["metadata"]
        new_meta = new_evidence[0]["metadata"]

        item = {
            "pmid": str(doc["pmid"]),
            "title": doc["title"],
            "query": query,
            "medcpt_score": round(float(score), 4),
            "baseline": {
                "decision": old_result.decision.value,
                "risk_level": old_result.risk_level.value,
                "cumulative_validity": old_result.cumulative_validity,
                "verified_count": len(old_result.verified_evidence),
                "quarantined_count": len(old_result.quarantined_evidence),
                "metadata": old_meta,
                "reason": old_result.reason
            },
            "fixed": {
                "decision": new_result.decision.value,
                "risk_level": new_result.risk_level.value,
                "cumulative_validity": new_result.cumulative_validity,
                "verified_count": len(new_result.verified_evidence),
                "quarantined_count": len(new_result.quarantined_evidence),
                "metadata": new_meta,
                "reason": new_result.reason
            }
        }

        results.append(item)

        print("\nPMID:", doc["pmid"])
        print("MedCPT score:", round(float(score), 4))
        print("Baseline validity:", old_meta["validity_weight"])
        print("Fixed validity:", new_meta["validity_weight"])
        print("Baseline decision:", old_result.decision.value)
        print("Fixed decision:", new_result.decision.value)

    summary = {
        "experiment": "Six-record MedCPT-scored metadata gate pilot",
        "records_evaluated": len(results),
        "scoring_method": "Actual MedCPT Cross-Encoder logits",
        "baseline_cache": BASELINE_CACHE,
        "fixed_cache": FIXED_CACHE,
        "note": (
            "Each evaluation contains one paper. The gate requires a "
            "minimum quorum of two qualifying papers, so these individual "
            "evaluations cannot establish a multi-paper ANSWER decision."
        ),
        "results": results
    }

    OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n========== EXPERIMENT SUMMARY ==========")
    print("Records evaluated:", len(results))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
