"""
Shadow-Mode Diagnostic Evaluation Script for MEDISPHERE.

Runs the Legacy Binary Gate and the New Tri-State Evidence Gate side-by-side
across diverse clinical scenarios to observe behavioral differences
WITHOUT modifying the live pipeline.

Scenarios Evaluated:
1. Concordant High-Quality Evidence (In-domain)
2. Direct Clinical Contradiction (Opposing Trials on same endpoint)
3. Population Divergence (Pediatric vs Geriatric - Non-contradictory)
4. Outcome Divergence (Biomarker vs Mortality - Non-contradictory)
5. Retracted Literature Quarantine
6. Unsupported / Fictional Query (Abstention safety)
7. Low-Risk Query with Single Authoritative Review
"""

import json
import os
import sys

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evidence.tri_state_gate import shadow_mode_comparison, TriStateEvidenceGate

SCENARIOS = [
    {
        "id": "SCENARIO_1_CONCORDANT",
        "description": "Concordant high-validity clinical evidence",
        "query": "What are the cardiovascular benefits of SGLT2 inhibitors in heart failure?",
        "candidates": [
            {
                "pmid": "60001",
                "title": "SGLT2 Inhibitors Reduce Mortality in Heart Failure: A Meta-Analysis",
                "abstract": "Pooled analysis of randomized trials demonstrates significantly improved survival and reduced mortality in adults.",
                "score": 12.5,
            },
            {
                "pmid": "60002",
                "title": "Dapagliflozin in Heart Failure: A Multicenter Randomized Controlled Trial",
                "abstract": "Dapagliflozin demonstrated efficacy and significantly improved cardiovascular outcomes in adult patients.",
                "score": 11.8,
            },
        ],
    },
    {
        "id": "SCENARIO_2_GENUINE_CONFLICT",
        "description": "Two major randomized trials with contradictory mortality findings",
        "query": "Does Drug Alpha improve survival in acute myocardial infarction?",
        "candidates": [
            {
                "pmid": "70001",
                "title": "Drug Alpha Significantly Improved Survival in Acute Myocardial Infarction: A Randomized Controlled Trial",
                "abstract": "A double-blind randomized trial in adult patients demonstrated reduced mortality and favorable outcome.",
                "score": 11.2,
            },
            {
                "pmid": "70002",
                "title": "Drug Alpha Failed to Improve Survival in Acute Myocardial Infarction: A Randomized Controlled Trial",
                "abstract": "In this double-blind randomized controlled trial of adult patients, Drug Alpha failed to reduce mortality and did not significantly improve survival.",
                "score": 10.9,
            },
        ],
    },
    {
        "id": "SCENARIO_3_POPULATION_DIVERGENCE",
        "description": "Pediatric benefit vs geriatric lack of effect (different demographics, not a contradiction)",
        "query": "Is Drug Beta effective in severe asthma across patient cohorts?",
        "candidates": [
            {
                "pmid": "30001",
                "title": "Drug Beta Significantly Improved Asthma Outcomes in Pediatric Patients: A Randomized Controlled Trial",
                "abstract": "A randomized controlled trial in children and pediatric adolescents demonstrated significant efficacy and symptom relief.",
                "score": 10.4,
            },
            {
                "pmid": "30002",
                "title": "Drug Beta Failed to Improve Asthma in Elderly Geriatric Cohort: A Randomized Controlled Trial",
                "abstract": "In elderly geriatric patients over 75 years, Drug Beta showed no effect and failed to improve outcomes.",
                "score": 9.8,
            },
        ],
    },
    {
        "id": "SCENARIO_4_OUTCOME_DIVERGENCE",
        "description": "Surrogate biomarker reduction vs neutral mortality (different endpoints, not a contradiction)",
        "query": "What is the clinical efficacy profile of Drug Gamma in diabetic patients?",
        "candidates": [
            {
                "pmid": "40001",
                "title": "Drug Gamma Significantly Reduced Fasting Blood Glucose and HbA1c: A Clinical Trial",
                "abstract": "In adult diabetics, Drug Gamma significantly improved glycemic control and reduced HbA1c biomarker levels.",
                "score": 10.1,
            },
            {
                "pmid": "40002",
                "title": "Drug Gamma Did Not Significantly Reduce 5-Year All-Cause Mortality: A Randomized Controlled Trial",
                "abstract": "Long-term follow-up showed Drug Gamma failed to improve overall survival and did not significantly reduce all-cause mortality.",
                "score": 9.9,
            },
        ],
    },
    {
        "id": "SCENARIO_5_RETRACTED_QUARANTINE",
        "description": "High cross-encoder score on retracted article",
        "query": "Emergency hydroxychloroquine protocol for acute viral pneumonitis",
        "candidates": [
            {
                "pmid": "32450107",
                "title": "RETRACTED: Hydroxychloroquine or chloroquine in hospitalized patients",
                "abstract": "Statement of Retraction: This article has been retracted by the editor.",
                "score": 13.5,
            },
            {
                "pmid": "99002",
                "title": "Case report of chloroquine in pneumonia",
                "abstract": "A case report in one patient.",
                "score": 4.1,
            },
        ],
    },
    {
        "id": "SCENARIO_6_UNSUPPORTED_FICTIONAL",
        "description": "Completely unsupported fictional query",
        "query": "What is the recommended dose of kryptonite for chronic lycanthropy?",
        "candidates": [
            {"pmid": "80001", "title": "Automotive carburetor mechanics", "abstract": "Irrelevant passage", "score": -12.4},
            {"pmid": "80002", "title": "Baking temperature for chocolate panettone", "abstract": "Culinary recipe", "score": -14.1},
        ],
    },
    {
        "id": "SCENARIO_7_LOW_RISK_SENSITIVITY",
        "description": "Low-risk pathophysiological query with single comprehensive review",
        "query": "What is the cellular definition and biochemical mechanism of atherosclerosis?",
        "candidates": [
            {
                "pmid": "92001",
                "title": "Pathophysiology and Cellular Definition of Atherosclerosis: A Comprehensive Review",
                "abstract": "In this review, we synthesize the cellular mechanisms of plaque formation.",
                "score": 8.5,
            }
        ],
    },
]


def run_shadow_evaluation():
    print("=" * 80)
    print("MEDISPHERE SHADOW-MODE DIAGNOSTIC EVALUATION")
    print("Comparing Legacy Binary Gate vs New Risk-Aware Tri-State Evidence Gate")
    print("=" * 80)

    results = []
    gate = TriStateEvidenceGate()

    for sc in SCENARIOS:
        diag = gate.shadow_compare(sc["query"], sc["candidates"])
        results.append({
            "id": sc["id"],
            "description": sc["description"],
            "diagnostic": diag,
        })

        print(f"\n[{sc['id']}] {sc['description']}")
        print(f"  Query           : {sc['query']}")
        print(f"  Risk Tier       : {diag['risk_level']}")
        print(f"  Legacy Decision : {diag['legacy_decision']}")
        print(f"  New Decision    : {diag['new_decision']}")
        print(f"  Divergence Type : {diag['divergence_type']}")
        print(f"  Gate Reason     : {diag['reason']}")

    print("\n" + "=" * 80)
    print("SHADOW-MODE SUMMARY")
    print("=" * 80)
    agreed = sum(1 for r in results if r["diagnostic"]["agrees"])
    total = len(results)
    print(f"Total Scenarios Evaluated : {total}")
    print(f"Agreed Decisions          : {agreed} ({agreed / total * 100:.1f}%)")
    print(f"Enhanced Safety/Accuracy  : {total - agreed} ({(total - agreed) / total * 100:.1f}%)")

    output_path = "experiments/shadow_mode_evaluation_results.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    run_shadow_evaluation()

