"""Example: running experimental Claim Intelligence with an injected mock LLM client."""

import json
from medisphere_evidence.experimental import analyze_claim_evidence


class DemoMockLLMClient:
    def complete(self, system_prompt: str, user_prompt: str, *, max_tokens: int = 850, timeout: int = 90) -> str:
        if "PMID: DOC-1" in user_prompt:
            return json.dumps({
                "claims": [{
                    "intervention": "Drug A",
                    "comparator": "placebo",
                    "population": "adults with heart failure",
                    "outcome": "mortality",
                    "effect_direction": "BENEFICIAL",
                    "effect_measure": "HR 0.78",
                }]
            })
        return json.dumps({
            "claims": [{
                "intervention": "Drug A",
                "comparator": "placebo",
                "population": "adults with heart failure",
                "outcome": "mortality",
                "effect_direction": "HARMFUL",
                "effect_measure": "HR 1.32",
            }]
        })


def main():
    docs = [
        {"source_id": "DOC-1", "title": "Study 1", "text": "Drug A reduced mortality vs placebo."},
        {"source_id": "DOC-2", "title": "Study 2", "text": "Drug A increased mortality vs placebo."},
    ]
    summary = analyze_claim_evidence(docs, llm_client=DemoMockLLMClient())
    print("Claims extracted:", summary["claims_extracted"])
    print("Comparison decision:", summary["comparisons"][0]["comparison"]["decision"])


if __name__ == "__main__":
    main()
