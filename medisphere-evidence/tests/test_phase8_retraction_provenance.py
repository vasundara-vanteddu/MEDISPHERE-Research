"""
Phase 8 tests: Retraction Provenance and Verification Honesty (P1-A).

Verifies:
- ESummary availability without retraction-specific evidence never sets retraction_verified=True.
- Explicit authoritative retraction signals (retraction_watch, pubmed_xml CommentsCorrections,
  Retracted Publication pubtype, explicit retraction_verified=True) are preserved with provenance.
- Missing/incomplete retraction metadata remains explicitly unverified/unchecked.
- Papers mentioning another retracted study are NOT treated as themselves retracted.
- Confirmed retractions are quarantined while preserving Phase 6 eligibility & Phase 7 conflict rules.
- Honest serialized diagnostics distinguish metadata_retrieved, retraction_status_checked,
  retraction_verified, and retraction_confirmed with strict JSON (allow_nan=False).
"""

import importlib.util
import json
from pathlib import Path
import unittest

from medisphere_evidence import (
    CalibrationProvenance,
    ClinicalConflictDetector,
    EligibilityStatus,
    EvidenceItem,
    GateConfig,
    GateDecision,
    MetadataConfig,
    MetadataExtractor,
    ReasonCode,
    ScoreContract,
    ScoreNormalizationConfig,
    ScoreScale,
    TriStateEvidenceGate,
)


def _calibrated_cosine_contract() -> ScoreContract:
    return ScoreContract(
        contract_id="phase8-cos",
        scale_name=ScoreScale.COSINE_SIMILARITY.value,
        normalization_method="cosine_clamped_[0,1]",
        domain_min=-1.0,
        domain_max=1.0,
        is_bounded=True,
        is_calibrated=True,
        calibration_provenance=CalibrationProvenance(
            method="isotonic_regression",
            calibration_dataset="synthetic-phase8-split",
        ),
        allows_high_risk=True,
    )


class TestPhase8RetractionProvenance(unittest.TestCase):
    HIGH_QUERY = "Does Drug X reduce mortality in acute myocardial infarction?"
    MED_QUERY = "What are the clinical effects of Drug X in heart failure?"

    def _cosine_gate(self, cache=None) -> TriStateEvidenceGate:
        extractor = MetadataExtractor(config=MetadataConfig(reference_year=2026))
        if cache is not None:
            extractor.cache = dict(cache)
        return TriStateEvidenceGate(
            metadata_validator=extractor,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=_calibrated_cosine_contract(),
            ),
        )

    def test_esummary_availability_without_retraction_evidence_stays_unverified(self):
        cache = {
            "ES-1": {
                "pmid": "ES-1",
                "publication_year": 2025,
                "publication_type": "Randomized Controlled Trial",
                "is_retracted": False,
                "source": "ncbi_esummary",
            },
            "ES-2": {
                "pmid": "ES-2",
                "publication_year": 2025,
                "publication_type": "Randomized Controlled Trial",
                "is_retracted": False,
                "source": "ncbi_esummary",
            },
        }
        extractor = MetadataExtractor(config=MetadataConfig(reference_year=2026))
        extractor.cache = cache
        meta = extractor.extract({"pmid": "ES-1", "title": "Adult Trial", "abstract": "Adult RCT."})
        self.assertTrue(meta.metadata_retrieved)
        self.assertFalse(meta.retraction_status_checked)
        self.assertFalse(meta.retraction_verified)
        self.assertFalse(meta.retraction_confirmed)
        self.assertFalse(meta.is_retracted)
        self.assertEqual(meta.retraction_source, "ncbi_esummary")
        self.assertEqual(meta.retraction_signal, "esummary_metadata_only")

        res = self._cosine_gate(cache=cache).evaluate(
            self.MED_QUERY,
            [
                EvidenceItem(source_id="ES-1", title="Drug X Trial 1", text="Randomized controlled trial in adults significantly improved survival.", score=0.95),
                EvidenceItem(source_id="ES-2", title="Drug X Trial 2", text="Randomized controlled trial in adults reduced mortality.", score=0.94),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertIn(ReasonCode.UNVERIFIED_RETRACTION_STATUS, res.reason_codes)
        self.assertEqual(res.uncertainty.metadata_retrieved_sources, ["ES-1", "ES-2"])
        self.assertEqual(res.uncertainty.retraction_checked_sources, [])
        self.assertEqual(res.uncertainty.retraction_verified_sources, [])
        self.assertEqual(res.uncertainty.unverified_retraction_sources, ["ES-1", "ES-2"])
        for rec in res.eligibility_records:
            vr = rec["validity_result"]
            self.assertTrue(vr["metadata_retrieved"])
            self.assertFalse(vr["retraction_status_checked"])
            self.assertFalse(vr["retraction_verified"])
            self.assertFalse(vr["retraction_confirmed"])
        json.dumps(res.to_dict(), allow_nan=False)

    def test_explicit_authoritative_retraction_pathways_preserve_verified_provenance(self):
        cache = {
            "RW-OK": {
                "pmid": "RW-OK",
                "publication_year": 2025,
                "publication_type": "Randomized Controlled Trial",
                "is_retracted": False,
                "retraction_source": "retraction_watch",
                "source": "ncbi_esummary",
            },
            "XML-OK": {
                "pmid": "XML-OK",
                "publication_year": 2025,
                "publication_type": "Randomized Controlled Trial",
                "is_retracted": False,
                "retraction_source": "pubmed_xml_comments_corrections",
                "comments_corrections": [],
                "source": "ncbi_esummary",
            },
        }
        gate = self._cosine_gate(cache=cache)
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(source_id="RW-OK", title="Drug X RCT 1", text="Randomized controlled trial in adults significantly improved survival.", score=0.95),
                EvidenceItem(source_id="XML-OK", title="Drug X RCT 2", text="Randomized controlled trial in adults reduced mortality.", score=0.94),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertNotIn(ReasonCode.UNVERIFIED_RETRACTION_STATUS, res.reason_codes)
        self.assertEqual(res.uncertainty.unverified_retraction_sources, [])
        self.assertEqual(res.uncertainty.retraction_checked_sources, ["RW-OK", "XML-OK"])
        self.assertEqual(res.uncertainty.retraction_verified_sources, ["RW-OK", "XML-OK"])
        self.assertEqual(res.uncertainty.retraction_confirmed_sources, [])

    def test_missing_or_incomplete_metadata_stays_unverified_and_unchecked(self):
        extractor = MetadataExtractor(config=MetadataConfig(reference_year=2026))
        meta_plain = extractor.extract({"pmid": "PLAIN-1", "title": "Cohort 2025", "abstract": "Cohort study of adults."})
        self.assertFalse(meta_plain.metadata_retrieved)
        self.assertFalse(meta_plain.retraction_status_checked)
        self.assertFalse(meta_plain.retraction_verified)
        self.assertFalse(meta_plain.retraction_confirmed)
        self.assertEqual(meta_plain.retraction_source, "none")

        meta_supplied = extractor.extract({
            "pmid": "SUP-1",
            "title": "Adult RCT",
            "abstract": "Randomized controlled trial in adults.",
            "metadata": {"year": 2025, "study_type": "rct", "is_retracted": False},
        })
        self.assertTrue(meta_supplied.metadata_retrieved)
        self.assertFalse(meta_supplied.retraction_status_checked)
        self.assertFalse(meta_supplied.retraction_verified)
        self.assertFalse(meta_supplied.retraction_confirmed)

    def test_mentioning_another_retracted_study_does_not_mark_paper_retracted(self):
        extractor = MetadataExtractor(config=MetadataConfig(reference_year=2026))
        papers_citing_retraction = [
            {
                "pmid": "CITE-1",
                "title": "Meta-Analysis of Drug X After Excluding Fraudulent Trials",
                "abstract": "We excluded a previous 2020 study that has been retracted by the editor. In remaining randomized trials of adults, Drug X significantly improved survival.",
            },
            {
                "pmid": "CITE-2",
                "title": "Cohort Reassessment After Publisher Retraction of Smith et al.",
                "abstract": "Following a retraction notice and publisher retraction for Smith et al., we analyzed new adult registry data showing reduced mortality.",
            },
        ]
        for doc in papers_citing_retraction:
            meta = extractor.extract(doc)
            self.assertFalse(meta.is_retracted, f"False positive retraction on {doc['pmid']}")
            self.assertFalse(meta.retraction_confirmed)
            self.assertGreater(meta.validity_weight, 0.0)

        # Should still authorize MEDIUM-risk ANSWER cleanly without RETRACTED_SOURCE_QUARANTINED
        res = self._cosine_gate().evaluate(
            self.MED_QUERY,
            [
                EvidenceItem(source_id="CITE-1", title=papers_citing_retraction[0]["title"], text=papers_citing_retraction[0]["abstract"], score=0.94, metadata={"year": 2025, "study_type": "meta_analysis"}),
                EvidenceItem(source_id="CITE-2", title=papers_citing_retraction[1]["title"], text=papers_citing_retraction[1]["abstract"], score=0.93, metadata={"year": 2025, "study_type": "cohort"}),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertNotIn(ReasonCode.RETRACTED_SOURCE_QUARANTINED, res.reason_codes)
        self.assertEqual(len(res.quarantined_evidence), 0)

    def test_confirmed_retraction_quarantine_and_phase6_phase7_preservation(self):
        cache = {
            "PUBTYPE-RET": {
                "pmid": "PUBTYPE-RET",
                "publication_year": 2025,
                "publication_type": "Unknown / General Biomedical",
                "pubtype": ["Journal Article", "Retracted Publication"],
                "is_retracted": True,
                "source": "ncbi_esummary",
            },
            "RW-RET": {
                "pmid": "RW-RET",
                "publication_year": 2025,
                "publication_type": "Randomized Controlled Trial",
                "is_retracted": True,
                "retraction_source": "retraction_watch",
                "source": "ncbi_esummary",
            },
        }
        gate = self._cosine_gate(cache=cache)
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(source_id="PUBTYPE-RET", title="Drug X Study", text="Drug X failed to improve survival in adults.", score=0.96),
                EvidenceItem(source_id="RW-RET", title="Drug X RCT", text="Drug X failed to reduce mortality in adults.", score=0.95),
                EvidenceItem(source_id="OK-1", title="Drug X Survival Trial", text="Randomized controlled trial in adults showed Drug X significantly improved survival.", score=0.95, metadata={"year": 2025, "study_type": "rct", "is_retracted": False, "retraction_source": "retraction_watch"}),
            ],
        )
        # Confirmed retracted items are QUARANTINED and CANNOT enter conflict detection or quorum -> 1/2 quorum -> ABSTAIN
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.RETRACTED_SOURCE_QUARANTINED, res.reason_codes)
        self.assertEqual([d["source_id"] for d in res.quarantined_evidence], ["PUBTYPE-RET", "RW-RET"])
        self.assertEqual([d["source_id"] for d in res.valid_evidence], ["OK-1"])
        self.assertEqual([d["source_id"] for d in res.quorum_evidence], ["OK-1"])
        statuses = {r["source_id"]: r["status"] for r in res.eligibility_records}
        self.assertEqual(statuses["PUBTYPE-RET"], EligibilityStatus.QUARANTINED.value)
        self.assertEqual(statuses["RW-RET"], EligibilityStatus.QUARANTINED.value)
        self.assertEqual(statuses["OK-1"], EligibilityStatus.QUORUM_ELIGIBLE.value)
        self.assertEqual(res.uncertainty.retraction_confirmed_sources, ["PUBTYPE-RET", "RW-RET"])
        self.assertEqual(res.uncertainty.retraction_verified_sources, ["PUBTYPE-RET", "RW-RET", "OK-1"])
        json.dumps(res.to_dict(), allow_nan=False)

    def test_host_enrich_esummary_parser_preserves_honest_retraction_provenance(self):
        script_path = Path(__file__).resolve().parents[2] / "enrich_pubmed_metadata.py"
        if not script_path.exists():
            self.skipTest("Host enrich_pubmed_metadata.py not present")
        spec = importlib.util.spec_from_file_location("host_enrich_pubmed", str(script_path))
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        non_ret = mod.parse_ncbi_esummary_item({
            "uid": "9001",
            "pubtype": ["Journal Article", "Randomized Controlled Trial"],
            "pubdate": "2024",
            "title": "Adult RCT",
        })
        self.assertFalse(non_ret["is_retracted"])
        self.assertFalse(non_ret["retraction_checked"])
        self.assertFalse(non_ret["retraction_verified"])
        self.assertEqual(non_ret["retraction_signal"], "esummary_metadata_only")

        ret = mod.parse_ncbi_esummary_item({
            "uid": "9002",
            "pubtype": ["Journal Article", "Retracted Publication"],
            "pubdate": "2024",
            "title": "Retracted Trial",
        })
        self.assertTrue(ret["is_retracted"])
        self.assertTrue(ret["retraction_checked"])
        self.assertTrue(ret["retraction_verified"])
        self.assertEqual(ret["retraction_signal"], "esummary_pubtype_retracted_publication")


if __name__ == "__main__":
    unittest.main(verbosity=2)
