"""
Unit tests for standalone biomedical ingestion, BM25, dense retrieval, RRF,
hybrid retrieval, and reranking modules.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from medisphere_evidence.config import ScoreScale
from medisphere_evidence.ingestion import (
    BiomedicalDocument,
    chunk_document,
    clean_text,
    load_documents_json,
    load_documents_jsonl,
    normalize_document,
    preprocess_corpus,
)
from medisphere_evidence.reranking import (
    CallableReranker,
    CrossEncoderReranker,
    LexicalOverlapReranker,
    rerank_candidates,
)
from medisphere_evidence.retrieval import (
    BM25Retriever,
    CallableTextEncoder,
    DenseRetriever,
    HybridRetriever,
    TfidfDenseEncoder,
    bm25_search,
    build_bm25_index,
    reciprocal_rank_fusion,
    tokenize,
)


CORPUS = [
    {
        "pmid": "101",
        "title": "Empagliflozin in Chronic Heart Failure",
        "abstract": "Randomized controlled trial showing empagliflozin reduces heart failure hospitalization and mortality.",
        "publication_year": 2024,
        "study_type": "rct",
    },
    {
        "pmid": "102",
        "title": "Metformin Renal Function Dosing",
        "abstract": "Prospective cohort examining metformin safety in chronic kidney disease.",
        "publication_year": 2023,
        "study_type": "cohort",
    },
    {
        "pmid": "103",
        "title": "Alteplase Thrombolysis in Acute Ischemic Stroke",
        "abstract": "Clinical trial comparing intravenous thrombolysis timing and intracranial hemorrhage outcomes.",
        "publication_year": 2024,
        "study_type": "rct",
    },
]


class _MockTokenizer:
    def __call__(self, pairs, padding=True, truncation=True, max_length=512, return_tensors="pt"):
        # Minimal object mimicking tensor `.to(dev)` dict for CrossEncoderReranker
        class _FakeTensor:
            def __init__(self, rows):
                self.rows = rows

            def to(self, _dev):
                return self

        return {"input_ids": _FakeTensor(pairs)}


class _MockLogitTensor:
    def __init__(self, values):
        self.values = values
        self.shape = (len(values), 1)

    def __getitem__(self, item):
        row_slice, _ = item
        vals = [row[0] for row in self.values[row_slice]]
        return _MockVector(vals)


class _MockVector:
    def __init__(self, vals):
        self._vals = vals

    def cpu(self):
        return self

    def tolist(self):
        return list(self._vals)


class _MockCrossEncoderModel:
    def __call__(self, input_ids):
        # Assign higher logit when 'empagliflozin' appears in document text
        scores = [[8.5] if "empagliflozin" in pair[1].lower() else [2.0] for pair in input_ids.rows]

        class _Out:
            logits = _MockLogitTensor(scores)

        return _Out()


class TestModuleIndependence(unittest.TestCase):
    def test_heavyweight_ml_packages_not_imported_by_default(self) -> None:
        forbidden = ("fastapi", "torch", "transformers", "faiss", "rank_bm25", "generation", "pipeline")
        for mod in forbidden:
            self.assertNotIn(mod, sys.modules, f"Module '{mod}' was unexpectedly imported eagerly.")


class TestBiomedicalIngestion(unittest.TestCase):
    def test_clean_text_normalize_and_preprocess(self) -> None:
        self.assertEqual(clean_text("Line 1\r\n  Line   2\t"), "Line 1 Line 2")

        pqal_record = {
            "QUESTION": "Is metformin safe in CKD?",
            "CONTEXTS": ["Metformin is cleared renally.", "Observational data show low risk above eGFR 30."],
            "YEAR": "2023",
            "MESHES": ["Metformin", "Renal Insufficiency"],
        }
        doc = normalize_document(pqal_record, default_id="PQ-1")
        self.assertEqual(doc.doc_id, "PQ-1")
        self.assertEqual(doc.title, "Is metformin safe in CKD?")
        self.assertIn("cleared renally", doc.text)
        self.assertEqual(doc.metadata["year"], "2023")
        self.assertIn("Metformin", doc.metadata["mesh_terms"])

        docs = preprocess_corpus(
            [
                {"doc_id": "A", "title": "Title A", "abstract": "Text A"},
                {"doc_id": "A", "title": "Dup A", "abstract": "Text Dup"},
                {"doc_id": "", "title": "Missing ID", "abstract": "Text"},
                {"doc_id": "B", "title": "", "abstract": ""},
            ],
            deduplicate=True,
        )
        self.assertEqual([d.doc_id for d in docs], ["A"])

    def test_chunking_and_json_jsonl_loaders(self) -> None:
        long_text = " ".join(f"word{i}" for i in range(60))
        doc = BiomedicalDocument(doc_id="LONG-1", title="Long Study", text=long_text, pmid="555")
        chunks = chunk_document(doc, max_words=25, overlap_words=5)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].doc_id, "LONG-1#chunk0")
        self.assertEqual(chunks[1].metadata["parent_doc_id"], "LONG-1")
        self.assertEqual(chunks[1].pmid, "555")

        with self.assertRaises(ValueError):
            chunk_document(doc, max_words=0)
        with self.assertRaises(ValueError):
            chunk_document(doc, max_words=10, overlap_words=10)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_p = Path(tmpdir) / "corpus.json"
            jsonl_p = Path(tmpdir) / "corpus.jsonl"
            json_p.write_text(json.dumps(CORPUS), encoding="utf-8")
            jsonl_p.write_text("\n".join(json.dumps(r) for r in CORPUS), encoding="utf-8")
            self.assertEqual(len(load_documents_json(json_p)), 3)
            self.assertEqual(len(load_documents_jsonl(jsonl_p)), 3)


class TestRetrievalModules(unittest.TestCase):
    def test_bm25_retriever_ranking_persistence_and_helpers(self) -> None:
        self.assertEqual(tokenize("SGLT2-Inhibitors, 2024!"), ["sglt2", "inhibitors", "2024"])
        retriever = build_bm25_index(CORPUS)
        results = retriever.retrieve("empagliflozin heart failure mortality", top_k=2)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].doc_id, "101")
        self.assertEqual(results[0].score_scale, ScoreScale.BM25.value)
        self.assertEqual(len(retriever.retrieve("empagliflozin heart failure mortality", top_k=2, include_non_positive=True)), 2)
        self.assertEqual(bm25_search(retriever, "metformin kidney", top_k=1), [1])

        with tempfile.TemporaryDirectory() as tmpdir:
            idx_path = Path(tmpdir) / "bm25.json"
            retriever.save(idx_path)
            loaded = BM25Retriever.load(idx_path)
            self.assertEqual(loaded.retrieve("alteplase stroke", top_k=1)[0].doc_id, "103")

        self.assertEqual(retriever.retrieve("   ", top_k=2), [])
        with self.assertRaises(ValueError):
            retriever.retrieve("heart", top_k=0)

    def test_dense_retriever_tfidf_and_custom_encoder(self) -> None:
        dense = DenseRetriever(CORPUS, encoder=TfidfDenseEncoder())
        res = dense.retrieve("metformin chronic kidney disease", top_k=2)
        self.assertEqual(res[0].doc_id, "102")
        self.assertEqual(res[0].score_scale, ScoreScale.COSINE_SIMILARITY.value)
        self.assertGreaterEqual(res[0].score, -1.0)
        self.assertLessEqual(res[0].score, 1.0)

        custom_enc = CallableTextEncoder(
            lambda texts: [[1.0, 0.0] if "stroke" in t.lower() else [0.0, 1.0] for t in texts]
        )
        custom_dense = DenseRetriever(CORPUS, encoder=custom_enc)
        self.assertEqual(custom_dense.retrieve("stroke alteplase", top_k=1)[0].doc_id, "103")

        with self.assertRaises(ValueError):
            DenseRetriever(CORPUS, embeddings=[[1.0, 0.0]])

    def test_reciprocal_rank_fusion_and_hybrid_retriever(self) -> None:
        fused = reciprocal_rank_fusion([["101", "102", "101"], ["102", "103"]], k=60, weights=[1.0, 1.0])
        self.assertEqual({doc_id for doc_id, _ in fused}, {"101", "102", "103"})
        # 101: 1/61; 102: 1/62 + 1/61 -> 102 ranks first!
        self.assertEqual(fused[0][0], "102")

        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["101"]], k=-1)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["101"]], weights=[1.0, 2.0])

        bm25 = BM25Retriever(CORPUS)
        dense = DenseRetriever(CORPUS)
        hybrid = HybridRetriever(sparse_retriever=bm25, dense_retriever=dense, rrf_k=60)
        res = hybrid.retrieve("empagliflozin heart failure", top_k=2, per_retriever_k=3)
        self.assertEqual(res[0].doc_id, "101")
        self.assertEqual(res[0].score_scale, ScoreScale.NORMALIZED.value)
        self.assertGreaterEqual(res[0].score, 0.0)
        self.assertLessEqual(res[0].score, 1.0)
        self.assertIn("rrf_raw_score", res[0].metadata)


class TestRerankingModules(unittest.TestCase):
    def test_lexical_callable_and_mocked_cross_encoder_rerankers(self) -> None:
        lex = LexicalOverlapReranker()
        res_lex = lex.rerank("metformin kidney", CORPUS, top_k=2)
        self.assertEqual(res_lex[0].doc_id, "102")
        self.assertEqual(res_lex[0].score_scale, ScoreScale.NORMALIZED.value)

        custom_rr = CallableReranker(lambda q, t: 9.0 if "alteplase" in t.lower() else 1.0, score_scale="cross_encoder_logit")
        res_custom = custom_rr.rerank("stroke", CORPUS, top_k=1)
        self.assertEqual(res_custom[0].doc_id, "103")
        self.assertEqual(res_custom[0].score_scale, ScoreScale.CROSS_ENCODER_LOGIT.value)

        # CrossEncoderReranker with injected mock model/tokenizer (needs zero HF weights & works if torch present or mocked)
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("Optional torch dependency not installed in test env.")

        ce = CrossEncoderReranker(tokenizer=_MockTokenizer(), model=_MockCrossEncoderModel(), device="cpu")
        ce_res = ce.rerank("empagliflozin", CORPUS, top_k=2)
        self.assertEqual(ce_res[0].doc_id, "101")
        self.assertEqual(ce_res[0].score, 8.5)
        self.assertEqual(ce_res[0].score_scale, ScoreScale.CROSS_ENCODER_LOGIT.value)

        legacy_res = rerank_candidates("empagliflozin", [0, 1, 2], CORPUS, _MockTokenizer(), _MockCrossEncoderModel(), "cpu", top_k=1)
        self.assertEqual(legacy_res[0]["pmid"], "101")


if __name__ == "__main__":
    unittest.main(verbosity=2)
