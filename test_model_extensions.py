import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from gate_data import read_examples
from gate_model import GateDecision, validate_decision
from train_gate import encode_example
from retrieval import retrieve
from chat_backend import followup, FollowupReply, Citation
from analysis_backend import CardReview


class ModelExtensionTests(unittest.TestCase):
    def test_dense_ranking_preserves_source_ids(self):
        with patch("embedding_search.dense_scores", return_value=[0.1, 0.9]):
            result = retrieve([{"id": "document", "kind": "OCR", "text": "오늘 방문. 2주 후 재진."}], "언제?", top_k=1, method="dense")
        self.assertEqual(result[0]["id"], "document#1")

    def test_hybrid_can_recover_dense_only_match(self):
        with patch("embedding_search.dense_scores", return_value=[0.9, 0.1, 0.2]), patch("retrieval.bm25_scores", return_value=[0, 2, 1]):
            result = retrieve([{"id": "d", "kind": "OCR", "text": "첫째. 둘째. 셋째."}], "질문", top_k=2, method="hybrid")
        self.assertEqual([s["id"] for s in result], ["d#0", "d#1"])

    def test_cache_reuses_unchanged_content_and_excludes_other_cards(self):
        import numpy as np
        from embedding_search import dense_scores
        class Encoder:
            max_seq_length = 100
            tokenizer = SimpleNamespace(encode=lambda text: list(text))
            def __init__(self):
                self.calls = []
            def __getitem__(self, index):
                return SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(_commit_hash="v1")))
            def encode(self, texts, **kwargs):
                self.calls.extend(texts)
                return np.array([[1., 0.] for _ in texts])
        model = Encoder()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"EMBEDDING_CACHE": str(Path(directory) / "cache.db")}), patch("embedding_search.encoder", return_value=model):
            dense_scores([{"text": "2주 후 재진"}], "질문")
            dense_scores([{"text": "2주 후 재진"}], "질문")
            scores = dense_scores([{"text": "4주 후 재진"}], "질문")
        self.assertEqual(model.calls.count("2주 후 재진"), 1)
        self.assertEqual(model.calls.count("4주 후 재진"), 1)
        self.assertEqual(len(scores), 1)

    def test_invalid_gate_ids_and_inconsistent_decision_rejected(self):
        for decision in [GateDecision(answerable=True, evidence_ids=[]), GateDecision(answerable=False, evidence_ids=["s1"]),
                         GateDecision(answerable=True, evidence_ids=["s2"]), GateDecision(answerable=True, evidence_ids=["s1", "s1"])]:
            with self.assertRaises(ValueError):
                validate_decision(decision, 1)

    def test_data_requires_review_and_prevents_split_leakage(self):
        row = {"id": "a", "scenario_id": "one", "document_id": "one", "provenance": "licensed source",
               "split": "train", "reviewed": True, "question": "언제?", "sources": [{"text": "2주 후 재진", "kind": "OCR"}],
               "target": {"answerable": True, "evidence_ids": ["s1"]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_text(json.dumps(row), encoding="utf-8")
            self.assertEqual(len(read_examples(path)), 1)
            for other in [{**row, "reviewed": False}, {**row, "id": "b", "split": "test"},
                          {**row, "id": "b", "scenario_id": "other", "document_id": "other", "split": "test"}]:
                path.write_text(json.dumps(row) + "\n" + json.dumps(other), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_examples(path)

    def test_training_masks_prompt_and_rejects_truncation(self):
        tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **k: "prompt", encode=lambda text, **k: list(range(len(text))), eos_token_id=999)
        row = {"id": "a", "sources": [], "question": "질문", "target": {"answerable": False, "evidence_ids": []}}
        encoded = encode_example(row, tokenizer, 200)
        self.assertEqual(encoded["labels"][:6], [-100] * 6)
        self.assertEqual(encoded["labels"][-1], 999)
        with self.assertRaises(ValueError):
            encode_example(row, tokenizer, 5)

    def test_hf_gate_abstention_skips_generator(self):
        with patch("gate_model.predict_gate", return_value=GateDecision(answerable=False)), patch("chat_backend.infer") as infer:
            result = followup({"document": "2주 후 재진."}, [], mode="C", retrieval_method="bm25", gate_backend="hf")
        self.assertFalse(result["supported"])
        infer.assert_not_called()

    def test_hf_gate_selected_evidence_reaches_generator(self):
        reply = FollowupReply(answer="2주 후 재진", supported=True, citations=[Citation(source_id="document#1", evidence="2주 후 재진.")])
        with patch("gate_model.predict_gate", return_value=GateDecision(answerable=True, evidence_ids=["s2"])), patch("chat_backend.infer", side_effect=[reply, CardReview(valid=True, issues=[])]) as infer:
            result = followup({"document": "손목 통증. 2주 후 재진."}, [], mode="C", retrieval_method="bm25", gate_backend="hf")
        self.assertTrue(result["supported"])
        self.assertEqual([s["id"] for s in infer.call_args_list[0].args[1]["sources"]], ["document#1"])

    def test_adapter_requires_explicit_path(self):
        with patch.dict(os.environ, {"GATE_ADAPTER": ""}), self.assertRaises(ValueError):
            followup({"document": "2주 후 재진."}, [], mode="C", gate_backend="adapter")


if __name__ == "__main__":
    unittest.main()
