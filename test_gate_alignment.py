import copy
import json
import tempfile
import unittest
from pathlib import Path
from gate_model import parse_gate_output, prompt_messages, SYSTEM
from evaluate_gate import load_cases
from compare_gate_results import compare


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.sources = [{"kind": "OCR", "text": "2주 후 재진."}]
        self.positive = {"requested_information": "재진 시점", "available_information": "2주 후 재진",
            "information_matches": True, "missing_information": [], "answerable": True,
            "evidence_ids": ["s1"], "support_quotes": [{"source_id": "s1", "quote": "2주 후 재진."}]}

    def parse(self, row):
        return parse_gate_output(json.dumps(row), self.sources, "alignment")

    def test_supported_information_with_exact_quote(self):
        self.assertTrue(self.parse(self.positive).answerable)

    def test_negative_can_quote_related_but_insufficient_source(self):
        row = {**self.positive, "requested_information": "완전 회복 시점", "information_matches": False,
               "answerable": False, "missing_information": ["완전 회복 시점"], "evidence_ids": []}
        self.assertFalse(self.parse(row).answerable)

    def test_inconsistent_or_missing_evidence_rejected(self):
        for change in ({"information_matches": False}, {"missing_information": ["기간"]},
                       {"support_quotes": []}, {"support_quotes": [{"source_id": "s1", "quote": "2주 후 완치"}]},
                       {"support_quotes": [{"source_id": "s2", "quote": "2주 후 재진."}]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.parse({**self.positive, **change})

    def test_legacy_prompt_and_output_remain_unchanged(self):
        self.assertEqual(prompt_messages([], [])[0]["content"], SYSTEM)
        result = parse_gate_output('{"answerable":false,"evidence_ids":[]}', self.sources, "basic")
        self.assertEqual(result.model_dump(), {"answerable": False, "evidence_ids": []})
        with self.assertRaises(ValueError):
            prompt_messages([], [], "unknown")

    def test_clinical_cases_exclude_ai_sources(self):
        row = {"id": "a", "split": "test", "question": "회복 기간?", "answerable": False,
               "card": {"conversation": "환자: 아파요\nAI: 3일이면 낫습니다", "document": "2주 후 재진."}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clinical.jsonl"
            path.write_text(json.dumps(row), encoding="utf-8")
            cases = load_cases(path, "clinical", "test", "bm25")
        self.assertNotIn("3일", str(cases[0]["sources"]))
        self.assertNotIn("evidence_ids", cases[0]["target"])

    def test_comparison_checks_sources_and_counts_regressions(self):
        a = {"id": "a", "target": {"answerable": True}, "question": "q", "sources": self.sources,
             "dataset_sha256": "hash", "dataset_format": "gate", "split": "validation", "retrieval": "provided_sources",
             "base": "same-model", "revision": "same-revision", "correct": True}
        b = {**a, "correct": False, "error": "invalid JSON"}
        self.assertEqual(compare([a], [b])["regressed_ids"], ["a"])
        b = copy.deepcopy(b)
        b["sources"][0]["text"] = "다른 문서"
        with self.assertRaises(ValueError):
            compare([a], [b])


if __name__ == "__main__":
    unittest.main()
