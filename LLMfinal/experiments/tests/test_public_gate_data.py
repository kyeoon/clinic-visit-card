import json
import tempfile
import unittest
from pathlib import Path
from build_public_gate_data import assign_groups, convert, sentence_spans, write_review, validate_automatic
from gate_data import read_examples


class PublicDataTests(unittest.TestCase):
    def row(self, **overrides):
        return {"guid": "demo", "context": "배경 내용입니다. " * 12 + "2주 후 재진.", "title": "문서", "source": "public",
                "upstream_split": "train", "is_impossible": False, "question_type": 1,
                "question": "언제?", "answers": {"text": ["2주"], "answer_start": [120]},
                "assigned_split": "train", "group_id": "group", **overrides}

    def test_offsets_and_no_false_evidence_on_impossible(self):
        row = self.row()
        row["answers"]["answer_start"] = [row["context"].index("2주")]
        converted = convert(row)
        self.assertEqual(converted["target"]["evidence_ids"], ["s13"])
        self.assertFalse(converted["reviewed"])
        negative = convert({**row, "is_impossible": True})
        self.assertEqual(negative["target"]["evidence_ids"], [])

    def test_invalid_span_is_rejected(self):
        with self.assertRaises(ValueError):
            convert(self.row(answers={"text": ["없는 답"], "answer_start": [0]}))

    def automatic_row(self):
        raw = self.row()
        raw["answers"]["answer_start"] = [raw["context"].index("2주")]
        row = convert(raw)
        row["validation"] = {"method": "public_label_automatic_v1", "status": "passed", "human_reviewed": False}
        return row

    def test_automatic_data_loads_without_claiming_human_review(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "auto.jsonl"
            row = self.automatic_row()
            path.write_text(json.dumps(row), encoding="utf-8")
            self.assertFalse(read_examples(path)[0]["reviewed"])
            row["target"]["evidence_ids"] = ["s1"]
            path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_examples(path)

    def test_ambiguous_or_complex_annotations_excluded(self):
        row = self.automatic_row()
        row["annotation"]["question_type"] = 2
        with self.assertRaisesRegex(ValueError, "complex_question_type"):
            validate_automatic(row)
        row = self.automatic_row()
        row["annotation"]["original_answers"] = {"answer_start": [0, 10], "text": ["배경", "배경"]}
        with self.assertRaisesRegex(ValueError, "ambiguous_evidence_sentences"):
            validate_automatic(row)

    def test_automatic_public_label_changes_rejected(self):
        row = self.automatic_row()
        row["target"] = {"answerable": False, "evidence_ids": []}
        with self.assertRaisesRegex(ValueError, "changed_public_label"):
            validate_automatic(row)

    def test_automatic_impossible_ignores_plausible_answer(self):
        row = self.automatic_row()
        row["annotation"].update(original_is_impossible=True, question_type=3)
        row["target"] = {"answerable": False, "evidence_ids": []}
        validate_automatic(row)

    def test_transitive_title_context_grouping_holds_out_overlap(self):
        rows = [self.row(title="A", context="first"), self.row(title="A", context="second"),
                self.row(title="B", context="second", upstream_split="validation")]
        assign_groups(rows)
        self.assertEqual(len({r["group_id"] for r in rows}), 1)
        self.assertEqual({r["assigned_split"] for r in rows}, {"test"})

    def test_sentence_offsets_preserve_original(self):
        text = "  첫째.\n 둘째!  셋째? "
        for start, end, sentence in sentence_spans(text):
            self.assertEqual(text[start:end], sentence)
        self.assertEqual(len(sentence_spans(text)), 3)

    def test_review_html_escapes_embedded_script(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "review.html"
            write_review([{"text": "</script><script>alert(1)</script>"}], path)
            self.assertNotIn("<script>alert(1)", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
