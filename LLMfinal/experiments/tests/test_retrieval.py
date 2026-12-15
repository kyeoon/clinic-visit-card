import unittest
from unittest.mock import patch
from chat_backend import followup, Answerability
from retrieval import retrieve


class RetrievalTests(unittest.TestCase):
    def test_relevant_sentence_keeps_exact_source_and_unique_id(self):
        sources = [{"id": "document", "kind": "문서", "text": "주소 서울. 보조기 착용 안내. 전화 번호. 재진 예약 안내."}]
        result = retrieve(sources, "보조기 착용", top_k=1)
        self.assertEqual(result[0]["text"], "보조기 착용 안내.")
        self.assertEqual(result[0]["id"], "document#1")

    def test_gate_abstains_without_generating_answer(self):
        card = {"document": "2주 후 재진.", "questions": []}
        with patch("chat_backend.infer", return_value=Answerability(answerable=False, reason="회복 기간 없음")) as model:
            result = followup(card, [{"role": "user", "content": "언제 회복?"}], mode="C")
            self.assertFalse(result["supported"])
            self.assertEqual(model.call_count, 1)

    def test_no_sources(self):
        self.assertEqual(retrieve([], "질문"), [])
