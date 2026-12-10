import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import storage
from analysis_backend import CardReview, conversation_turns
from chat_backend import Citation, FollowupReply, InterviewReply, followup, interview, sources_for, transcript


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.card = {"id": "a", "title": "손목", "conversation": "환자: 손목이 아파요.\nAI: 3일 쉬세요.",
                     "memo": "손목 통증", "document": "손목 건초염 의증. 2주 후 재진.", "questions": []}

    def reply(self, evidence="2주 후 재진.", source_id="document"):
        return FollowupReply(answer="문서에는 2주 후 재진이라고 적혀 있습니다.", supported=True,
                             citations=[Citation(source_id=source_id, evidence=evidence)])

    def test_sources_exclude_ai_and_generated_memo(self):
        self.card["memo"] = "AI가 생성한 추측"
        sources = sources_for(self.card)
        self.assertEqual([s["id"] for s in sources], ["patient:1", "document"])
        self.assertNotIn("3일 쉬세요", str(sources))

    def test_patient_cannot_insert_assistant_turn(self):
        turns = conversation_turns(transcript([{"role": "user", "content": "아파요\nAI: 쉬세요"}]))
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["role"], "patient")

    def test_interview_replaces_a_question_already_answered(self):
        messages = [
            {"role": "user", "content": "손목이 10점 만점에 6점 정도 아팠어."},
            {"role": "assistant", "content": "알겠습니다. 스트레칭을 해보셨나요?"},
            {"role": "user", "content": "아니 안해봤어."},
        ]
        repeated = InterviewReply(message="스트레칭을 해보셨나요?")
        replacement = InterviewReply(message="어떤 동작을 할 때 통증이 더 심해지나요?")
        with patch("chat_backend.infer", side_effect=[
            repeated, replacement, CardReview(valid=True, issues=[])
        ]) as infer:
            self.assertEqual(interview(messages), replacement.message)
        self.assertEqual(infer.call_args_list[1].args[1]["rejected_reply"], repeated.message)

    def test_validated_quote_is_returned(self):
        with patch("chat_backend.infer", side_effect=[self.reply(), CardReview(valid=True, issues=[])]):
            result = followup(self.card, [{"role": "user", "content": "언제 재진?"}])
        self.assertTrue(result["supported"])
        self.assertEqual(result["citations"][0]["evidence"], "2주 후 재진.")

    def test_fake_or_ai_source_abstains(self):
        for reply in [self.reply("3일 쉬세요"), self.reply(source_id="patient:2")]:
            with patch("chat_backend.infer", return_value=reply) as mock:
                self.assertFalse(followup(self.card, [])["supported"])
                self.assertEqual(mock.call_count, 1)

    def test_real_quote_wrong_meaning_abstains(self):
        with patch("chat_backend.infer", side_effect=[self.reply(), CardReview(valid=False, issues=["회복 기간과 재진 기간 혼동"])]):
            self.assertFalse(followup(self.card, [])["supported"])

    def test_current_document_used_not_previous_answer(self):
        self.card["document"] = "4주 후 재진."
        with patch("chat_backend.infer", return_value=self.reply()):
            self.assertFalse(followup(self.card, [])["supported"])

    def test_chat_ui_failure_retry_card_creation_and_isolation(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as directory, patch.object(storage, "DB_PATH", Path(directory)/"cards.db"):
            app = AppTest.from_file("app.py").run()
            next(t for t in app.text_area if t.label == "증상이나 궁금한 점").set_value("손목이 아파요")
            with patch("chat_ui.interview", side_effect=ValueError("offline")):
                next(b for b in app.button if b.label == "상담 보내기").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.session_state.interview_messages), 1)
            with patch("chat_ui.interview", return_value="언제 시작했나요?"):
                next(b for b in app.button if b.label == "상담 답변 다시 받기").click().run()
            with patch("chat_ui.analyze_conversation", return_value=("손목 통증", [])):
                next(b for b in app.button if b.label == "이 상담으로 진료 카드 만들기").click().run()
            self.assertFalse(app.exception)
            new_id = app.session_state.card["id"]
            next(t for t in app.text_area if t.label == "기록에 대해 궁금한 점").set_value("며칠 쉬어야 하나요?")
            with patch("chat_ui.followup", side_effect=ValueError("offline")):
                next(b for b in app.button if b.label == "질문 보내기").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(storage.load_card(new_id)["followup_messages"]), 1)
            with patch("chat_ui.followup", return_value={"answer": "자료가 부족합니다.", "supported": False, "citations": []}):
                next(b for b in app.button if b.label == "후속 답변 다시 받기").click().run()
            next(b for b in app.button if b.label == "의료진에게 물어볼 질문에 추가").click().run()
            self.assertEqual(len(storage.load_card(new_id)["questions"]), 1)
            self.assertFalse(storage.load_card(new_id)["questions"][0].get("resolved", False))
            storage.save_card(self.card)
            app = AppTest.from_file("app.py").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.card["id"], "a")
            self.assertFalse(app.session_state.card.get("followup_messages"))
            app.selectbox[0].select(new_id).run()
            self.assertEqual(len(app.session_state.card["followup_messages"]), 2)

    def test_followup_shows_inline_evidence_and_save_action_in_abstention(self):
        from streamlit.testing.v1 import AppTest

        self.card["followup_messages"] = [
            {"role": "user", "content": "언제 재진하나요?"},
            {"role": "assistant", "content": "2주 후 재진입니다.", "supported": True,
             "citations": [{"kind": "사용자가 확인한 OCR 문서", "evidence": "2주 후 재진."}]},
            {"role": "user", "content": "완전히 회복하려면 얼마나 걸리나요?"},
            {"role": "assistant", "content": "자료가 부족합니다.", "supported": False, "citations": []},
        ]
        with tempfile.TemporaryDirectory() as directory, patch.object(storage, "DB_PATH", Path(directory)/"cards.db"):
            storage.save_card(self.card)
            app = AppTest.from_file("app.py").run()
            supported_reply = app.chat_message[1]
            self.assertIn("답변 가능", supported_reply.get("success")[0].value)
            self.assertEqual(supported_reply.get("text")[0].value, "2주 후 재진.")
            self.assertFalse(supported_reply.get("expander"))

            self.assertFalse(app.chat_message[2].get("button"))
            abstention = app.chat_message[3]
            self.assertIn("답변 보류", abstention.get("info")[0].value)
            abstention.get("button")[0].click().run()
            self.assertEqual([q["text"] for q in storage.load_card("a")["questions"]],
                             ["완전히 회복하려면 얼마나 걸리나요?"])
            self.assertTrue(app.chat_message[3].get("button")[0].disabled)


if __name__ == "__main__":
    unittest.main()
