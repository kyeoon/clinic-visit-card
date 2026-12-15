"""Recovery regressions: real Streamlit UI and SQLite, no model or GPU."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from src import storage
from src.analysis_backend import ModelAnswerError


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    if app.exception:
        raise AssertionError(app.exception[0].message)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        db = patch.object(storage, "DB_PATH", Path(self.directory.name) / "cards.db")
        db.start()
        self.addCleanup(db.stop)

    def test_draft_survives_restart_new_card_and_successful_conversion(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.text_input(key="new_card_title_input").set_value("배 통증").run()
        app.text_area(key="interview_text").set_value("어젯밤부터 배가 아파요").run()
        # Input committed on blur survives before sending, without model calls.
        draft = storage.list_drafts()[0]
        self.assertEqual(draft["input"], "어젯밤부터 배가 아파요")
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.button(key="resume_" + draft["id"]).click().run()
        self.assertEqual(app.text_area(key="interview_text").value, draft["input"])
        with patch("src.chat_ui.interview", side_effect=ModelAnswerError("offline")):
            click(app, "상담 보내기")
        self.assertEqual(storage.list_drafts()[0]["input"], "")
        click(app, "+ 새 카드 만들기")
        self.assertEqual(app.session_state.interview_messages, [])
        self.assertEqual(storage.list_drafts()[0]["messages"][0]["content"], draft["input"])
        app.text_input(key="new_card_title_input").set_value("다른 상담").run()
        self.assertEqual(len(storage.list_drafts()), 2)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.button(key="resume_" + draft["id"]).click().run()
        with patch("src.chat_ui.interview", return_value="어느 부분이 아픈가요?"):
            click(app, "상담 답변 다시 받기")
        with patch("src.chat_ui.analyze_conversation", return_value=("배 통증", [])):
            click(app, "이 상담으로 진료 카드 만들기")
        self.assertEqual(storage.load_card()["title"], "배 통증")
        self.assertNotIn(draft["id"], [d["id"] for d in storage.list_drafts()])
        self.assertEqual(len(storage.list_drafts()), 1)

    def test_pending_interview_edit_clears_cached_turn_and_cancel_unblocks(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.text_area(key="interview_text").set_value("어제부터 아파요")
        with patch("src.chat_ui.interview", side_effect=ModelAnswerError("offline")):
            click(app, "상담 보내기")
        app.session_state.interview_messages[-1]["interview_flow"] = {"stale": True}
        app.session_state.interview_messages[-1]["interview_reply"] = "오래된 응답"
        click(app, "마지막 입력 수정")
        app.text_area(key="pending_text_interview").set_value("사흘 전부터 아파요")
        click(app, "수정 내용 저장")
        self.assertEqual(storage.list_drafts()[0]["messages"], [{"role": "user", "content": "사흘 전부터 아파요"}])
        with patch("src.chat_ui.interview", return_value="어디가 아픈가요?") as model:
            click(app, "상담 답변 다시 받기")
        self.assertEqual(model.call_args.args[0][0]["content"], "사흘 전부터 아파요")
        app.text_area(key="interview_text").set_value("배")
        with patch("src.chat_ui.interview", side_effect=ModelAnswerError("offline")):
            click(app, "상담 보내기")
        click(app, "마지막 입력 취소")
        self.assertEqual(len(storage.list_drafts()[0]["messages"]), 2)
        self.assertFalse(next(b for b in app.button if b.label == "상담 보내기").disabled)

    def card(self):
        return {"id": "a", "title": "진료", "conversation": "환자: 배가 아파요", "memo": "배 통증",
                "document": "이전 문서", "guidance": {"old": True}, "questions": [
                    {"id": "q", "text": "언제 다시 오나요?", "evidence": "이전 근거", "explanation": "이전 설명",
                     "confirmed": True, "resolved": True, "answer_note": "다음 주에 방문"}]}

    def test_cancelling_only_turn_does_not_restore_deleted_input(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.text_area(key="interview_text").set_value("잘못 보낸 내용")
        with patch("src.chat_ui.interview", side_effect=ModelAnswerError("offline")):
            click(app, "상담 보내기")
        self.assertEqual(len(storage.list_drafts()), 1)
        click(app, "마지막 입력 취소")
        self.assertEqual(storage.list_drafts(), [])
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        self.assertEqual(app.session_state.interview_messages, [])

    def test_document_saved_without_model_and_retained_after_analysis_failure(self):
        storage.save_card(self.card())
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.button(key="nav_문서").click().run()
        app.text_area(key="document_input_a").set_value("2주 후 재진.").run()
        with patch("src.analysis_backend.match_document", side_effect=ModelAnswerError("offline")) as model:
            click(app, "원문 저장")
            model.assert_not_called()
            click(app, "저장된 문서로 질문 분석")
        saved = storage.load_card("a")
        self.assertEqual(saved["document"], "2주 후 재진.")
        self.assertNotIn("guidance", saved)
        question = saved["questions"][0]
        self.assertIsNone(question["evidence"])
        self.assertIsNone(question["explanation"])
        self.assertTrue(question["resolved"])
        self.assertEqual(question["answer_note"], "다음 주에 방문")
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        app.button(key="nav_문서").click().run()
        self.assertEqual(app.text_area(key="document_input_a").value, saved["document"])
        app.text_area(key="document_input_a").set_value("   ").run()
        click(app, "원문 저장")
        self.assertEqual(storage.load_card("a")["document"], saved["document"])

    def test_pending_followup_edit_and_cancel_persist_across_sessions(self):
        card = self.card()
        card.pop("guidance")
        card["followup_messages"] = [{"role": "user", "content": "언제?"}]
        storage.save_card(card)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        click(app, "마지막 입력 수정")
        app.text_area(key="pending_text_followup_a").set_value("다시 방문하는 날짜는?")
        click(app, "수정 내용 저장")
        self.assertEqual(storage.load_card("a")["followup_messages"][0]["content"], "다시 방문하는 날짜는?")
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
        click(app, "마지막 입력 취소")
        self.assertEqual(storage.load_card("a")["followup_messages"], [])
        self.assertFalse(next(b for b in app.button if b.label == "질문 보내기").disabled)


if __name__ == "__main__":
    unittest.main()
