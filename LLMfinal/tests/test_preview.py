import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
from src import storage
from streamlit.testing.v1 import AppTest


class PreviewTest(unittest.TestCase):
    def test_offline_walkthrough(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(storage, "DB_PATH", Path(temp)/"cards.db"):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
            app.radio(key="mode").set_value("오프라인 체험").run()

            def click(label):
                next(b for b in app.button if b.label == label).click().run()
                self.assertFalse(app.exception)

            click("진료 카드 열기")
            click("예시 문서로 이동")
            click("예시 문서 불러오기")
            click("질문 목록에 추가")
            click("후속 질문과 근거 보기")
            self.assertIn("2주 후", app.session_state.preview_card["questions"][2]["evidence"])
            self.assertIsNone(app.session_state.preview_card["questions"][0]["evidence"])
            self.assertTrue(any("답변 가능" in item.value for item in app.success))
            app.radio[1].set_value("그럼 2주 뒤에는 다 낫는 건가요?").run()
            self.assertTrue(any("답변 보류" in item.value for item in app.info))
            click("의료진에게 물어볼 질문에 추가")
            self.assertEqual(len(app.session_state.preview_card["questions"]), 5)
            click("체험 초기화")
            self.assertIsNone(app.session_state.preview_card["document"])
            click("진료 카드 열기")
            click("확인 완료로 표시")
            click("확인 완료")
            self.assertTrue(app.session_state.preview_card["questions"][0]["resolved"])
            self.assertEqual(storage.list_cards(), [])
            self.assertEqual(storage.list_drafts(), [])
