"""Offline regressions for incomplete shared responses; no browser required."""
import unittest
from unittest.mock import Mock

from src.shared_chat import has_failed_response, load_complete_turns


FAILED = [["user", "손목이 아파"], ["assistant", "This response couldn’t load."]]
COMPLETE = [["user", "손목이 아파"], ["assistant", "언제부터 아팠나요?"]]


def page_with(results):
    page = Mock()
    page.url = 'https://chatgpt.com/share/6b0aca3c-bebc-83e8-8721-6962cb324ad9'
    page.reload.return_value.ok = True
    page.locator.return_value.evaluate_all.side_effect = results
    return page


class SharedChatTests(unittest.TestCase):
    def test_placeholder_variants(self):
        for text in ["This response couldn’t load.", "This response couldn't load.\nRetry",
                     "This response could not load.", "응답을 불러오지 못했습니다."]:
            self.assertTrue(has_failed_response([["assistant", text]]))

    def test_patient_quote_and_normal_answer_allowed(self):
        self.assertFalse(has_failed_response([["user", "This response couldn’t load."]]))
        self.assertFalse(has_failed_response([["assistant", "The message 'This response couldn’t load.' is an error."]]))
        self.assertFalse(has_failed_response(COMPLETE))

    def test_success_without_reload(self):
        page = page_with([COMPLETE])
        self.assertEqual(load_complete_turns(page), COMPLETE)
        page.reload.assert_not_called()

    def test_recovers_during_wait(self):
        page = page_with([FAILED, COMPLETE])
        self.assertEqual(load_complete_turns(page), COMPLETE)
        page.wait_for_timeout.assert_called_once_with(1000)
        page.reload.assert_not_called()

    def test_recovers_after_reload(self):
        page = page_with([FAILED] * 3 + [COMPLETE])
        self.assertEqual(load_complete_turns(page), COMPLETE)
        page.reload.assert_called_once()

    def test_persistent_error_never_returned(self):
        page = page_with([FAILED] * 6)
        with self.assertRaisesRegex(ValueError, '일부 AI 답변'):
            load_complete_turns(page)
        page.reload.assert_called_once()
        self.assertEqual(page.locator.return_value.evaluate_all.call_count, 6)

    def test_reload_redirect_rejected(self):
        page = page_with([FAILED] * 3)
        page.url = 'https://chatgpt.com/auth/login'
        with self.assertRaisesRegex(ValueError, '재접속'):
            load_complete_turns(page)


if __name__ == '__main__':
    unittest.main()
