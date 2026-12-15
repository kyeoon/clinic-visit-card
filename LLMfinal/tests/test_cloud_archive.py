from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

from src import storage


class CloudArchiveTests(unittest.TestCase):
    def test_browser_sessions_have_separate_archives(self):
        entry = str(Path(__file__).resolve().parents[1] / "cloud_app.py")
        first = AppTest.from_file(entry).run()
        second = AppTest.from_file(entry).run()
        for app in (first, second):
            self.assertFalse(app.exception)
        path = Path(first.session_state["_archive"].name) / "cards.sqlite3"
        other = Path(second.session_state["_archive"].name) / "cards.sqlite3"
        self.assertNotEqual(path, other)
        token = storage.session_db.set(path)
        try:
            storage.save_draft({"id": "example", "title": "Sample", "messages": []})
            storage.session_db.set(other)
            self.assertEqual(storage.list_drafts(), [])
        finally:
            storage.session_db.reset(token)
        first.run()
        self.assertFalse(first.exception)
        second.run()
        self.assertIn("resume_example", [b.key for b in first.button])
        self.assertNotIn("resume_example", [b.key for b in second.button])
        self.assertEqual(first.session_state["_archive"].name, str(path.parent))
