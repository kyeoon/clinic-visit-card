import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src import storage
from src.card_export import export_html

class ArchiveTests(unittest.TestCase):
    def test_migration_and_independent_cards(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(storage, 'DB_PATH', Path(directory)/'cards.db'):
            old = {'id':'old', 'memo':'original', 'questions':[]}
            with sqlite3.connect(storage.DB_PATH) as connection:
                connection.execute('CREATE TABLE cards (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
                connection.execute('INSERT INTO cards VALUES (1,?)', (json.dumps(old),))
            connection.close()
            self.assertEqual(storage.load_card(), old)
            old['memo'] = 'edited'
            storage.save_card(old)
            storage.save_card({'id':'new', 'memo':'other', 'questions':[{'answer_note':'heard', 'resolved':True}]})
            self.assertEqual(len(storage.list_cards()), 2)
            self.assertEqual(storage.load_card('old')['memo'], 'edited')
            self.assertTrue(storage.load_card('new')['questions'][0]['resolved'])
            self.assertEqual(storage.load_card('new')['questions'][0]['answer_note'], 'heard')

    def test_export_escapes_content_and_keeps_sources(self):
        html = export_html({'title':'<script>alert(1)</script>', 'memo':'pain', 'document':'source', 'questions':[{'text':'question', 'answer_note':'<img src=x>', 'resolved':True}]})
        self.assertNotIn('<script>', html)
        self.assertNotIn('<img', html)
        self.assertIn('해결 완료', html)
        self.assertIn('source', html)

    def test_ui_archive_and_answer(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as directory, patch.object(storage, 'DB_PATH', Path(directory)/'cards.db'):
            for name in ['a','b']:
                storage.save_card({'id':name, 'title':name, 'conversation':name, 'memo':name, 'document':None, 'questions':[{'id':'q'+name,'text':name,'evidence':None,'confirmed':False}]})
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.active_page, '상담')
            app.button(key='nav_진료 카드').click().run()
            next(b for b in app.button if b.label=='확인 완료로 표시').click().run()
            app.text_area(key='answer_note_qb').set_value('진료 답변')
            next(b for b in app.button if b.label=='확인 완료').click().run()
            self.assertFalse(app.exception)
            self.assertEqual(storage.load_card('b')['questions'][0]['answer_note'], '진료 답변')
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
            app.selectbox[0].select('a').run()
            self.assertFalse(app.exception)
            self.assertIsNone(app.session_state.active_editor)
            next(b for b in app.button if b.label=='+ 새 카드 만들기').click().run()
            self.assertEqual(len(storage.list_cards()), 2)
            self.assertIsNone(app.selectbox[0].value)
            app.selectbox[0].select('a').run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.card['id'], 'a')
            self.assertFalse(app.session_state.new_card)
            next(b for b in app.button if b.label=='+ 새 카드 만들기').click().run()
            app.text_area(key='conversation_input').set_value('환자: 손목이 아파요.').run()
            self.assertFalse(next(b for b in app.button if b.label=='진료 준비 카드 만들기').disabled)
            with patch('src.analysis_backend.analyze_conversation', return_value=('손목 통증', [])) as analyze:
                next(b for b in app.button if b.label=='진료 준비 카드 만들기').click().run()
            analyze.assert_called_once_with('환자: 손목이 아파요.', live=True)
            self.assertFalse(app.exception)
            self.assertEqual(len(storage.list_cards()), 3)

if __name__ == '__main__':
    unittest.main()
