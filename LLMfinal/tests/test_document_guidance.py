import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from src import storage
from src.analysis_backend import DocumentGuidance, CardReview, suggest_document_questions

DOC = '우측 손목건초염 의증\n손목 사용 제한 및 보조기 착용 등 보존적 치료를 요함\n2주 후재진하여 증상경과 확인 예정.'

class GuidanceTests(unittest.TestCase):
    def draft(self):
        return DocumentGuidance(
            findings=[
                dict(evidence='우측 손목건초염 의증', explanation='오른쪽 손목의 건초염이 의심된다고 적혀 있습니다.'),
                dict(evidence='보조기 착용', explanation='문서에는 보조기를 착용하라고 적혀 있습니다.'),
            ],
            suggestions=[
                dict(text='보조기는 하루 몇 시간 착용하나요?', evidence='보조기 착용',
                     reason='착용 시간이 적혀 있지 않습니다.'),
            ],
        )

    def test_grounded_guidance(self):
        with patch('src.analysis_backend.infer', side_effect=[self.draft(), CardReview(valid=True, issues=[])]):
            result = suggest_document_questions(DOC, [])
        self.assertEqual(len(result.suggestions), 1)
        self.assertIn('의증', result.findings[0].evidence)

    def test_unsupported_quote_rejected(self):
        draft = self.draft()
        draft.suggestions[0].evidence = '회복 기간 3~7일'
        with patch('src.analysis_backend.infer', return_value=draft):
            with self.assertRaises(ValueError):
                suggest_document_questions(DOC, [])

    def test_existing_question_removed(self):
        draft = self.draft()
        with patch('src.analysis_backend.infer', side_effect=[draft, CardReview(valid=True, issues=[])]):
            result = suggest_document_questions(DOC, [{'text': draft.suggestions[0].text}])
        self.assertEqual(result.suggestions, [])

    def test_new_suggestion_requires_an_explanation_for_the_same_source(self):
        draft = self.draft()
        draft.findings.pop()
        with patch('src.analysis_backend.infer', return_value=draft):
            with self.assertRaisesRegex(ValueError, "같은 원문"):
                suggest_document_questions(DOC, [])

    def test_failed_relevance_review_rejected(self):
        with patch('src.analysis_backend.infer', side_effect=[self.draft(), CardReview(valid=False, issues=['중복'])]):
            with self.assertRaises(ValueError):
                suggest_document_questions(DOC, [])

    def test_document_tab_groups_original_explanation_and_question(self):
        from streamlit.testing.v1 import AppTest

        draft = self.draft()
        with tempfile.TemporaryDirectory() as directory, patch.object(storage, 'DB_PATH', Path(directory) / 'cards.db'):
            storage.save_card({
                'id': 'wrist', 'title': '손목', 'document': DOC, 'memo': '손목 통증',
                'conversation': '환자: 손목이 아파요.', 'questions': [], 'guidance': draft.model_dump(),
            })
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
            self.assertFalse(app.exception)
            tab = app.button(key='nav_문서').click().run()
            labels = [item.value for item in tab.caption if item.value in
                      ('원문', '쉬운 설명', '다음 진료에서 물어볼 질문')]
            self.assertEqual(labels[:6], ['원문', '쉬운 설명', '다음 진료에서 물어볼 질문'] * 2)
            self.assertIn('보조기 착용', [item.value for item in tab.text])
            next(button for button in tab.button if button.label == '질문 목록에 추가').click().run()
            saved = storage.load_card('wrist')['questions']
            self.assertEqual([(q['text'], q['suggestion_source']) for q in saved],
                             [('보조기는 하루 몇 시간 착용하나요?', '보조기 착용')])
