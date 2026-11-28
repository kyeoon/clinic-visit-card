import unittest
from unittest.mock import patch
from analysis_backend import DocumentGuidance, CardReview, suggest_document_questions

DOC = '우측 손목건초염 의증\n손목 사용 제한 및 보조기 착용 등 보존적 치료를 요함\n2주 후재진하여 증상경과 확인 예정.'

class GuidanceTests(unittest.TestCase):
    def draft(self):
        return DocumentGuidance(findings=[dict(evidence='우측 손목건초염 의증', explanation='문서에 의증으로 기록되어 있습니다.')], suggestions=[dict(text='보조기는 하루 몇 시간 착용하나요?', evidence='보조기 착용', reason='착용 시간이 적혀 있지 않습니다.')])

    def test_grounded_guidance(self):
        with patch('analysis_backend.infer', side_effect=[self.draft(), CardReview(valid=True, issues=[])]):
            result = suggest_document_questions(DOC, [])
        self.assertEqual(len(result.suggestions), 1)
        self.assertIn('의증', result.findings[0].evidence)

    def test_unsupported_quote_rejected(self):
        draft = self.draft()
        draft.suggestions[0].evidence = '회복 기간 3~7일'
        with patch('analysis_backend.infer', return_value=draft):
            with self.assertRaises(ValueError):
                suggest_document_questions(DOC, [])

    def test_existing_question_removed(self):
        draft = self.draft()
        with patch('analysis_backend.infer', side_effect=[draft, CardReview(valid=True, issues=[])]):
            result = suggest_document_questions(DOC, [{'text': draft.suggestions[0].text}])
        self.assertEqual(result.suggestions, [])

    def test_failed_relevance_review_rejected(self):
        with patch('analysis_backend.infer', side_effect=[self.draft(), CardReview(valid=False, issues=['중복'])]):
            with self.assertRaises(ValueError):
                suggest_document_questions(DOC, [])
