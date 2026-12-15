"""Run with: python -m unittest test_analysis_backend -v (no model required)."""
import unittest
from unittest.mock import patch

from src.analysis_backend import CardResult, CardReview, analyze_conversation, conversation_turns, validate_card


WRIST = """환자: 지난주부터 오른쪽 손목이 너무 아파.
AI: 손목 건염 가능성이 있어. 손목 중앙을 누르면 아파?
환자: 1. 손바닥 쪽 손목 중앙이 아파
2. 손목을 돌릴 때나 움직일 때 아파.
3. 욱신거리는 느낌에 가까워.
4. 다른 증상은 없어.
5. 최근 마우스와 키보드를 많이 사용하긴했어.
AI: 가만히 있을 때는 전혀 아프지 않아?
환자: 현재 손목 통증 강도는 10점 만점에 5점이야."""


def item(text, turn_id=1, evidence=None):
    return dict(text=text, patient_quotes=[dict(turn_id=turn_id, evidence=evidence or text)])


class ConversationTests(unittest.TestCase):
    def setUp(self):
        patcher = patch('src.analysis_backend.extract_patient_questions', return_value=[])
        self.question_extractor = patcher.start()
        self.addCleanup(patcher.stop)

    def test_answered_question_is_retained(self):
        text = '환자: 손목이 아파.\n환자: 며칠 덜 써야 좋아질까?\nAI: 3~7일 정도입니다.'
        question = CardResult(memo_items=[], questions=[item('며칠 덜 써야 좋아질까?', 2)]).questions
        self.question_extractor.return_value = question
        draft = CardResult(memo_items=[
            item('손목이 아파.'),
            item('손목 사용 감소 기간: 3~7일', 2, '며칠 덜 써야 좋아질까?'),
        ], questions=[])
        with patch('src.analysis_backend.infer', side_effect=[draft, CardReview(valid=True, issues=[])]):
            memo, questions = analyze_conversation(text, live=True)
        self.assertEqual(questions, ['며칠 덜 써야 좋아질까?'])
        self.assertNotIn('3~7', memo)

    def test_keeps_duration_reported_by_patient(self):
        text = '환자: 손목을 3~7일 정도 덜 썼어요.'
        draft = CardResult(memo_items=[
            item('손목 사용 감소 기간: 3–7일', 1, '3~7일 정도 덜 썼어요.')
        ], questions=[])
        with patch('src.analysis_backend.infer', side_effect=[draft, CardReview(valid=True, issues=[])]):
            memo, _ = analyze_conversation(text, live=True)
        self.assertIn('3–7일', memo)

    def test_grouped_memo_checks_every_patient_quote(self):
        entry = item('시작과 위치: 지난주부터 오른쪽 손목 중앙이 아픔', 1, '지난주부터')
        entry['patient_quotes'].append(dict(turn_id=3, evidence='손바닥 쪽 손목 중앙이 아파'))
        result = CardResult(memo_items=[entry], questions=[])
        turns = conversation_turns(WRIST)
        self.assertEqual(validate_card(result, turns), (entry['text'], []))
        result.memo_items[0].patient_quotes[1].turn_id = 1
        with self.assertRaisesRegex(ValueError, '환자 원문'):
            validate_card(result, turns)

    def test_spacing_in_quote_is_restored_to_the_patient_original(self):
        turns = conversation_turns("환자: 뻐근한느낌이에요.")
        result = CardResult(memo_items=[item("양상: 뻐근한 느낌", evidence="뻐근한 느낌")], questions=[])
        self.assertEqual(validate_card(result, turns), ("양상: 뻐근한 느낌", []))
        self.assertEqual(result.memo_items[0].patient_quotes[0].evidence, "뻐근한느낌")
        result.memo_items[0].patient_quotes[0].evidence = "찌릿한 느낌"
        with self.assertRaisesRegex(ValueError, "환자 원문"):
            validate_card(result, turns)

    def test_multiline_roles_and_order(self):
        turns = conversation_turns(WRIST)
        self.assertEqual([t['turn_id'] for t in turns], [1, 2, 3, 4, 5])
        self.assertIn('5. 최근 마우스', turns[2]['text'])
        self.assertEqual([t['role'] for t in turns], ['patient', 'assistant', 'patient', 'assistant', 'patient'])

    def test_full_conversation_model_input_and_empty_questions(self):
        result = CardResult(memo_items=[item('지난주부터 오른쪽 손목이 너무 아파.')], questions=[])
        with patch('src.analysis_backend.infer', side_effect=[result, CardReview(valid=True, issues=[])]) as infer:
            memo, questions = analyze_conversation(WRIST, live=True)
        self.assertIn('손목', memo)
        self.assertEqual(questions, [])
        self.assertEqual(infer.call_args_list[0].args[1], {
            'turns': conversation_turns(WRIST), 'patient_turn_ids': [1, 3, 5]})

    def test_ai_source_is_repaired_once_and_reviewed(self):
        invalid = CardResult(memo_items=[item('추가 확인 필요', 4, '가만히 있을 때는 전혀 아프지 않아?')], questions=[])
        corrected = CardResult(memo_items=[item('지난주부터 오른쪽 손목이 너무 아파.')], questions=[])
        with patch('src.analysis_backend.infer', side_effect=[
            invalid, corrected, CardReview(valid=True, issues=[])
        ]) as infer:
            self.assertEqual(analyze_conversation(WRIST, live=True)[1], [])
        self.assertEqual(infer.call_count, 3)
        self.assertIn('AI 발화', infer.call_args_list[1].args[1]['validation_error'])

    def test_failed_repair_is_not_accepted_or_retried(self):
        invalid = CardResult(memo_items=[item('추가 확인 필요', 4, '가만히 있을 때는 전혀 아프지 않아?')], questions=[])
        with patch('src.analysis_backend.infer', side_effect=[invalid, invalid]) as infer:
            with self.assertRaisesRegex(ValueError, 'AI 발화'):
                analyze_conversation(WRIST, live=True)
        self.assertEqual(infer.call_count, 2)

    def test_ai_question_cannot_be_evidence(self):
        result = CardResult(memo_items=[item('지난주부터 오른쪽 손목이 너무 아파.')],
                            questions=[item('가만히 있을 때는 전혀 아프지 않아?', 4)])
        with self.assertRaises(ValueError):
            validate_card(result, conversation_turns(WRIST))

    def test_numbered_symptom_is_not_question(self):
        result = CardResult(memo_items=[item('지난주부터 오른쪽 손목이 너무 아파.')],
                            questions=[item('손바닥 쪽 손목 중앙이 아파', 3)])
        with self.assertRaises(ValueError):
            with patch('src.analysis_backend.infer', side_effect=[result, CardReview(valid=False, issues=['증상 진술'])]):
                analyze_conversation(WRIST, live=True)

    def test_real_and_indirect_questions(self):
        text = '환자: 손목이 아파. 언제 다시 방문해야 하나요? 검사가 필요한지 궁금해요.'
        result = CardResult(memo_items=[item('손목이 아파.')], questions=[
            item('언제 다시 방문해야 하나요?'), item('검사가 필요한지 궁금해요.')])
        self.assertEqual(len(validate_card(result, conversation_turns(text))[1]), 2)

    def test_corrections_keep_order(self):
        turns = conversation_turns('환자: 월요일부터 아파.\nAI: 다시 확인해줘.\n환자: 화요일이었어.')
        self.assertEqual([t['text'] for t in turns if t['role'] == 'patient'], ['월요일부터 아파.', '화요일이었어.'])

    def test_contextual_reply(self):
        text = 'AI: 움직일 때 더 아픈가요?\n환자: 네, 그때만요.'
        entry = item('움직일 때만 아픕니다.', 2, '네, 그때만요.')
        entry['context'] = [dict(turn_id=1, evidence='움직일 때 더 아픈가요?')]
        result = CardResult(memo_items=[entry], questions=[])
        self.assertEqual(validate_card(result, conversation_turns(text))[0], '움직일 때만 아픕니다.')
        result.memo_items[0].context[0].turn_id = 3
        with self.assertRaises(ValueError):
            validate_card(result, conversation_turns(text))

    def test_quoted_ai_question_rejected_by_review(self):
        text = '환자: 손목이 아파. AI가 "가만히 있어도 아파?"라고 물었어요.'
        result = CardResult(memo_items=[item('손목이 아파.')],
                            questions=[item('가만히 있어도 아파?')])
        with patch('src.analysis_backend.infer', side_effect=[result, CardReview(valid=False, issues=['인용문'])]):
            with self.assertRaises(ValueError):
                analyze_conversation(text, live=True)

    def test_question_without_question_mark(self):
        text = '환자: 손목이 아파. 검사 필요 여부를 설명 부탁드려요'
        result = CardResult(memo_items=[item('손목이 아파.')],
                            questions=[item('검사 필요 여부를 설명 부탁드려요')])
        self.assertEqual(len(validate_card(result, conversation_turns(text))[1]), 1)

    def test_missing_role_rejected(self):
        with self.assertRaises(ValueError):
            conversation_turns('지난주부터 손목이 아파.')


if __name__ == '__main__':
    unittest.main()
