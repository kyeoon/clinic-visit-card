import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from src.analysis_backend import ModelAnswerError
from src.interview_flow import (Update, TurnInterpretation, SemanticReview, interview,
                            empty_memory, apply_updates, select_question, QUESTIONS)


def update(topic, quote, status="확인됨", correction=False):
    return Update(topic=topic, quote=quote, status=status, correction=correction)


def extraction(*updates, urgent=False, urgent_quote=""):
    return TurnInterpretation(updates=list(updates), urgent=urgent, urgent_quote=urgent_quote)


class InterviewFlowTests(unittest.TestCase):
    def turn(self, messages, text, parsed=None, approved=None):
        messages.append({"role": "user", "content": text})
        responses = [] if parsed is None else [parsed]
        if parsed and parsed.updates:
            responses.append(SemanticReview(approved_topics=approved if approved is not None else [u.topic for u in parsed.updates]))
        with patch("src.interview_flow.infer", side_effect=responses) as model:
            reply = interview(messages)
        saved = messages[-1]
        messages.append({"role": "assistant", "content": reply})
        self.assertFalse(any(word in reply for word in ["양상", "강도", "악화", "완화", "동반 증상"]))
        return saved, model.call_count

    def test_abdominal_full_conversation_with_topic_matched_replies(self):
        messages = []
        first, _ = self.turn(messages, "어젯밤부터 배가 아파서 잠을 못자", extraction(
            update("시작 시점", "어젯밤부터"), update("부위", "배", "불명확"), update("일상 영향", "잠을 못자")))
        self.assertEqual(first["interview_flow"]["pending_topic"], "부위")
        second, calls = self.turn(messages, "모르겠어")
        self.assertEqual(calls, 0)
        self.assertEqual(second["interview_flow"]["slots"]["부위"]["status"], "모름")
        self.assertEqual(second["interview_flow"]["pending_topic"], "양상")
        third, _ = self.turn(messages, "누가 막 배를 찌르는 것 같아", extraction(update("양상", "누가 막 배를 찌르는 것 같아")))
        self.assertEqual(third["interview_flow"]["pending_topic"], "강도")
        fourth, _ = self.turn(messages, "밤에는 많이 아프고 낮에는 좀 괜찮아", extraction(update("악화·완화 요인", "밤에는 많이 아프고 낮에는 좀 괜찮아")))
        self.assertEqual(fourth["interview_flow"]["pending_topic"], "동반 증상")
        fifth, _ = self.turn(messages, "없어")
        self.assertEqual(fifth["interview_flow"]["slots"]["동반 증상"]["status"], "확인됨")
        self.assertEqual(fifth["interview_flow"]["pending_topic"], "강도")
        sixth, _ = self.turn(messages, "잘 모르겠어")
        self.assertEqual(sixth["interview_flow"]["pending_topic"], "")
        self.assertIn("카드", sixth["interview_reply"])
        self.assertEqual(sixth["interview_flow"]["slots"]["시작 시점"]["quote"], "어젯밤부터")
        self.assertEqual(sixth["interview_flow"]["asked"]["시작 시점"], 0)
        self.assertEqual(sixth["interview_flow"]["asked"]["양상"], 1)

    def test_wrong_semantic_classification_is_not_committed(self):
        messages = []
        saved, _ = self.turn(messages, "어젯밤부터", extraction(
            update("시작 시점", "어젯밤부터"), update("악화·완화 요인", "어젯밤부터")), approved=["시작 시점"])
        self.assertEqual(saved["interview_flow"]["slots"]["악화·완화 요인"]["status"], "미확인")
        self.assertIn("악화·완화 요인", saved["interview_trace"]["rejected"])

    def test_missing_updates_do_not_forget_facts_and_correction_wins(self):
        messages = []
        self.turn(messages, "어제부터 아파", extraction(update("시작 시점", "어제부터")))
        saved, _ = self.turn(messages, "계속 불편해", extraction())
        self.assertEqual(saved["interview_flow"]["slots"]["시작 시점"]["quote"], "어제부터")
        saved, _ = self.turn(messages, "아니 사흘 전부터였어", extraction(update("시작 시점", "사흘 전부터", correction=True)))
        self.assertEqual(saved["interview_flow"]["slots"]["시작 시점"]["quote"], "사흘 전부터")

    def test_cannot_update_from_assistant_or_old_quote(self):
        memory = empty_memory()
        changed, rejected = apply_updates(memory, extraction(update("강도", "6점")), ["찌르는 느낌"], ["강도"])
        self.assertEqual(changed, [])
        self.assertEqual(rejected, ["강도"])

    def test_duplicate_updates_are_rejected(self):
        memory = empty_memory()
        apply_updates(memory, extraction(update("시작 시점", "어제"), update("시작 시점", "오늘")), ["어제 말고 오늘"], ["시작 시점"])
        self.assertEqual(memory["slots"]["시작 시점"]["status"], "미확인")

    def test_repeated_nonanswers_have_bounded_questions(self):
        messages, topics = [], []
        for _ in range(15):
            saved, _ = self.turn(messages, "다른 얘기할게", extraction())
            topics.append(saved["interview_flow"]["pending_topic"])
        self.assertEqual(topics[-1], "")
        for topic in QUESTIONS:
            self.assertEqual(topics.count(topic), 2)

    def test_retry_is_idempotent_and_failed_call_does_not_advance(self):
        messages = [{"role": "user", "content": "배가 아파"}]
        with patch("src.interview_flow.infer", side_effect=ModelAnswerError("연결 실패")):
            with self.assertRaises(ModelAnswerError):
                interview(messages)
        self.assertNotIn("interview_flow", messages[-1])
        with patch("src.interview_flow.infer", return_value=extraction()):
            reply = interview(messages)
        with patch("src.interview_flow.infer") as model:
            self.assertEqual(interview(messages), reply)
            model.assert_not_called()
        self.assertEqual(messages[-1]["interview_flow"]["asked"]["부위"], 1)

    def test_separate_conversations_do_not_share_memory(self):
        first, _ = self.turn([], "어제부터", extraction(update("시작 시점", "어제부터")))
        second, _ = self.turn([], "아파", extraction())
        self.assertEqual(second["interview_flow"]["slots"]["시작 시점"]["status"], "미확인")

    def test_urgent_route_does_not_continue_routine_questions(self):
        saved, _ = self.turn([], "지금 숨을 못 쉬겠어", extraction(urgent=True, urgent_quote="지금 숨을 못 쉬겠어"))
        self.assertEqual(saved["interview_flow"]["pending_topic"], "")
        self.assertIn("의료진", saved["interview_reply"])

    def test_unsupported_urgency_does_not_override_flow(self):
        saved, _ = self.turn([], "배가 아파", extraction(urgent=True, urgent_quote="숨을 못 쉬겠어"))
        self.assertFalse(saved["interview_trace"]["urgent"])

    def test_no_answer_at_severity_is_unknown_not_zero_pain(self):
        memory = empty_memory()
        memory["pending_topic"] = "강도"
        messages = [{"role": "user", "content": "배가 아파", "interview_flow": memory},
                    {"role": "assistant", "content": QUESTIONS["강도"][0]}]
        saved, calls = self.turn(messages, "없어")
        self.assertEqual(saved["interview_flow"]["slots"]["강도"]["status"], "모름")
        self.assertEqual(calls, 0)

    def test_serialized_memory_restores_pending_question(self):
        messages = []
        self.turn(messages, "배가 아파", extraction())
        restored = json.loads(json.dumps(messages, ensure_ascii=False))
        saved, calls = self.turn(restored, "모르겠어요")
        self.assertEqual(calls, 0)
        self.assertEqual(saved["interview_flow"]["slots"]["부위"]["status"], "모름")

    def test_review_failure_does_not_commit_partial_turn(self):
        messages = [{"role": "user", "content": "어제부터 아파"}]
        with patch("src.interview_flow.infer", side_effect=[extraction(update("시작 시점", "어제부터")),
                                                        ModelAnswerError("검토 응답 실패")]):
            with self.assertRaises(ModelAnswerError):
                interview(messages)
        self.assertNotIn("interview_flow", messages[-1])

    def test_live_runner_reports_missing_extraction_as_failure(self):
        from check_interview_live import run_case, SCENARIOS
        with patch("src.interview_flow.infer", return_value=extraction()), redirect_stdout(StringIO()):
            result = run_case("abdominal", SCENARIOS["abdominal"])
        self.assertFalse(result["passed"])
        self.assertTrue(any("누락" in failure for failure in result["failures"]))


if __name__ == "__main__":
    unittest.main()
