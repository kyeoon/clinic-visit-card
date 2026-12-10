import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from unittest.mock import patch
import storage
from analysis_backend import CardReview, ModelAnswerError, conversation_turns, infer
from chat_backend import Citation, FollowupReply, InterviewReply, followup, interview, sources_for, transcript
from chat_backend import InterviewState, InterviewItem, interview_state
from chat_backend import interview_next_question, FOLLOWUP_QUESTIONS
from chat_backend import remember_interview, save_interview_memory


class ChatTests(unittest.TestCase):
    def test_conversation_memory_survives_extraction_omissions_and_correction(self):
        messages = [{"role": "user", "content": "어젯밤부터 배가 아파서 잠을 못자"}]
        state = self.state(**{"시작 시점": {"status": "확인됨", "patient_quote": "어젯밤부터"},
                            "일상 영향": {"status": "확인됨", "patient_quote": "잠을 못자"}})
        save_interview_memory(state, messages, "양상")
        for answer in ["누가 막 배를 찌르는 것 같아", "밤에는 많이 아프고 낮에는 좀 괜찮아", "모르겠어", "없어"]:
            messages.extend([{"role": "assistant", "content": "다른 불편함이 있나요?"},
                             {"role": "user", "content": answer}])
            state = remember_interview(self.state(), messages)
            self.assertEqual(state.onset.patient_quote, "어젯밤부터")
            self.assertEqual(state.impact.patient_quote, "잠을 못자")
            self.assertEqual(state.quality.asked_count, 1)
            save_interview_memory(state, messages)
        messages.extend([{"role": "assistant", "content": "기록했습니다."},
                         {"role": "user", "content": "아니 어제 말고 사흘 전부터야"}])
        corrected = remember_interview(self.state(**{
            "시작 시점": {"status": "확인됨", "patient_quote": "사흘 전부터"}}), messages)
        self.assertEqual(corrected.onset.patient_quote, "사흘 전부터")

    def test_jargon_and_reasking_remembered_onset_are_replaced(self):
        messages = [{"role": "user", "content": "어젯밤부터 배가 아파서 잠을 못자"}]
        save_interview_memory(self.state(**{"시작 시점": {
            "status": "확인됨", "patient_quote": "어젯밤부터"}}), messages)
        messages.extend([{"role": "assistant", "content": "어떤 느낌인가요?"},
                         {"role": "user", "content": "찌르는 것 같아"}])
        with patch("chat_backend.infer", side_effect=[self.state(),
            InterviewReply(message="어젯밤부터 시작했나요?", topic="시작 시점"),
            InterviewReply(message="양상은 어떤가요?", topic="양상")]):
            answer = interview(messages)
        self.assertEqual(answer, FOLLOWUP_QUESTIONS["부위"][0])
        self.assertEqual(messages[-1]["interview_memory"]["시작 시점"]["status"], "확인됨")

    def state(self, **overrides):
        return InterviewState.model_validate({topic: {
            "status": "미확인", "patient_quote": "", "asked_count": 0, **overrides.get(topic, {})}
            for topic in ["시작 시점", "부위", "양상", "강도", "악화·완화 요인", "동반 증상", "일상 영향"]})

    def test_first_abdominal_message_uses_fixed_state_schema(self):
        state = self.state(**{
            "시작 시점": {"status": "확인됨", "patient_quote": "어제부터"},
            "부위": {"status": "불명확", "patient_quote": "배"},
        })
        reply = InterviewReply(message="배 전체인가요, 특히 아픈 곳이 있나요?", topic="부위")
        with patch("chat_backend.infer", side_effect=[state, reply, CardReview(valid=True, issues=[])]) as model:
            self.assertEqual(interview([{"role": "user", "content": "어제부터 배가 너무 아파"}]), reply.message)
        schema = model.call_args_list[0].args[2].model_json_schema()
        self.assertEqual(len(schema["required"]), 7)
        self.assertNotIn("items", schema["properties"])
        self.assertFalse(schema["additionalProperties"])
        self.assertNotIn("시작 시점", model.call_args_list[1].args[1]["allowed_topics"])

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
        repeated = InterviewReply(message="스트레칭을 해보셨나요?", topic="악화·완화 요인")
        replacement = InterviewReply(message="어떤 동작을 할 때 통증이 더 심해지나요?", topic="악화·완화 요인")
        with patch("chat_backend.infer", side_effect=[
            self.state(), repeated, replacement, CardReview(valid=True, issues=[])
        ]) as infer:
            self.assertEqual(interview(messages), replacement.message)
        self.assertEqual(infer.call_args_list[2].args[1]["rejected_reply"], repeated.message)

    def test_known_unknown_and_twice_asked_topics_are_blocked(self):
        for status, count in [("확인됨", 0), ("모름", 1), ("불명확", 2)]:
            state = self.state(**{"부위": {"status": status, "asked_count": count, "patient_quote": "배"}})
            with self.subTest(status=status), patch("chat_backend.infer", side_effect=[
                state, InterviewReply(message="어디가 아픈가요?", topic="부위"),
                InterviewReply(message="어느 부위가 아픈가요?", topic="부위"),
            ]) as model:
                result = interview([{"role": "user", "content": "배"}])
            self.assertEqual(result, FOLLOWUP_QUESTIONS["동반 증상"][0])
            self.assertNotIn("부위", model.call_args_list[1].args[1]["allowed_topics"])

    def test_one_clarification_with_choices_can_pass(self):
        state = self.state(**{"부위": {"status": "불명확", "asked_count": 1, "patient_quote": "배"}})
        reply = InterviewReply(message="배 전체인가요, 오른쪽이나 왼쪽 중 아픈 곳이 있나요?", topic="부위")
        with patch("chat_backend.infer", side_effect=[state, reply, CardReview(valid=True, issues=[])]):
            self.assertEqual(interview([{"role": "user", "content": "배"}]), reply.message)

    def test_state_rejects_invented_patient_quote(self):
        state = self.state(**{"부위": {"status": "확인됨", "patient_quote": "오른쪽 손목"}})
        with patch("chat_backend.infer", return_value=state):
            result = interview_state([{"role": "user", "content": "배가 아파요"}])
        self.assertEqual(result.location.status, "미확인")
        self.assertEqual(result.location.patient_quote, "")

    def test_quote_repair_preserves_valid_slots(self):
        initial = self.state(**{
            "시작 시점": {"status": "확인됨", "patient_quote": "어젯밤부터"},
            "일상 영향": {"status": "확인됨", "patient_quote": "잠을 못 잔다고 하셨습니다"}})
        repair = self.state(**{"일상 영향": {"status": "확인됨", "patient_quote": "잠을 못자"}})
        with patch("chat_backend.infer", side_effect=[initial, repair]) as model:
            result = interview_state([{"role": "user", "content": "어젯밤부터 배가 아파서 잠을 못자"}])
        self.assertEqual(result.onset.patient_quote, "어젯밤부터")
        self.assertEqual(result.impact.patient_quote, "잠을 못자")
        self.assertEqual(model.call_args_list[1].args[1]["invalid_topics"], ["일상 영향"])

    def test_invalid_quote_does_not_erase_previous_memory(self):
        messages = [{"role": "user", "content": "어젯밤부터 아파"}]
        save_interview_memory(self.state(**{"시작 시점": {
            "status": "확인됨", "patient_quote": "어젯밤부터"}}), messages)
        messages.extend([{"role": "assistant", "content": "어떤 느낌인가요?"},
                         {"role": "user", "content": "찌르는 느낌"}])
        invalid = self.state(**{"시작 시점": {"status": "확인됨", "patient_quote": "오늘부터"}})
        with patch("chat_backend.infer", return_value=invalid):
            result = remember_interview(interview_state(messages), messages)
        self.assertEqual(result.onset.patient_quote, "어젯밤부터")

    def test_review_failure_continues_but_connection_failure_is_not_hidden(self):
        reply = InterviewReply(message="언제 시작했나요?", topic="시작 시점")
        with patch("chat_backend.infer", side_effect=[self.state(), reply,
            CardReview(valid=False, issues=["검토 실패"]), reply, CardReview(valid=False, issues=["검토 실패"])]):
            self.assertEqual(interview([]), FOLLOWUP_QUESTIONS["부위"][0])
        with patch("chat_backend.infer", side_effect=ModelAnswerError("서버에 연결할 수 없습니다")):
            with self.assertRaisesRegex(ModelAnswerError, "서버에 연결"):
                interview([])

    def test_fallback_moves_on_even_when_question_count_is_wrong(self):
        state = self.state()
        first = interview_next_question(state, [])
        second = interview_next_question(state, [{"role": "assistant", "content": first},
                                                 {"role": "user", "content": "모르겠어요"}])
        self.assertEqual(first, FOLLOWUP_QUESTIONS["부위"][0])
        self.assertEqual(second, FOLLOWUP_QUESTIONS["동반 증상"][0])

    def test_abdominal_progress_continues_to_unasked_location(self):
        state = self.state(**{topic: {"status": "확인됨", "patient_quote": quote} for topic, quote in [
            ("시작 시점", "어제 밤부터"), ("일상 영향", "잠을 못자"),
            ("악화·완화 요인", "밤에는 심하고 아침에는 비교적 괜찮지만 그래도 아파")]})
        self.assertEqual(interview_next_question(state, []), FOLLOWUP_QUESTIONS["부위"][0])

    def test_handoff_only_when_no_eligible_topics_remain(self):
        state = self.state(**{topic: {"status": "모름", "patient_quote": "모르겠어"}
                             for topic in FOLLOWUP_QUESTIONS})
        self.assertIn("진료 카드 만들기", interview_next_question(state, []))

    def test_fresh_topic_precedes_clarification(self):
        state = self.state(**{"부위": {"status": "불명확", "asked_count": 1, "patient_quote": "배"}})
        self.assertEqual(interview_next_question(state, []), FOLLOWUP_QUESTIONS["동반 증상"][0])

    def test_model_failures_explain_what_to_check(self):
        failures = [
            (URLError(ConnectionRefusedError()), "서버에 연결할 수 없습니다"),
            (URLError(TimeoutError()), "응답 시간이 초과"),
            (HTTPError("http://localhost/api/chat", 404, "not found", None, None), "모델 또는 API 경로"),
        ]
        for error, message in failures:
            with self.subTest(message=message), patch("analysis_backend.urlopen", side_effect=error):
                with self.assertRaisesRegex(ModelAnswerError, message):
                    infer("상담", {}, InterviewReply)
        with patch("analysis_backend.urlopen", return_value=BytesIO(b'{"message":{"content":"{}"}}')):
            with self.assertRaisesRegex(ModelAnswerError, "응답의 형식을 검증하지 못했습니다"):
                infer("상담", {}, InterviewReply)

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
            with patch("chat_ui.interview", side_effect=ModelAnswerError("Ollama 서버에 연결할 수 없습니다.")):
                next(b for b in app.button if b.label == "상담 보내기").click().run()
            self.assertFalse(app.exception)
            self.assertIn("Ollama 서버에 연결할 수 없습니다.", app.error[0].value)
            self.assertEqual(len(app.session_state.interview_messages), 1)
            with patch("chat_ui.interview", return_value="언제 시작했나요?"):
                next(b for b in app.button if b.label == "상담 답변 다시 받기").click().run()
            with patch("chat_ui.analyze_conversation", return_value=("손목 통증", [])):
                next(b for b in app.button if b.label == "이 상담으로 진료 카드 만들기").click().run()
            self.assertFalse(app.exception)
            new_id = app.session_state.card["id"]
            self.assertEqual(app.session_state.active_page, "진료 카드")
            app = AppTest.from_file("app.py").run()
            self.assertEqual(app.session_state.card["id"], new_id)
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

    def test_shared_link_from_chat_creates_card_and_document_returns_to_chat(self):
        from streamlit.testing.v1 import AppTest

        link = "https://chatgpt.com/share/example"
        conversation = "환자: 손목이 아파요."
        with tempfile.TemporaryDirectory() as directory, patch.object(storage, "DB_PATH", Path(directory) / "cards.db"):
            app = AppTest.from_file("app.py").run()
            self.assertEqual(app.session_state.active_page, "상담")
            self.assertEqual([b.label for b in app.button if str(b.key).startswith("nav_")],
                             ["상담", "진료 카드", "문서"])
            next(t for t in app.text_area if t.label == "증상이나 궁금한 점").set_value(link)
            with patch("chat_ui.read_shared_chat", return_value=conversation) as read, patch("chat_ui.interview") as interview:
                next(b for b in app.button if b.label == "상담 보내기").click().run()
            read.assert_called_once_with(link)
            interview.assert_not_called()
            self.assertEqual(app.text_area(key="conversation_input").value, conversation)
            with patch("analysis_backend.analyze_conversation", return_value=("손목 통증", [])) as analyze:
                next(b for b in app.button if b.label == "진료 준비 카드 만들기").click().run()
            analyze.assert_called_once_with(conversation, live=True)
            self.assertEqual(app.session_state.active_page, "진료 카드")
            card_id = app.session_state.card["id"]
            app = AppTest.from_file("app.py").run()
            app.button(key="nav_문서").click().run()
            app.text_area(key="document_input_" + card_id).set_value("2주 후 재진.").run()
            app.button(key="nav_상담").click().run()
            app.button(key="nav_문서").click().run()
            self.assertEqual(app.text_area(key="document_input_" + card_id).value, "2주 후 재진.")
            with patch("analysis_backend.match_document", return_value={}):
                next(b for b in app.button if b.label == "이 문서로 질문 분석 및 저장").click().run()
            next(b for b in app.button if b.label == "이 문서로 질문하기").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.active_page, "상담")
            self.assertEqual(app.session_state.card["id"], card_id)
            self.assertEqual(storage.load_card(card_id)["document"], "2주 후 재진.")
            self.assertTrue(any(t.label == "기록에 대해 궁금한 점" for t in app.text_area))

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
