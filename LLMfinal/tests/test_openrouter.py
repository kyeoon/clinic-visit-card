import json
import unittest
from io import BytesIO
from urllib.error import HTTPError
from unittest.mock import patch

from src.analysis_backend import CardResult, CardReview, ModelAnswerError, infer
from src.openrouter_backend import openrouter_key, output_schema


class OpenRouterTests(unittest.TestCase):
    @patch("src.openrouter_backend.time.sleep")
    @patch("src.openrouter_backend.urlopen")
    def test_transient_and_persistent_503(self, api, sleep):
        def unavailable():
            return HTTPError("test", 503, "unavailable", {}, None)
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": '{"valid":true,"issues":[]}'}}]}
        api.side_effect = [unavailable(), BytesIO(json.dumps(reply).encode())]
        self.assertTrue(infer("검토", {}, CardReview).valid)
        self.assertEqual(api.call_count, 2)
        api.reset_mock()
        sleep.reset_mock()
        api.side_effect = [unavailable() for _ in range(3)]
        with self.assertRaisesRegex(ModelAnswerError, "503"):
            infer("검토", {}, CardReview)
        self.assertEqual(api.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])

    def setUp(self):
        token = openrouter_key.set("test-secret")
        self.addCleanup(openrouter_key.reset, token)

    @patch("src.openrouter_backend.urlopen")
    def test_schema_and_validation(self, api):
        def reply(text):
            return BytesIO(json.dumps({"choices": [{"finish_reason": "stop",
                "message": {"content": text}}]}).encode())
        api.return_value = reply('{"valid":true,"issues":[]}')
        self.assertTrue(infer("검토", {"question":"질문"}, CardReview).valid)
        request = api.call_args.args[0]
        self.assertNotIn("test-secret", request.full_url)
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "openrouter/free")
        self.assertNotIn("models", payload)
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/chat/completions")
        self.assertNotIn("$ref", json.dumps(output_schema(CardResult)))
        api.return_value = reply("{}")
        with self.assertRaisesRegex(ModelAnswerError, "형식"):
            infer("검토", {}, CardReview)

    @patch("src.openrouter_backend.urlopen")
    def test_no_fallback_or_key_disclosure(self, api):
        api.side_effect = HTTPError("test", 429, "test-secret", {}, None)
        with self.assertRaisesRegex(ModelAnswerError, "한도") as error:
            infer("검토", {}, CardReview)
        self.assertNotIn("test-secret", str(error.exception))
        openrouter_key.set("")
        with self.assertRaisesRegex(ModelAnswerError, "API 키"):
            infer("검토", {}, CardReview)
        api.assert_called_once()


class AutomaticFallbackTests(unittest.TestCase):
    def setUp(self):
        from src.openrouter_backend import fallback_key
        self.addCleanup(fallback_key.reset, fallback_key.set("fake-key"))
        self.addCleanup(openrouter_key.reset, openrouter_key.set(None))

    @patch("src.analysis_backend.generate")
    @patch("src.analysis_backend.urlopen")
    def test_prefer_ollama_and_keep_validation_failures_local(self, local, external):
        local.return_value = BytesIO(json.dumps({"message": {"content": '{"valid":true,"issues":[]}'}}).encode())
        self.assertTrue(infer("검토", {}, CardReview).valid)
        local.return_value = BytesIO(b'{"message":{"content":"{}"}}')
        with self.assertRaises(ModelAnswerError):
            infer("검토", {}, CardReview)
        external.assert_not_called()

    @patch("src.analysis_backend.generate")
    @patch("src.analysis_backend.urlopen")
    def test_unavailable_model_and_review_use_fallback(self, local, external):
        local.side_effect = HTTPError("test", 404, "not found", {}, None)
        external.return_value = CardReview(valid=True, issues=[])
        self.assertTrue(infer("검토", {}, CardReview).valid)
        self.assertTrue(infer("재검토", {}, CardReview).valid)
        self.assertEqual(local.call_count, 1)
        self.assertEqual(external.call_count, 2)

    @patch("src.openrouter_backend.urlopen")
    @patch("src.analysis_backend.urlopen", side_effect=ConnectionRefusedError())
    def test_connection_refused_uses_openrouter(self, local, external):
        external.return_value = BytesIO(json.dumps({"choices": [{"finish_reason": "stop",
            "message": {"content": '{"valid":true,"issues":[]}'}}]}).encode())
        self.assertTrue(infer("검토", {}, CardReview).valid)
        self.assertEqual(external.call_args.args[0].get_header("Authorization"), "Bearer fake-key")
