import io
import json
import os
import unittest
import urllib.error
from unittest.mock import patch

from activeb.providers import OpenAICompatibleProvider, ProviderError, FixtureProvider


class FakeOpener:
    def __init__(self, envelope=None, error=None):
        self.envelope, self.error, self.request = envelope, error, None

    def open(self, request, timeout=None):
        self.request = request
        if self.error:
            raise self.error
        return io.BytesIO(json.dumps(self.envelope).encode())


class ProviderTests(unittest.TestCase):
    def config(self, **updates):
        return {"provider": "openai", "model": "gpt-6-luna", "allow_generate": True,
                "allow_cloud": True, "cache_only": False, "max_output_tokens": 512, **updates}

    def test_responses_payload_and_usage(self):
        env = {"model": "gpt-6-luna", "status": "completed", "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": '{"x":1}'}]}],
            "usage": {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30}}
        opener = FakeOpener(env)
        schema = {"type": "object", "properties": {"x": {"type": "integer"}},
                  "required": ["x"], "additionalProperties": False}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "secret-not-logged"}), patch(
                "urllib.request.build_opener", return_value=opener):
            answer = OpenAICompatibleProvider(self.config()).complete([{"role": "user", "content": "JSON"}], schema)
        body = json.loads(opener.request.data)
        self.assertEqual(opener.request.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(body["reasoning"], {"effort": "low"})
        self.assertEqual(body["text"]["format"]["schema"], schema)
        self.assertTrue(body["text"]["format"]["strict"])
        self.assertFalse(body["store"])
        self.assertEqual(body["max_output_tokens"], 512)
        self.assertFalse({"seed", "temperature", "top_p", "messages"} & body.keys())
        self.assertEqual(answer["usage"]["total_tokens"], 30)
        self.assertNotIn("secret-not-logged", json.dumps(answer))

    def test_endpoint_allowlist_and_no_credentials(self):
        for url in ("https://evil.test/v1", "https://api.openai.com.evil.test/v1", "http://api.openai.com/v1",
                    "https://token@api.openai.com/v1", "https://api.openai.com/v1?key=abc", "https://api.openai.com:444/v1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                OpenAICompatibleProvider(self.config(base_url=url))
        with self.assertRaises(ValueError):
            OpenAICompatibleProvider(self.config(api_key="secret"))

    def test_generation_cloud_and_key_gates_make_no_http(self):
        with patch("urllib.request.build_opener") as mocked, patch.dict(os.environ, {}, clear=True):
            for kwargs in ({"allow_generate": False}, {"cache_only": True}, {"allow_cloud": False}, {}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ProviderError):
                    OpenAICompatibleProvider(self.config(**kwargs)).complete([], {})
            mocked.assert_not_called()

    def test_http_errors_do_not_expose_key_or_provider_body(self):
        error = urllib.error.HTTPError("https://api.openai.com/v1/responses", 401, "secret-key", {}, None)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "secret-key"}), patch(
                "urllib.request.build_opener", return_value=FakeOpener(error=error)):
            with self.assertRaises(ProviderError) as cm:
                OpenAICompatibleProvider(self.config()).complete([], {})
        self.assertNotIn("secret-key", str(cm.exception))
        self.assertIn("401", str(cm.exception))

    def test_incomplete_and_missing_usage_not_fabricated(self):
        envelope = {"status": "incomplete", "output": [], "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test"}), patch(
                "urllib.request.build_opener", return_value=FakeOpener(envelope)):
            out = OpenAICompatibleProvider(self.config()).complete([], {})
            self.assertEqual(out["finish_reason"], "incomplete")
            self.assertEqual(out["raw"], "")
        del envelope["usage"]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test"}), patch(
                "urllib.request.build_opener", return_value=FakeOpener(envelope)), self.assertRaises(ProviderError):
            OpenAICompatibleProvider(self.config()).complete([], {})

    def test_deepseek_chat_adapter(self):
        env = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}}
        opener = FakeOpener(env)
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test"}), patch("urllib.request.build_opener", return_value=opener):
            OpenAICompatibleProvider(self.config(provider="deepseek", model="deepseek-chat")).complete([], {})
        payload = json.loads(opener.request.data)
        self.assertTrue(opener.request.full_url.endswith("/chat/completions"))
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertNotIn("seed", payload)


if __name__ == "__main__":
    unittest.main()
