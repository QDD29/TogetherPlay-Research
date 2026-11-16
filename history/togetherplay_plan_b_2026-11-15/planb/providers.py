"""Small explicit OpenAI-compatible HTTP adapters; no implicit cloud fallback."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request


class ProviderError(RuntimeError):
    """A transport, HTTP, configuration, or provider-envelope failure (not a label)."""


class OpenAICompatibleProvider:
    def __init__(self, config):
        self.config = dict(config)
        self.name = config.get("provider", "lmstudio")
        defaults = {"lmstudio": "http://127.0.0.1:1234/v1",
                    "openai": "https://api.openai.com/v1",
                    "deepseek": "https://api.deepseek.com/v1"}
        if self.name not in defaults:
            raise ValueError("provider must be lmstudio, openai or deepseek")
        self.base_url = config.get("base_url", defaults[self.name]).rstrip("/")
        parsed = urllib.parse.urlsplit(self.base_url)
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, query or fragment")
        if parsed.scheme not in ("http", "https"):
            raise ValueError("base_url must use http(s)")
        if self.name == "lmstudio" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("lmstudio adapter requires a loopback address")
        if self.name != "lmstudio" and parsed.scheme != "https":
            raise ValueError("cloud adapter requires HTTPS")
        self.response_format = config.get("response_format", "json_object" if self.name == "deepseek" else "json_schema")
        if self.response_format not in ("json_schema", "json_object"):
            raise ValueError("response_format must be json_schema or json_object")

    def complete(self, messages, schema):
        c = self.config
        if self.name != "lmstudio" and not c.get("allow_cloud", False):
            raise ProviderError("Cloud calls disabled; explicitly enable allow_cloud to use this adapter")
        payload = {"model": c["model"], "messages": messages, "temperature": 0,
                   "top_p": 1, "max_tokens": c.get("max_tokens", 256), "stream": False}
        if c.get("supports_seed", self.name != "deepseek"):
            payload["seed"] = 17
        if self.response_format == "json_schema":
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "player_decision", "strict": True, "schema": schema}}
        else:
            payload["response_format"] = {"type": "json_object"}
        extra = c.get("extra_body", {})
        protected = set(payload) | {"seed", "response_format", "n"}
        if protected.intersection(extra):
            raise ValueError("extra_body cannot override fixed generation parameters")
        payload.update(extra)
        headers = {"Content-Type": "application/json"}
        key_name = c.get("api_key_env", {"openai": "OPENAI_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}.get(self.name, "LMSTUDIO_API_KEY"))
        key = os.environ.get(key_name)
        if self.name != "lmstudio" and not key:
            raise ProviderError("Required API key environment variable is unset")
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(self.base_url + "/chat/completions",
                                         json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers)
        started = time.perf_counter()
        try:
            # Prevent local requests from accidentally using a configured corporate proxy.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if self.name == "lmstudio" else urllib.request.build_opener()
            with opener.open(request, timeout=c.get("timeout_seconds", 120)) as response:
                envelope = json.load(response)
        except urllib.error.HTTPError as exc:
            # Do not log response body, URL, authorization headers, or exception repr.
            raise ProviderError(f"Provider HTTP error {exc.code}; no automatic retry") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"Provider transport failure ({type(exc).__name__}); no automatic retry") from None
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ProviderError("Provider returned a malformed JSON envelope") from None
        try:
            choice = envelope["choices"][0]
            content = choice["message"].get("content")
            if not isinstance(content, str):
                # A refusal/empty response is a recorded invalid response, not invented content.
                content = ""
            usage = envelope.get("usage") or {}
            return {"raw": content, "usage": {k: int(usage.get(k, 0) or 0) for k in
                    ("prompt_tokens", "completion_tokens", "total_tokens")},
                    "seconds": time.perf_counter() - started,
                    "finish_reason": choice.get("finish_reason"),
                    "server_model": envelope.get("model"),
                    "system_fingerprint": envelope.get("system_fingerprint")}
        except (KeyError, IndexError, TypeError, ValueError):
            raise ProviderError("Provider returned an invalid completion envelope") from None
