"""Explicit HTTP providers. Construction never calls the network or reads an API key.

OpenAI uses Responses + Structured Outputs; DeepSeek/LM Studio use Chat
Completions. FixtureProvider is synthetic integration data, never an LLM claim.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request


class ProviderError(RuntimeError):
    """Sanitized provider failure; never retry transport failures automatically."""
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code if type(status_code) is int else None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Do not forward credentials outside the configured endpoint.


class OpenAICompatibleProvider:
    def __init__(self, config):
        self.config = dict(config)
        self.name = self.config.get("provider", "openai")
        defaults = {"openai": "https://api.openai.com/v1", "deepseek": "https://api.deepseek.com/v1",
                    "lmstudio": "http://127.0.0.1:1234/v1"}
        if self.name not in defaults:
            raise ValueError("Unknown HTTP provider")
        if any(k in self.config for k in ("api_key", "key", "authorization", "headers", "extra_body")):
            raise ValueError("Credentials must use the environment; arbitrary request overrides are disabled")
        self.base_url = self.config.get("base_url", defaults[self.name]).rstrip("/")
        p = urllib.parse.urlsplit(self.base_url)
        if p.username or p.password or p.query or p.fragment or p.path not in ("", "/v1"):
            raise ValueError("Endpoint must have no credentials/query/fragment and use /v1")
        expected = {"openai": {"api.openai.com"}, "deepseek": {"api.deepseek.com"},
                    "lmstudio": {"localhost", "127.0.0.1", "::1"}}[self.name]
        if p.hostname not in expected:
            raise ValueError("Endpoint host is not on the provider allowlist")
        if self.name != "lmstudio" and (p.scheme != "https" or p.port not in (None, 443)):
            raise ValueError("Cloud endpoint requires HTTPS on the standard port")
        if self.name == "lmstudio" and p.scheme not in ("http", "https"):
            raise ValueError("Loopback endpoint requires HTTP(S)")
        self.base_url = urllib.parse.urlunsplit((p.scheme, p.netloc, "/v1", "", ""))
        self.model = self.config.get("model", "gpt-6-luna" if self.name == "openai" else None)
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Explicit model identifier required")
        self.output_limit = self.config.get("max_output_tokens", 512)
        if type(self.output_limit) is not int or self.output_limit <= 0:
            raise ValueError("max_output_tokens must be a positive integer")

    def complete(self, messages, schema):
        c = self.config
        if not c.get("allow_generate", False) or c.get("cache_only", True):
            raise ProviderError("Generation is disabled")
        if self.name != "lmstudio" and not c.get("allow_cloud", False):
            raise ProviderError("Cloud calls require explicit allow_cloud")
        if self.name == "openai":
            payload = {"model": self.model, "input": messages, "store": False,
                       "reasoning": {"effort": c.get("reasoning_effort", "low")},
                       "max_output_tokens": self.output_limit,
                       "text": {"format": {"type": "json_schema", "name": "activeb_result",
                                           "strict": True, "schema": schema}}}
            route = "/responses"
        else:
            payload = {"model": self.model, "messages": messages, "max_tokens": self.output_limit,
                       "stream": False}
            # No unsupported random sampling parameters or API seed are added.
            payload["response_format"] = ({"type": "json_object"} if self.name == "deepseek" else
                {"type": "json_schema", "json_schema": {"name": "activeb_result", "strict": True, "schema": schema}})
            route = "/chat/completions"
        key_env = c.get("api_key_env", {"openai": "OPENAI_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
                                       "lmstudio": "LMSTUDIO_API_KEY"}[self.name])
        key = os.environ.get(key_env)
        if self.name != "lmstudio" and not key:
            raise ProviderError("Required API key environment variable is unset")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(self.base_url + route,
            json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"), headers)
        handlers = [_NoRedirect()]
        if self.name == "lmstudio":
            handlers.append(urllib.request.ProxyHandler({}))
        started = time.perf_counter()
        try:
            with urllib.request.build_opener(*handlers).open(request, timeout=c.get("timeout_seconds", 120)) as response:
                envelope = json.load(response)
        except urllib.error.HTTPError as exc:
            raise ProviderError(f"Provider HTTP error {exc.code}; no automatic retry", status_code=exc.code) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise ProviderError("Provider transport failure; no automatic retry") from None
        except (ValueError, UnicodeDecodeError):
            raise ProviderError("Malformed provider JSON envelope") from None
        try:
            usage = envelope["usage"]
            if self.name == "openai":
                texts, refusal = [], False
                for item in envelope.get("output", []):
                    if item.get("type") == "message":
                        for block in item.get("content", []):
                            if block.get("type") == "output_text":
                                texts.append(block["text"])
                            elif block.get("type") == "refusal":
                                refusal = True
                raw = "".join(texts)
                status = envelope.get("status")
                finish = "refusal" if refusal else "stop" if status == "completed" else str(status or "unknown")
                prompt, completion = usage["input_tokens"], usage["output_tokens"]
            else:
                choice = envelope["choices"][0]
                raw = choice["message"].get("content") or ""
                finish = choice.get("finish_reason")
                prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
            total = usage["total_tokens"]
            if any(type(n) is not int or n < 0 for n in (prompt, completion, total)) or total < prompt + completion:
                raise ValueError("Invalid usage")
            if not isinstance(raw, str):
                raise ValueError("Invalid content")
            return {"raw": raw, "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                                          "total_tokens": total},
                    "seconds": time.perf_counter() - started, "finish_reason": finish,
                    "server_model": envelope.get("model", self.model)}
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            raise ProviderError("Invalid provider completion/usage envelope; no automatic retry") from None


class FixtureProvider:
    """Deterministic NON-LLM fixture. Only player decisions, not a fake cloud planner.

    Based on supplied persona and public difficulty offers; planner branch sorts
    supplied acquisition scores without LLM reasoning. Token counts are fixture
    estimates. Never use these outputs as evidence of real model or human quality.
    """
    name = "fixture"

    def __init__(self, config=None):
        self.config = dict(config or {})
        self.requests = []

    def complete(self, messages, schema):
        self.requests.append(messages)
        try:
            payload = json.loads(messages[1]["content"])
            if "candidate_blocks" in payload and "choose_count" in payload:
                candidates = sorted(payload["candidate_blocks"], key=lambda x: (-float(x["score"]), x["block_id"]))
                count = payload["choose_count"]
                if type(count) is not int or not 0 <= count <= len(candidates):
                    raise ValueError("Invalid fixture planner count")
                ids = list(dict.fromkeys(x["block_id"] for x in candidates))[:count]
                value = {"selected_blocks": ids, "rationale": "Non-LLM planner fixture for integration only"}
                return self._response(messages, value)
            role, persona = payload["role"], payload["persona"]
            choices = payload["legal_choices"]
            evidence = [x["id"] for x in payload["evidence"]]
        except (KeyError, ValueError, TypeError):
            raise ProviderError("FixtureProvider expects an explicit player or planner fixture payload") from None
        interest = float(persona.get("interest", 0.5))
        social = float(persona.get("social_preference", 0.5))
        tolerance = float(persona.get("coordination_tolerance", 0.5))
        joint = payload["action"] in ("linked", "invite_u", "invite_v")
        difficulty = persona.get("preferred_difficulty", "normal")
        if difficulty not in choices["difficulties"]:
            difficulty = choices["difficulties"][0]
        play_role = persona.get("role_preference", "flexible")
        if play_role not in choices["roles"]:
            play_role = choices["roles"][0]
        others = [x for x in payload["public_responses"] if x["role"] != role]
        mismatch = any(x["difficulty"] != difficulty for x in others)
        if interest < 0.25 or (joint and social < 0.2):
            decision, reason = "reject", "Fixture: supplied interest or social preference is low."
        elif payload["round"] == 1 and joint and ((mismatch and tolerance < 0.65) or
                (difficulty == "easy" and tolerance < 0.45)):
            decision, reason = "counteroffer", "Fixture: propose the persona's preferred difficulty."
        elif mismatch and tolerance < 0.3:
            decision, reason = "reject", "Fixture: incompatible difficulty and low coordination tolerance."
        else:
            decision, reason = "accept", "Fixture: supplied preferences support this proposal."
            if others and tolerance >= 0.3:
                difficulty = others[-1]["difficulty"]
        value = {"role": role, "decision": decision, "difficulty": difficulty,
                 "role_choice": play_role, "preference_satisfaction": max(0., min(1., interest)),
                 "reason": reason, "evidence": evidence[:2]}
        return self._response(messages, value)

    @staticmethod
    def _response(messages, value):
        raw = json.dumps(value, ensure_ascii=False)
        prompt = max(1, len(json.dumps(messages)) // 4)
        completion = max(1, len(raw) // 4)
        return {"raw": raw, "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                                       "total_tokens": prompt + completion}, "seconds": 0.,
                "finish_reason": "stop", "server_model": "fixture-v1",
                "label_source": "deterministic_non_llm_fixture", "usage_is_estimate": True}
