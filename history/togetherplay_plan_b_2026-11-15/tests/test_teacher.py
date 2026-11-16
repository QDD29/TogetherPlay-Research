import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from contextlib import closing

from planb.providers import OpenAICompatibleProvider, ProviderError
from planb.teacher import (CachedTeacher, CacheCorruptionError, CacheMissError,
                           UncertainCallError, decision_schema, parse_decision, SchemaError)


def answer(decision="accept", slot=0):
    return json.dumps({"decision": decision, "slot": slot, "difficulty": "easy",
                       "role_choice": "flexible", "preference_satisfaction": 0.7,
                       "reason": "I prefer this time."})


class MockProvider:
    def __init__(self, outputs=None):
        self.outputs = outputs or [answer()]
        self.requests = []

    def complete(self, messages, schema):
        self.requests.append(copy.deepcopy(messages))
        raw = self.outputs[min(len(self.requests) - 1, len(self.outputs) - 1)]
        if isinstance(raw, Exception):
            raise raw
        return {"raw": raw, "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                "seconds": 0.25, "finish_reason": "stop", "server_model": "mock", "system_fingerprint": None}


class TeacherTests(unittest.TestCase):
    def setUp(self):
        temp_root = Path(__file__).resolve().parents[1] / "tmp"
        temp_root.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temp_root)
        self.addCleanup(self.temp.cleanup)
        self.config = {"model": "mock-v1", "weights_sha256": "unit-test-weights", "cache_only": False}
        self.context = {"context_id": "ctx1", "personas": {"u": {"interest": 0.8, "availability": [0]},
                                                                     "v": {"interest": 0.7, "availability": [0]}},
                        "pre_memory": {"u": {"summary": "private-u"}, "v": {"summary": "private-v"}},
                        "game": {"id": 7}, "rules": {"slots": [0, 1, 2]}}

    def teacher(self, mock=None, **updates):
        return CachedTeacher({**self.config, **updates}, self.temp.name, provider=mock or MockProvider())

    def test_replay_exact_with_zero_calls_and_frozen_input(self):
        original = copy.deepcopy(self.context)
        first = self.teacher().simulate(self.context, "linked")
        mock = MockProvider([RuntimeError("must not call")])
        replay = self.teacher(mock, cache_only=True)
        self.assertEqual(first, replay.simulate(self.context, "linked"))
        self.assertEqual(replay.calls, 0)
        self.assertEqual(replay.metrics["action_cache_hits"], 1)
        self.assertEqual(original, self.context)

    def test_inviter_first_and_rejection_prevents_contact(self):
        mock = MockProvider([answer("reject")])
        trace = self.teacher(mock).simulate(self.context, "invite_v")
        self.assertEqual([r["role"] for r in trace["rounds"]], ["v"])
        self.assertEqual([r["role"] for r in trace["final_decisions"]], ["v"])
        self.assertEqual(trace["calls"], 1)

    def test_invitation_order_two_round_limit(self):
        trace = self.teacher(MockProvider([answer("counteroffer")])).simulate(self.context, "invite_v")
        self.assertEqual([r["role"] for r in trace["rounds"]], ["v", "u", "v", "u"])
        self.assertEqual(len(trace["rounds"]), 4)
        self.assertTrue(all(d["decision"] == "counteroffer" for d in trace["final_decisions"]))

    def test_independent_hides_other_response_and_private_memory(self):
        mock = MockProvider()
        self.teacher(mock).simulate(self.context, "independent")
        for role, messages in zip(("u", "v"), mock.requests):
            payload = json.loads(messages[1]["content"].removesuffix("\n/no_think"))
            self.assertEqual(payload["role"], role)
            self.assertEqual(payload["public_responses"], [])
            self.assertEqual(payload["private_memory"]["summary"], "private-" + role)

    def test_schema_failure_is_frozen_invalid_no_fabricated_labels(self):
        mock = MockProvider(["not JSON"])
        teacher = self.teacher(mock)
        trace = teacher.simulate(self.context, "personal")
        self.assertEqual(trace["status"], "invalid")
        self.assertEqual(trace["final_decisions"], [])
        self.assertEqual(trace["calls"], 2)
        self.assertEqual(trace["rounds"][0]["attempts"][0]["raw"], "not JSON")
        self.assertEqual(trace, self.teacher(cache_only=True).simulate(self.context, "personal"))

    def test_schema_repair_logged_and_bounded(self):
        trace = self.teacher(MockProvider(["{}", answer()])).simulate(self.context, "personal")
        self.assertEqual(trace["status"], "valid")
        self.assertEqual(trace["calls"], 2)
        self.assertIn("validation_error", trace["rounds"][0]["attempts"][0])

    def test_corruption_fails_closed(self):
        teacher = self.teacher()
        trace = teacher.simulate(self.context, "personal")
        with closing(sqlite3.connect(teacher.cache.path)) as db, db:
            db.execute("UPDATE entries SET payload='{}' WHERE kind='action' AND key=?", (trace["cache_key"],))
        with self.assertRaises(CacheCorruptionError):
            teacher.simulate(self.context, "personal")
        self.assertEqual(teacher.calls, 1)

    def test_model_change_makes_distinct_cache(self):
        a = self.teacher().simulate(self.context, "personal")
        teacher = self.teacher(model="mock-v2")
        b = teacher.simulate(self.context, "personal")
        self.assertNotEqual(a["cache_key"], b["cache_key"])
        self.assertEqual(teacher.calls, 1)

    def test_snapshot_and_environment_version_change_keys(self):
        a = self.teacher().simulate(self.context, "personal")
        self.context["personas"]["u"]["interest"] = 0.1
        b = self.teacher().simulate(self.context, "personal")
        c = self.teacher(environment_version="v-next").simulate(self.context, "personal")
        self.assertEqual(len({a["cache_key"], b["cache_key"], c["cache_key"]}), 3)

    def test_missing_cache_does_not_call(self):
        teacher = self.teacher(cache_only=True)
        with self.assertRaises(CacheMissError):
            teacher.simulate(self.context, "personal")
        self.assertEqual(teacher.calls, 0)

    def test_none_no_role_calls(self):
        trace = self.teacher(cache_only=True).simulate(self.context, "none")
        self.assertEqual(trace["final_decisions"], [])
        self.assertEqual(trace["calls"], 0)

    def test_completed_calls_resume_when_action_write_missing(self):
        teacher = self.teacher()
        trace = teacher.simulate(self.context, "linked")
        with closing(sqlite3.connect(teacher.cache.path)) as db, db:
            db.execute("DELETE FROM entries WHERE kind='action'")
        replay = self.teacher(cache_only=True)
        self.assertEqual(trace, replay.simulate(self.context, "linked"))
        self.assertEqual(replay.calls, 0)
        self.assertEqual(replay.metrics["call_cache_hits"], 2)

    def test_uncertain_call_cannot_resample(self):
        teacher = self.teacher()
        trace = teacher.simulate(self.context, "personal")
        key = trace["rounds"][0]["attempts"][0]["call_key"]
        with closing(sqlite3.connect(teacher.cache.path)) as db, db:
            db.execute("DELETE FROM entries WHERE kind='action'")
            db.execute("UPDATE entries SET status='started',payload=NULL,checksum=NULL WHERE kind='call' AND key=?", (key,))
        with self.assertRaises(UncertainCallError):
            self.teacher().simulate(self.context, "personal")

    def test_network_failure_not_schema_failure_or_auto_retry(self):
        mock = MockProvider([ProviderError("Provider transport failure")])
        with self.assertRaises(ProviderError):
            self.teacher(mock).simulate(self.context, "personal")
        with self.assertRaises(ProviderError):
            self.teacher(mock).simulate(self.context, "personal")
        self.assertEqual(len(mock.requests), 1)

    def test_extra_keys_and_boolean_scores_invalid(self):
        schema = decision_schema(self.context)
        for replacement in ({"state": 4}, {"preference_satisfaction": True}, {"slot": True}, {"slot": 0.0}):
            raw = json.loads(answer())
            raw.update(replacement)
            with self.assertRaises(SchemaError):
                parse_decision(json.dumps(raw), schema)

    def test_cloud_disabled_before_network(self):
        provider = OpenAICompatibleProvider({"provider": "openai", "model": "reserved"})
        with self.assertRaises(ProviderError):
            provider.complete([], {})


if __name__ == "__main__":
    unittest.main()
