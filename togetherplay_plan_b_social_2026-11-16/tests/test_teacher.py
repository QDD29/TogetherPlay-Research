import copy
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from activeb.providers import FixtureProvider, ProviderError
from activeb.teacher import (CachedTeacher, FrozenCache, CacheMissError, CacheCorruptionError,
                             UncertainCallError, BudgetExceededError, SchemaError, decision_schema, parse_decision)


def context():
    return {"context_id": "c1", "block_id": "b1", "u": 1, "v": 2, "g": 3,
            "game": {"name": "Coop", "description": "Cooperative exploration", "evidence": [{"id": "g1", "text": "Coop"}]},
            "rules": {"difficulties": ["easy", "normal"], "roles": ["lead", "support", "flexible"]},
            "personas": {r: {"interest": 0.8, "play_style": "explore", "role_preference": "flexible",
                             "preferred_difficulty": "normal", "social_preference": 0.6,
                             "coordination_tolerance": 0.8} for r in ("u", "v")},
            "train_profile": {"u": [1, 2], "v": [3, 4]}}


class MockProvider:
    def __init__(self, decisions=None):
        self.decisions = decisions or ["accept"]
        self.requests = []

    def complete(self, messages, schema):
        self.requests.append(copy.deepcopy(messages))
        d = self.decisions[min(len(self.requests)-1, len(self.decisions)-1)]
        if isinstance(d, Exception):
            raise d
        if d in ("accept", "reject", "counteroffer"):
            p = json.loads(messages[1]["content"])
            raw = json.dumps({"role": p["role"], "decision": d, "difficulty": "normal", "role_choice": "flexible",
                              "preference_satisfaction": .7, "reason": "Supplied evidence supports this.", "evidence": ["g1"]})
        else:
            raw = d
        return {"raw": raw, "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                "seconds": 0.1, "finish_reason": "stop", "server_model": "mock"}


class TeacherTests(unittest.TestCase):
    def setUp(self):
        temp_root = Path(__file__).resolve().parents[1] / "tmp" / "teacher_tests"
        temp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temp_root)
        self.addCleanup(self.temp.cleanup)
        self.config = {"provider": "fixture", "model": "mock-v1", "cache_only": False,
                       "allow_generate": True, "max_calls": 30, "max_total_tokens": 1000000}
        self.ctx = context()

    def teacher(self, provider=None, **updates):
        return CachedTeacher({**self.config, **updates}, self.temp.name, provider=provider or MockProvider())

    def test_replay_zero_calls_and_immutable_snapshot(self):
        orig = copy.deepcopy(self.ctx)
        first = self.teacher().simulate(self.ctx, "linked")
        replay = self.teacher(MockProvider([RuntimeError("must not call")]), cache_only=True, allow_generate=False)
        self.assertEqual(first, replay.simulate(self.ctx, "linked"))
        self.assertEqual(replay.calls, 0)
        self.assertEqual(orig, self.ctx)

    def test_invitation_rejection_masks_uncontacted_actor(self):
        trace = self.teacher(MockProvider(["reject"])).simulate(self.ctx, "invite_v")
        self.assertEqual(list(trace["first_decisions"]), ["v"])
        self.assertEqual([x["role"] for x in trace["final_decisions"]], ["v"])
        self.assertEqual(trace["calls"], 1)

    def test_first_decisions_preserved_through_two_round_negotiation(self):
        trace = self.teacher(MockProvider(["counteroffer", "accept", "accept", "accept"])).simulate(self.ctx, "linked")
        self.assertEqual(trace["first_decisions"]["u"]["decision"], "counteroffer")
        self.assertEqual(trace["final_decisions"][0]["decision"], "accept")
        self.assertEqual([x["round"] for x in trace["rounds"]], [1, 1, 2, 2])

    def test_persistent_counteroffer_never_more_than_two_rounds(self):
        trace = self.teacher(MockProvider(["counteroffer"])).simulate(self.ctx, "invite_u")
        self.assertEqual(len(trace["rounds"]), 4)
        self.assertTrue(all(x["decision"] == "counteroffer" for x in trace["final_decisions"]))

    def test_independent_privacy_and_acquisition_fields_not_in_payload(self):
        self.ctx["acquisition_score"] = "SECRET-ACQUISITION"
        self.ctx["personas"]["v"]["fatigue"] = "NO-OLD-FATIGUE"
        mock = MockProvider()
        self.teacher(mock).simulate(self.ctx, "independent")
        for r, messages in zip(("u", "v"), mock.requests):
            p = json.loads(messages[1]["content"])
            self.assertEqual(p["public_responses"], [])
            self.assertEqual(p["role"], r)
            self.assertNotIn("SECRET-ACQUISITION", json.dumps(messages))
            self.assertNotIn("NO-OLD-FATIGUE", json.dumps(messages))
            self.assertFalse(any(x["id"].startswith("history." + ("v" if r == "u" else "u")) for x in p["evidence"]))

    def test_exposure_blocked_and_missing_roles_are_not_rejections(self):
        self.ctx["exposure_blocked_roles"] = ["u"]
        teacher = self.teacher()
        trace = teacher.simulate(self.ctx, "invite_u")
        self.assertEqual(trace["first_decisions"], {})
        self.assertEqual(teacher.calls, 0)
        self.ctx.pop("exposure_blocked_roles")
        del self.ctx["personas"]["v"]
        self.assertEqual(list(teacher.simulate(self.ctx, "linked")["first_decisions"]), ["u"])

    def test_partner_context_only_for_joint_actions_and_invitation_history_recorded(self):
        self.ctx["personas"]["v"]["synthetic_fields"] = ["social_preference"]
        mock = MockProvider()
        trace = self.teacher(mock).simulate(self.ctx, "invite_u")
        payloads = [json.loads(m[1]["content"]) for m in mock.requests]
        self.assertEqual(payloads[0]["partner_persona"]["synthetic_fields"], ["social_preference"])
        self.assertEqual(payloads[0]["partner_train_profile"], [3, 4])
        self.assertTrue(any(e["id"] == "partner.v.social_preference" for e in payloads[0]["evidence"]))
        self.assertEqual(trace["first_observed_public"]["u"], [])
        self.assertEqual(trace["first_observed_public"]["v"][0]["role"], "u")
        mock_solo = MockProvider()
        self.teacher(mock_solo).simulate(self.ctx, "independent")
        for messages in mock_solo.requests:
            p = json.loads(messages[1]["content"])
            self.assertNotIn("partner_persona", p)
            self.assertFalse(any(e["id"].startswith("partner.") for e in p["evidence"]))

    def test_linked_first_exposure_has_no_actor_order_history(self):
        trace = self.teacher().simulate(self.ctx, "linked")
        self.assertEqual(trace["first_observed_public"], {"u": [], "v": []})

    def test_none_and_cache_miss_do_not_generate(self):
        teacher = self.teacher(cache_only=True)
        self.assertEqual(teacher.simulate(self.ctx, "none")["calls"], 0)
        with self.assertRaises(CacheMissError):
            teacher.simulate(self.ctx, "personal")
        self.assertEqual(teacher.calls, 0)

    def test_repair_bounded_and_no_invalid_behavior_labels(self):
        teacher = self.teacher(MockProvider(["not JSON"]))
        trace = teacher.simulate(self.ctx, "personal")
        self.assertEqual(trace["status"], "invalid")
        self.assertEqual(trace["first_decisions"], {})
        self.assertEqual(trace["calls"], 2)
        self.assertEqual(trace, self.teacher(cache_only=True).simulate(self.ctx, "personal"))

    def test_repair_success(self):
        trace = self.teacher(MockProvider(["{}", "accept"])).simulate(self.ctx, "personal")
        self.assertEqual(trace["status"], "valid")
        self.assertEqual(trace["calls"], 2)

    def test_schema_evidence_and_boolean_score(self):
        schema = decision_schema(self.ctx, "u", ["g1"])
        answer = {"role": "u", "decision": "accept", "difficulty": "normal", "role_choice": "flexible",
                  "preference_satisfaction": True, "reason": "Reason", "evidence": ["g1"]}
        with self.assertRaises(SchemaError):
            parse_decision(json.dumps(answer), schema)
        answer["preference_satisfaction"] = .5
        answer["evidence"] = ["invented"]
        with self.assertRaises(SchemaError):
            parse_decision(json.dumps(answer), schema)

    def test_global_budget_shared_between_generic_planner_and_teacher_across_restart(self):
        t = self.teacher(MockProvider(['{"choice":"x"}']), max_calls=1)
        schema = {"type": "object", "properties": {"choice": {"type": "string"}}, "required": ["choice"], "additionalProperties": False}
        result = t.request_json([{"role": "user", "content": "Choose JSON"}], schema, "planner", {"batch": 1})
        self.assertEqual(result["value"], {"choice": "x"})
        restarted = self.teacher(max_calls=1)
        with self.assertRaises(BudgetExceededError):
            restarted.simulate(self.ctx, "personal")
        self.assertEqual(restarted.calls, 0)
        self.assertEqual(restarted.budget_status()["calls"], 1)

    def test_token_reservation_blocks_before_call(self):
        t = self.teacher(max_total_tokens=100)
        with self.assertRaises(BudgetExceededError):
            t.simulate(self.ctx, "personal")
        self.assertEqual(t.calls, 0)

    def test_provider_failure_frozen_and_tokens_retained_no_secret(self):
        mock = MockProvider([RuntimeError("API_KEY=private-secret")])
        t = self.teacher(mock)
        for _ in range(2):
            with self.assertRaises(ProviderError) as cm:
                t.simulate(self.ctx, "personal")
            self.assertNotIn("private-secret", str(cm.exception))
        self.assertEqual(len(mock.requests), 1)
        self.assertEqual(t.budget_status()["charged_tokens"], 12512)
        self.assertNotIn(b"private-secret", t.cache.path.read_bytes())

    def test_corruption_and_inflight_fail_closed(self):
        t = self.teacher()
        trace = t.simulate(self.ctx, "personal")
        with closing(sqlite3.connect(t.cache.path)) as db, db:
            db.execute("UPDATE entries SET payload='{}' WHERE kind='action'")
        with self.assertRaises(CacheCorruptionError):
            t.simulate(self.ctx, "personal")
        with closing(sqlite3.connect(t.cache.path)) as db, db:
            db.execute("DELETE FROM entries WHERE kind IN ('action','request')")
            db.execute("UPDATE entries SET status='started',payload=NULL,checksum=NULL WHERE kind='call'")
        with self.assertRaises(UncertainCallError):
            self.teacher().simulate(self.ctx, "personal")

    def test_reconstruction_from_completed_calls_is_zero_call(self):
        t = self.teacher()
        trace = t.simulate(self.ctx, "linked")
        with closing(sqlite3.connect(t.cache.path)) as db, db:
            db.execute("DELETE FROM entries WHERE kind IN ('action','request')")
        replay = self.teacher(cache_only=True)
        self.assertEqual(trace, replay.simulate(self.ctx, "linked"))
        self.assertEqual(replay.calls, 0)
        self.assertEqual(replay.metrics["call_cache_hits"], 2)

    def test_fixture_provenance_variation_and_model_isolation(self):
        t = self.teacher(FixtureProvider(), model="fixture-v1")
        self.ctx["personas"]["u"]["interest"] = .1
        reject = t.simulate(self.ctx, "personal")
        self.ctx["personas"]["u"]["interest"] = .8
        accept = t.simulate(self.ctx, "personal")
        self.assertEqual(reject["first_decisions"]["u"]["decision"], "reject")
        self.assertEqual(accept["first_decisions"]["u"]["decision"], "accept")
        self.assertEqual(accept["label_source"], "deterministic_non_llm_fixture")
        cloud = CachedTeacher({**self.config, "provider": "openai", "model": "gpt-6-luna", "cache_only": True},
                              self.temp.name, provider=MockProvider())
        with self.assertRaises(CacheMissError):
            cloud.simulate(self.ctx, "personal")
        with self.assertRaises(ValueError):
            CachedTeacher({**self.config, "provider": "openai"}, self.temp.name, FixtureProvider())

    def test_actual_pool_context_fixture_and_planner(self):
        pool = Path(__file__).resolve().parents[1] / "data" / "contexts.jsonl"
        if not pool.exists():
            self.skipTest("Pool not prepared; synthetic evidence test still runs")
        with pool.open(encoding="utf-8") as stream:
            actual = json.loads(next(stream))
        t = self.teacher(FixtureProvider(), model="fixture-v1", max_input_tokens=30000)
        trace = t.simulate(actual, "linked")
        self.assertEqual(trace["status"], "valid")
        self.assertEqual(set(trace["first_decisions"]), {"u", "v"})
        schema = {"type": "object", "properties": {
            "selected_blocks": {"type": "array", "minItems": 1, "maxItems": 1,
                                "items": {"type": "string", "enum": ["b1", "b2"]}},
            "rationale": {"type": "string"}}, "required": ["selected_blocks", "rationale"], "additionalProperties": False}
        messages = [{"role": "system", "content": "Planner fixture"}, {"role": "user", "content": json.dumps({
            "candidate_blocks": [{"block_id": "b1", "score": .2}, {"block_id": "b2", "score": .8}], "choose_count": 1})}]
        planned = t.request_json(messages, schema, "acquisition", {"round": 0})
        self.assertEqual(planned["value"]["selected_blocks"], ["b2"])
        self.assertIn("Non-LLM", planned["value"]["rationale"])
        self.assertEqual(t.budget_status()["calls"], trace["calls"] + 1)


if __name__ == "__main__":
    unittest.main()
