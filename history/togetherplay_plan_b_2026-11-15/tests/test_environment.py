"""Protocol edge tests, not comparisons against old simulator outputs."""
import copy
import json
from pathlib import Path
import unittest

from planb.environment import ACTION_COSTS, legal_actions, rule_decisions, settle
from planb.data import load_contexts, pre_features


def context():
    persona = {"availability": [0, 1], "interest": .8, "fatigue": .2, "trust": .7,
               "coordination_tolerance": .6, "role_preference": "flexible", "preferred_difficulty": "normal", "play_style": "balanced"}
    return {"context_id": "fixture", "u": 10, "v": 20,
            "personas": {"u": copy.deepcopy(persona), "v": copy.deepcopy(persona)},
            "rules": {"slots": [0, 1, 2], "difficulties": ["easy", "normal"], "roles": ["lead", "support", "flexible"],
                "ownership": {"u": True, "v": True}, "friendship": True, "multiplayer_evidence": True,
                "solo_allowed": True, "min_joint_players": 2, "max_joint_players": 2,
                "requires_complementary_roles": True, "occupied_slots": {"u": [], "v": []}},
            "pre_memory": {r: {"successes": 2, "conflicts": 1} for r in ("u", "v")},
            "train_profile": {r: [.2]*6 for r in ("u", "v")},
            "embeddings": {r: [0.]*32 for r in ("u", "v", "g")},
            "game": {"genres": "Action", "tags": "Co-op"}}


def decision(role, **changes):
    d = {"role": role, "decision": "accept", "slot": 0, "difficulty": "normal", "role_choice": "flexible", "preference_satisfaction": .8, "reason": "test"}
    d.update(changes)
    return d


class EnvironmentTests(unittest.TestCase):
    def test_five_states_and_none_zero(self):
        c = context()
        cases = [("none", [], 0), ("personal", [decision("u")], 1),
                 ("linked", [decision("v")], 2),
                 ("independent", [decision("u"), decision("v")], 3),
                 ("linked", [decision("u"), decision("v")], 4)]
        for action, decisions, expected in cases:
            self.assertEqual(settle(c, action, decisions)["S"], expected)
        self.assertEqual(settle(c, "none", [decision("u")])["y"], 0)

    def test_personal_cannot_include_v_or_deduct_outside_twice(self):
        result = settle(context(), "personal", [decision("u"), decision("v")])
        self.assertEqual(result["participants"], [10])
        self.assertIsNone(result["experiences"]["v"])
        self.assertFalse(result["feedback_mask"]["v"])
        self.assertAlmostEqual(result["y"], result["experiences"]["u"] - .35 - .025)

    def test_rejected_actions_still_cost(self):
        result = settle(context(), "linked", [])
        self.assertAlmostEqual(result["y"], -.062)
        self.assertEqual(result["S"], 0)

    def test_invitee_cannot_play_after_inviter_rejection(self):
        for action, inviter, target in (("invite_u", "u", "v"), ("invite_v", "v", "u")):
            result = settle(context(), action, [decision(inviter, decision="reject"), decision(target)])
            self.assertEqual(result["S"], 0)

    def test_timeline_and_role_constraints(self):
        c = context()
        self.assertEqual(settle(c, "linked", [decision("u"), decision("v", slot=1)])["S"], 3)
        self.assertEqual(settle(c, "linked", [decision("u"), decision("v", difficulty="easy")])["S"], 3)
        self.assertEqual(settle(c, "linked", [decision("u", role_choice="lead"), decision("v", role_choice="lead")])["S"], 3)
        c["rules"]["occupied_slots"]["v"] = [0]
        self.assertEqual(settle(c, "linked", [decision("u"), decision("v")])["S"], 1)
        c["personas"]["u"]["availability"] = [2]
        self.assertEqual(settle(c, "linked", [decision("u"), decision("v")])["S"], 0)

    def test_population_requirement_and_no_solo(self):
        c = context()
        c["rules"]["min_joint_players"] = 3
        c["rules"]["solo_allowed"] = False
        self.assertEqual(settle(c, "linked", [decision("u"), decision("v")])["S"], 0)

    def test_static_eligibility(self):
        c = context()
        c["rules"]["ownership"]["v"] = False
        self.assertEqual(legal_actions(c), ["none", "personal"])
        with self.assertRaises(ValueError):
            settle(c, "linked", [])
        c["rules"]["ownership"]["u"] = False
        self.assertEqual(legal_actions(c), ["none"])

    def test_unresolved_counteroffer_and_invalid_data(self):
        self.assertEqual(settle(context(), "personal", [decision("u", decision="counteroffer")])["S"], 0)
        for changes in ({"slot": 5}, {"preference_satisfaction": float("nan")}, {"preference_satisfaction": 2}, {"role": "admin"}):
            with self.assertRaises(ValueError):
                settle(context(), "personal", [decision("u", **changes)] if "role" not in changes else [decision("admin")])
        with self.assertRaises(ValueError):
            settle(context(), "linked", [decision("u"), decision("u")])

    def test_allowlist_excludes_post_action_and_stability(self):
        c = context()
        before = copy.deepcopy(c)
        features = pre_features(c, "linked")
        first = settle(c, "linked", rule_decisions(c, "linked"))
        self.assertEqual(c, before)
        self.assertEqual(first, settle(c, "linked", rule_decisions(c, "linked")))
        c.update({"y": 10000, "trace": {"secret": 77}, "S": 4, "acceptance": True})
        c["personas"]["u"]["after_feedback"] = 99
        self.assertEqual(features, pre_features(c, "linked"))

    def test_role_swap_symmetry(self):
        c = context()
        c["personas"]["u"]["interest"] = .3
        swapped = copy.deepcopy(c)
        swapped["u"], swapped["v"] = c["v"], c["u"]
        for key in ("personas", "pre_memory", "train_profile"):
            swapped[key] = {"u": c[key]["v"], "v": c[key]["u"]}
        d = [decision("u"), decision("v", preference_satisfaction=.6)]
        sd = [dict(item, role="v" if item["role"] == "u" else "u") for item in d]
        self.assertAlmostEqual(settle(c, "invite_u", d)["y"], settle(swapped, "invite_v", sd)["y"])


class FrozenDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = Path(__file__).resolve().parents[1] / "data"
        if not (cls.data_dir / "contexts.jsonl").exists():
            raise unittest.SkipTest("frozen data not prepared")
        cls.contexts = load_contexts(cls.data_dir)
        cls.markets = json.loads((cls.data_dir / "markets.json").read_text(encoding="utf-8"))

    def test_pair_and_snapshot_holdouts(self):
        by_split = {s: [c for c in self.contexts if c["split"] == s] for s in ("train", "validation", "test_A", "test_B")}
        self.assertEqual([len(v) for v in by_split.values()], [120, 24, 28, 28])
        pairs = {s: {tuple(sorted((c["u"], c["v"]))) for c in rows} for s, rows in by_split.items()}
        self.assertTrue(pairs["test_A"] <= pairs["train"])
        for a, b in (("train", "validation"), ("train", "test_B"), ("validation", "test_B")):
            self.assertFalse(pairs[a] & pairs[b])
        training_snapshots = {c["persona_snapshot_id"] for c in by_split["train"]}
        self.assertFalse(training_snapshots & {c["persona_snapshot_id"] for c in by_split["test_A"]})

    def test_market_background_and_denominator(self):
        lookup = {c["context_id"]: c for c in self.contexts}
        for market in self.markets:
            users, states = set(), {}
            for cid in market["context_ids"]:
                c = lookup[cid]
                self.assertEqual(c["split"], market["split"])
                for r in ("u", "v"):
                    user = c[r]
                    users.add(user)
                    state = {k: v for k, v in c["personas"][r].items() if k != "interest"}
                    if user in states:
                        self.assertEqual(states[user], state)
                    states[user] = state
                self.assertEqual(market["legal_actions_by_context"][cid], c["legal_actions"])
            self.assertEqual(sorted(users), market["roster"])
            self.assertEqual(len(users), market["actual_n_users"])
            self.assertLess(len(users), 2 * len(market["context_ids"]))

    def test_source_features_coverage_and_output_manifest(self):
        from planb.data import file_hash
        self.assertEqual(len({c[r] for c in self.contexts for r in ("u", "v")}), 40)
        self.assertEqual(len({c["g"] for c in self.contexts}), 12)
        expected_names = list(pre_features(self.contexts[0], "none"))
        for c in self.contexts:
            self.assertEqual(list(pre_features(c, "linked")), expected_names)
            for r in ("u", "v", "g"):
                self.assertEqual(len(c["embeddings"][r]), 32)
            self.assertTrue(c["game"]["multiplayer_evidence"])
        manifest = json.loads((self.data_dir / "manifest.json").read_text(encoding="utf-8"))
        for name, expected_hash in manifest.items():
            self.assertEqual(file_hash(self.data_dir / name), expected_hash)


if __name__ == "__main__":
    unittest.main()
