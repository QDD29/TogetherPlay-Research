import copy
import math
import unittest

from activeb.environment import (ACTIONS, ACTION_COSTS, EXPOSURE_UNITS,
                                 OUTSIDE_OPTION, legal_actions, occupied_users,
                                 rule_decisions, settle)


def context():
    return {"context_id": "fixture", "u": 10, "v": 20,
            "rules": {"ownership": {"u": True, "v": True}, "friendship": True,
                      "multiplayer_evidence": True, "solo_allowed": True,
                      "difficulties": ["easy", "normal"], "roles": ["lead", "support", "flexible"],
                      "min_joint_players": 2, "max_joint_players": 2,
                      "requires_complementary_roles": False},
            "personas": {r: {"interest": .8, "role_preference": "flexible",
                              "preferred_difficulty": "normal", "social_preference": .8}
                         for r in ("u", "v")}}


def decision(role, response="accept", **changes):
    d = {"role": role, "decision": response, "difficulty": "normal", "role_choice": "flexible",
         "preference_satisfaction": .7, "reason": "fixture", "evidence": []}
    d.update(changes)
    return d


class EnvironmentTests(unittest.TestCase):
    def test_all_five_states(self):
        c = context()
        cases = [("none", [], "none"), ("personal", [decision("u")], "u_only"),
                 ("linked", [decision("u", "reject"), decision("v")], "v_only"),
                 ("independent", [decision("u"), decision("v")], "separate"),
                 ("linked", [decision("u"), decision("v")], "joint")]
        for action, ds, name in cases:
            with self.subTest(name=name):
                result = settle(c, action, ds)
                self.assertEqual(result["state_name"], name)
                self.assertEqual(result["S"], result["state"])

    def test_exact_formula_outside_option_and_cost_once(self):
        c = context()
        for action in ACTIONS:
            ds = [] if action == "none" else [decision("u")] if action == "personal" else [decision("u"), decision("v")]
            r = settle(c, action, ds)
            expected_c = 1 if r["state_name"] == "joint" else .8
            expected_e = .5 * .9 + .3 * .7 + .2 * expected_c
            self.assertAlmostEqual(r["y"], len(r["participants"]) * (expected_e - OUTSIDE_OPTION) - ACTION_COSTS[action])
            self.assertEqual(r["exposure_units"], EXPOSURE_UNITS[action])
        r = settle(c, "linked", [decision("u", "reject"), decision("v", "reject")])
        self.assertEqual(r["y"], -ACTION_COSTS["linked"])
        self.assertIsNone(r["experiences"]["u"])
        self.assertEqual(settle(c, "none", [])["y"], 0)

    def test_inviter_failure_masks_target_both_directions(self):
        for action, inviter, target in [("invite_u", "u", "v"), ("invite_v", "v", "u")]:
            for response in ("reject", "counteroffer"):
                r = settle(context(), action, [decision(inviter, response), decision(target)])
                self.assertEqual(r["participants"], [])
                self.assertEqual(r["failure_reasons"][target], "inviter_did_not_participate")

    def test_unresolved_missing_and_uncontacted_are_distinct(self):
        r = settle(context(), "linked", [decision("u", "counteroffer")])
        self.assertEqual(r["failure_reasons"], {"u": "unresolved_counteroffer", "v": "missing_response"})
        self.assertEqual(settle(context(), "personal", [])["failure_reasons"]["v"], "not_contacted")
        for action, ds in [("none", [decision("u")]), ("personal", [decision("v")])]:
            with self.assertRaises(ValueError):
                settle(context(), action, ds)

    def test_no_time_schema_and_no_mutation(self):
        c, ds = context(), [decision("u"), decision("v")]
        before = copy.deepcopy((c, ds))
        self.assertEqual(settle(c, "linked", ds)["state_name"], "joint")
        rule = rule_decisions(c, "linked")
        self.assertEqual((c, ds), before)
        self.assertTrue(all(set(d) == set(ds[0]) for d in rule))
        with self.assertRaises(ValueError):
            settle(c, "personal", [decision("u", slot=0)])

    def test_eligibility_and_occupation(self):
        c = context()
        self.assertEqual(legal_actions(c), list(ACTIONS))
        self.assertEqual(occupied_users(c, "none"), [])
        self.assertEqual(occupied_users(c, "personal"), [10])
        self.assertEqual(occupied_users(c, "invite_v"), [10, 20])
        for key in ("friendship", "multiplayer_evidence"):
            blocked = copy.deepcopy(c)
            blocked["rules"][key] = False
            self.assertEqual(legal_actions(blocked), ["none", "personal"])
            with self.assertRaises(ValueError):
                settle(blocked, "linked", [])
        c["rules"]["ownership"]["u"] = False
        self.assertEqual(legal_actions(c), ["none"])
        with self.assertRaises(ValueError):
            occupied_users(c, "unknown")

    def test_game_joint_requirements(self):
        c = context()
        ds = [decision("u", role_choice="lead"), decision("v", role_choice="lead")]
        self.assertEqual(settle(c, "linked", ds)["state_name"], "joint")
        c["rules"]["requires_complementary_roles"] = True
        self.assertEqual(settle(c, "linked", ds)["state_name"], "separate")
        ds[1]["role_choice"] = "support"
        self.assertEqual(settle(c, "linked", ds)["state_name"], "joint")
        ds[1]["difficulty"] = "easy"
        self.assertEqual(settle(c, "linked", ds)["state_name"], "separate")
        c["rules"]["solo_allowed"] = False
        self.assertEqual(settle(c, "linked", ds)["state_name"], "none")
        self.assertNotIn("personal", legal_actions(c))
        ds[1]["difficulty"] = "normal"
        c["rules"]["min_joint_players"] = 3
        c["rules"]["max_joint_players"] = 4
        self.assertEqual(settle(c, "linked", ds)["state_name"], "none")

    def test_validation_and_trace_wrappers(self):
        for value in (float("nan"), float("inf"), -.1, 1.1, True, "0.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                settle(context(), "personal", [decision("u", preference_satisfaction=value)])
        for ds in ([decision("bad")], [decision("u"), decision("u")],
                   [decision("u", evidence="id")], [decision("u", evidence=[1])],
                   [decision("u", difficulty="impossible")], [decision("u", role_choice="bad")]):
            with self.assertRaises(ValueError):
                settle(context(), "linked", ds)
        c = context()
        c["personas"]["u"]["interest"] = math.nan
        with self.assertRaises(ValueError):
            settle(c, "personal", [decision("u")])
        for key in ("decisions", "final_decisions"):
            self.assertEqual(settle(context(), "personal", {key: [decision("u")]})["state_name"], "u_only")
        with self.assertRaises(ValueError):
            settle(context(), "none", {"status": "invalid", "final_decisions": []})


if __name__ == "__main__":
    unittest.main()
