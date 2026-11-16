import copy
import unittest

import torch

from activeb.diagnostics import model_conditions_report
from activeb.student import Student, TrainConfig, set_seed


def candidates():
    actions = ("none", "personal", "independent", "linked", "invite_u", "invite_v")
    out = []
    for i, action in enumerate(actions):
        out.append({"context_id": f"c{i}", "action": action,
            "X_pre": {**{f"action_{a}": float(a == action) for a in actions}, "game": .2},
            "Z_pre": {"u": {"interest": .1 + i*.1, "social": .2},
                      "v": {"interest": .8-i*.1, "social": .9}}})
    return out


class ConditioningDiagnosticTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        set_seed()

    def model(self, rows, kind="ptabm"):
        return Student(sorted(rows[0]["X_pre"]), sorted(rows[0]["Z_pre"]["u"]),
                       TrainConfig(kind=kind, width=8, branches=2, device="cpu", smoke=True))

    def test_real_interventions_and_invariants(self):
        rows = candidates()
        original = copy.deepcopy(rows)
        report = model_conditions_report(self.model(rows), rows)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["teacher_calls"], 0)
        self.assertEqual(rows, original)
        self.assertTrue(report["none_utility"]["exactly_zero"])
        for value in report["nonsocial_counterpart_invariance"].values():
            self.assertGreater(value["changed_rows"], 0)
            self.assertEqual(value["max_probability_delta"], 0.)
        sensitivities = report["social_structural_sensitivity"].values()
        self.assertTrue(any(v["counterpart_condition"]["max_probability_delta"] > 0 for v in sensitivities))

    def test_no_persona_and_untrained_head_status(self):
        rows = candidates()
        report = model_conditions_report(self.model(rows, "ptabm_no_persona"), rows)
        self.assertTrue(report["no_persona_all_z_invariance"]["invariant"])
        self.assertEqual(report["no_persona_all_z_invariance"]["max_member_utility_delta"], 0.)
        report = model_conditions_report(self.model(rows, "ptabm_no_behavior"), rows)
        self.assertFalse(report["behavior_head_trained"])

    def test_no_variation_does_not_pretend_to_test_invariance(self):
        rows = candidates()
        for row in rows:
            row["Z_pre"] = copy.deepcopy(rows[0]["Z_pre"])
        report = model_conditions_report(self.model(rows), rows)
        self.assertEqual(report["status"], "PARTIAL_NO_VARIATION_OR_ACTION_COVERAGE")
        self.assertIsNone(report["nonsocial_counterpart_invariance"]["personal_u"]["invariant"])


if __name__ == "__main__":
    unittest.main()
