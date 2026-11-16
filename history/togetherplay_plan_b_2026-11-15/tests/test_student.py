"""Small CPU-only correctness smoke tests, never formal model evidence."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from planb.evaluation import evaluate_student, regression_metrics
from planb.optimizer import EXPOSURE_UNITS, check_feasible, full_teacher_oracle, optimize
from planb.student import (TrainConfig, assert_grouped_splits, branch_mse, feature_names,
                           predict_student, require_device, train_student)


def row(context, action, y, prediction=None, split="test_A", u="u", v="v"):
    return {"context_id": context, "action": action, "y": y, "prediction": y if prediction is None else prediction,
            "split": split, "market_id": "m", "u": u, "v": v,
            "X_pre": {"interest_u": 0.4, "persona_u_trust": 0.7, "memory_prior": 0.2,
                      **{f"action_{a}": float(a == action) for a in EXPOSURE_UNITS}}}


class StudentTests(unittest.TestCase):
    def test_branch_loss_is_not_loss_of_mean(self):
        p = torch.tensor([[-1., 1.]])
        self.assertEqual(float(branch_mse(p, torch.tensor([0.]))), 1.)

    def test_fit_rejects_test_or_group_leak(self):
        train = [row("c", "none", 0, split="train")]
        val = [row("c", "personal", 1, split="validation")]
        with self.assertRaises(ValueError):
            assert_grouped_splits(train, val)
        with self.assertRaises(ValueError):
            assert_grouped_splits([row("t", "none", 0)], val)

    def test_none_zero_and_fit_checkpoint(self):
        train = [row("tr", a, float(a != "none"), split="train") for a in EXPOSURE_UNITS]
        val = [row("va", a, float(a != "none"), split="validation") for a in EXPOSURE_UNITS]
        temp_root = Path(__file__).resolve().parents[1] / "tmp"
        temp_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as out:
            model = train_student(train, val, out, TrainConfig(kind="tabm", width=8, branches=2,
                                                              epochs=2, patience=1, device="cpu", smoke=True))
            p, _ = predict_student(model, [row("te", "none", 0)], repeats=1)
            self.assertEqual(p[0], 0.)
            with self.assertRaises(ValueError):
                evaluate_student(model, [row("tr", "none", 0)])
            result = evaluate_student(model, [row("te", "none", 0)])
            self.assertEqual(result["by_split"]["test_A"]["rmse"], 0.)

    def test_cuda_guard(self):
        with self.assertRaises(RuntimeError):
            require_device("cpu")

    def test_feature_leak_and_ablations(self):
        r = row("c", "none", 0)
        self.assertNotIn("persona_u_trust", feature_names([r], "noPersona"))
        self.assertNotIn("memory_prior", feature_names([r], "noMemory"))
        r["X_pre"]["final_state"] = 1
        with self.assertRaises(ValueError):
            feature_names([r])

    def test_optimizer_budget_zero_and_conflicts(self):
        rows = [row("a", "linked", 3), row("b", "personal", 2), row("c", "personal", 1, u="w", v="x")]
        for method in ("greedy", "milp"):
            self.assertEqual(optimize(rows, 0, method)["selected"], [])
            solved = optimize(rows, 3, method)
            self.assertTrue(check_feasible(solved["selected"], 3))
            self.assertLessEqual(sum(r["u"] == "u" for r in solved["selected"]), 1)

    def test_complete_oracle_dominates_actual_not_predictions(self):
        rows = []
        for c, u, v in (("a", "u", "v"), ("b", "u", "w")):
            for a in EXPOSURE_UNITS:
                y = 0 if a == "none" else (-0.1 if a == "personal" else 0.8)
                rows.append(row(c, a, y, 9 if a == "personal" else y, u=u, v=v))
        market = {"context_ids": ["a", "b"], "budget": 2}
        oracle = full_teacher_oracle(rows, market)
        chosen = optimize(rows, 2)
        self.assertGreaterEqual(oracle["actual_total"], chosen["actual_total"])
        self.assertAlmostEqual(oracle["actual_total"], 0.8)
        with self.assertRaises(ValueError):
            full_teacher_oracle(rows[:-1], market)

    def test_net_cost_not_double_charged(self):
        candidate = row("a", "personal", 0.02)
        candidate["cost"] = 0.025
        solved = optimize([candidate], 1)
        self.assertEqual(len(solved["selected"]), 1)
        self.assertEqual(solved["actual_total"], 0.02)

    def test_grouped_metrics_ties(self):
        rows = [row("a", "none", 0, 0), row("a", "personal", 1, 0),
                row("b", "none", 0, 0), row("b", "linked", 0, 1)]
        metrics = regression_metrics(rows)
        self.assertEqual(metrics["context_macro_pairwise_accuracy"], 0.5)
        self.assertEqual(metrics["n_contexts"], 2)


if __name__ == "__main__":
    unittest.main()
