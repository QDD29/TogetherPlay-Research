"""CPU-only unit smoke tests; no teacher/network/formal GPU work."""
import copy
import tempfile
import unittest
from pathlib import Path

import torch

from activeb.student import (Student, TrainConfig, assert_grouped_splits,
    load_student, masked_behavior_loss, predict_student, require_device,
    set_seed, train_student)


def rows(split="train", count=8):
    offset = 0 if split == "train" else 100
    result = []
    for i in range(count):
        result.append({"context_id": f"{split}_{i}", "block_id": f"b_{offset+i}",
            "market_id": f"m_{offset+i}", "split": split, "u": offset + 2*i, "v": offset+2*i+1,
            "g": i % 2, "action": "linked", "X_pre": {"game": float(i % 2), "linked": 1.},
            "Z_pre": {"u": {"interest": .2 + .05*i, "style": float(i % 2)},
                      "v": {"interest": .7 - .04*i, "style": float((i+1) % 2)}},
            "y": .1*i, "behavior": {"u": i % 3, "v": -1},
            "behavior_mask": {"u": True, "v": False}, "label_source": "unit_fixture"})
    return result


class StudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_formal_cpu_rejected(self):
        with self.assertRaises(RuntimeError):
            require_device("cpu")
        self.assertEqual(str(require_device("cpu", smoke=True)), "cpu")

    def test_both_players_and_focal_identity_receive_gradients(self):
        set_seed()
        model = Student(["a", "b"], ["p", "q"], TrainConfig(width=12, branches=3, device="cpu", smoke=True))
        x = torch.randn(5, 2)
        z = torch.randn(5, 2, 2, requires_grad=True)
        utility, logits = model.forward_members(x, z)
        self.assertEqual(tuple(utility.shape), (5, 3))
        self.assertEqual(tuple(logits.shape), (5, 3, 2, 3))
        # Focal-u behavior must depend on both its own and its counterpart's data.
        logits[:, :, 0, 0].sum().backward(retain_graph=True)
        self.assertGreater(float(z.grad[:, 0].abs().sum()), 0)
        self.assertGreater(float(z.grad[:, 1].abs().sum()), 0)
        self.assertGreater(float(model.behavior_head[0].weight.grad[:, -2:].abs().sum()), 0)
        z.grad.zero_()
        utility.sum().backward()
        self.assertGreater(float(z.grad[:, 0].abs().sum()), 0)
        self.assertGreater(float(z.grad[:, 1].abs().sum()), 0)
        equal_z = torch.ones(5, 2, 2)
        _, equal_logits = model.forward_members(x, equal_z)
        self.assertFalse(torch.equal(equal_logits[:, :, 0], equal_logits[:, :, 1]))

    def test_masked_labels_never_contribute(self):
        logits = torch.randn(3, 4, 2, 3, requires_grad=True)
        labels = torch.tensor([[0, -1], [1, -1], [2, -1]])
        mask = torch.tensor([[True, False]] * 3)
        loss = masked_behavior_loss(logits, labels, mask)
        expected = torch.nn.functional.cross_entropy(logits[:, :, 0].reshape(-1, 3), labels[:, 0, None].expand(-1, 4).reshape(-1))
        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertEqual(float(logits.grad[:, :, 1].abs().sum()), 0.)
        self.assertGreater(float(logits.grad[:, :, 0].abs().sum()), 0.)
        empty = torch.randn(2, 3, 2, 3, requires_grad=True)
        zero = masked_behavior_loss(empty, torch.full((2, 2), -1), torch.zeros(2, 2, dtype=torch.bool))
        zero.backward()
        self.assertEqual(float(zero.detach()), 0.)
        self.assertEqual(float(empty.grad.abs().sum()), 0.)

    def test_nonsocial_behavior_isolated_from_counterpart(self):
        names = ["action_personal", "action_independent", "action_linked", "game"]
        x = torch.tensor([[1., 0., 0., .2], [0., 1., 0., .6]])
        for kind in ("ptabm", "tabm", "mlp", "ptabm_no_persona"):
            set_seed()
            model = Student(names, ["interest", "style"], TrainConfig(kind=kind, width=12, branches=3, device="cpu", smoke=True))
            # Nontrivial normalization ensures the gate really reads raw actions.
            model.x_mean.copy_(torch.tensor([.9, .8, .1, .5]))
            model.x_scale.fill_(2.)
            z = torch.randn(2, 2, 2)
            original_utility, original_logits = model.forward_members(x, z)
            for focal in (0, 1):
                changed = z.clone()
                changed[:, 1 - focal] += 37.
                _, changed_logits = model.forward_members(x, changed)
                self.assertTrue(torch.equal(original_logits[:, :, focal], changed_logits[:, :, focal]), kind)
            if kind != "ptabm_no_persona":
                changed_utility, _ = model.forward_members(x, z + 5.)
                self.assertFalse(torch.equal(original_utility, changed_utility))
                social = torch.tensor([[0., 0., 1., .2], [0., 0., 1., .6]])
                z = z.requires_grad_()
                _, social_logits = model.forward_members(social, z)
                social_logits[:, :, 0, 0].sum().backward()
                self.assertGreater(float(z.grad[:, 1].abs().sum()), 0., kind)

    def test_split_leakage_and_exposure_rejected(self):
        train, val = rows(), rows("validation", 3)
        assert_grouped_splits(train, val)
        for field in ("context_id", "block_id", "market_id"):
            bad = copy.deepcopy(val)
            bad[0][field] = train[0][field]
            with self.assertRaises(ValueError):
                assert_grouped_splits(train, bad)
        bad = copy.deepcopy(val)
        bad[0]["u"], bad[0]["v"] = train[0]["v"], train[0]["u"]
        with self.assertRaises(ValueError):
            assert_grouped_splits(train, bad)
        bad = copy.deepcopy(train)
        bad[0]["action"] = "none"
        bad[0]["y"] = 0.
        with self.assertRaises(ValueError):
            assert_grouped_splits(bad, val)

    def test_roundtrip_normalization_and_no_label_prediction(self):
        train, val = rows(), rows("validation", 3)
        for row in val:
            row["X_pre"]["game"] = 100.
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as td:
            config = TrainConfig(width=8, branches=2, epochs=3, patience=2, device="cpu", smoke=True)
            model = train_student(train, val, td, config)
            self.assertAlmostEqual(float(model.x_mean[0]), .5)
            candidate = [{k: v for k, v in r.items() if k not in {"y", "behavior", "behavior_mask"}} for r in val]
            candidate.append(copy.deepcopy(candidate[0]))
            candidate[-1]["action"] = "none"
            pred, metrics = predict_student(model, candidate, repeats=1)
            loaded = load_student(Path(td) / "best.pt", device="cpu", smoke=True)
            restored, _ = predict_student(loaded, candidate, repeats=1)
            self.assertEqual(pred, restored)
            self.assertTrue(metrics["cpu_smoke_only"])
            self.assertEqual(pred[-1]["member_predictions"], [0., 0.])
            for result in pred:
                self.assertAlmostEqual(result["prediction"], sum(result["member_predictions"])/2, delta=1e-5)
                for role in ("u", "v"):
                    self.assertAlmostEqual(sum(result["behavior_probabilities"][role]), 1., places=6)
            bad = copy.deepcopy(candidate)
            for row in bad:
                row["X_pre"]["post_accept"] = 1.
            with self.assertRaises(ValueError):
                predict_student(model, bad, repeats=1)

    def test_baselines_same_evidence_and_ablations(self):
        set_seed()
        x, z = torch.randn(4, 2), torch.randn(4, 2, 2)
        for kind in ("tabm", "mlp", "ptabm_no_behavior", "ptabm_no_persona"):
            model = Student(["a", "b"], ["p", "q"], TrainConfig(kind=kind, width=8, branches=3, device="cpu", smoke=True))
            utility, logits = model.forward_members(x, z)
            self.assertEqual(utility.shape[1], 1 if kind == "mlp" else 3)
            self.assertEqual(tuple(logits.shape[2:]), (2, 3))
            if kind == "ptabm_no_persona":
                utility2, logits2 = model.forward_members(x, z + 100)
                self.assertTrue(torch.equal(utility, utility2))
                self.assertTrue(torch.equal(logits, logits2))
            if kind == "ptabm_no_behavior":
                utility.square().mean().backward()
                self.assertTrue(all(p.grad is None for p in model.behavior_head.parameters()))


if __name__ == "__main__":
    unittest.main()
