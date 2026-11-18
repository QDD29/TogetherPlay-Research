"""Correctness checks for shared branches, symmetry, gradients and factorization.

Run: PYTHONPATH=src python tests/test_models.py
The command writes audit/model_functional_tests.json for the current execution.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from togetherplay.models import (BatchEnsembleLinear, FeatureLayout, branch_diagnostics,
                                branch_mse_loss, build_model, count_parameters,
                                matching_ensemble_width, mlp_parameter_count)
from togetherplay.factorized import CandidateBatch, FactorizedPredictor


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.layout = FeatureLayout(5, 4, 6, 9,
                                    action_swap=[0, 1, 3, 2, 4, 5],
                                    context_swap=[1, 0, 3, 2, 4, 5, 6, 7, 8])
        self.x = torch.randn(47, self.layout.input_dim)

    def test_layout_and_direction_involution(self):
        self.assertEqual(self.layout.input_dim, 29)
        torch.testing.assert_close(self.layout.swap(self.layout.swap(self.x)), self.x, rtol=0, atol=0)
        a = self.layout.slices["action"].start
        x = torch.zeros(1, self.layout.input_dim)
        x[0, a + 2] = 1
        self.assertEqual(self.layout.swap(x)[0, a + 3].item(), 1)
        self.assertEqual(self.layout.swap(x)[0, a + 2].item(), 0)

    def test_layout_rejects_noninvolutions(self):
        with self.assertRaises(ValueError):
            FeatureLayout(2, 3, 3, 0, action_swap=[1, 2, 0])
        with self.assertRaises(ValueError):
            FeatureLayout(2, 3, 3, 2, context_swap=[1, 0], context_sign=[1, -1])

    def test_signed_context_swap(self):
        layout = FeatureLayout(2, 3, 2, 1, context_sign=[-1])
        x = torch.randn(8, layout.input_dim)
        torch.testing.assert_close(layout.swap(layout.swap(x)), x, atol=0, rtol=0)
        self.assertTrue(torch.equal(layout.swap(x)[:, -1], -x[:, -1]))

    def test_batchensemble_single_shared_weight(self):
        layer = BatchEnsembleLinear(7, 11, 4, diverse_input=True)
        self.assertEqual(tuple(layer.weight.shape), (11, 7))
        expected = 7 * 11 + 4 * (7 + 11 + 11)
        self.assertEqual(count_parameters(layer), expected)
        x = torch.randn(13, 7)
        expected_y = torch.stack([torch.nn.functional.linear(x * layer.r[k], layer.weight) * layer.s[k] + layer.bias[k] for k in range(4)], dim=1)
        torch.testing.assert_close(layer(x), expected_y)

    def test_tabm_initialization_and_branch_diversity(self):
        model = build_model("tabm", self.layout, width=19, depth=3, branches=8).eval()
        self.assertFalse(torch.equal(model.core.layers[0].r[0], model.core.layers[0].r[1]))
        self.assertTrue(torch.equal(model.core.layers[1].r, torch.ones_like(model.core.layers[1].r)))
        self.assertTrue(torch.equal(model.core.head_weight[0], model.core.head_weight[1]))
        diagnostic = branch_diagnostics(model, self.x)
        self.assertGreater(diagnostic["mean_member_std"], 1e-7)
        self.assertEqual(tuple(model.forward_members(self.x).shape), (47, 8))

    def test_mean_branch_loss_is_not_loss_of_mean(self):
        p = torch.tensor([[1.0, -1.0], [2.0, -2.0]])
        y = torch.zeros(2)
        self.assertEqual(branch_mse_loss(p, y).item(), 2.5)
        self.assertEqual(((p.mean(1) - y) ** 2).mean().item(), 0)

    def test_each_branch_receives_gradient(self):
        model = build_model("tabm", self.layout, width=19, depth=2, branches=8)
        loss = model.loss(self.x, torch.randn(len(self.x)))
        loss.backward()
        layer = model.core.layers[0]
        self.assertTrue((layer.r.grad.abs().sum(1) > 0).all())
        self.assertTrue((layer.s.grad.abs().sum(1) > 0).all())
        self.assertTrue((model.core.head_weight.grad.abs().sum(1) > 0).all())
        self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_autograd_branch_parameters_finite_difference(self):
        model = build_model("tabm", self.layout, width=7, depth=2, branches=4).double().eval()
        x = self.x[:6].double()
        target = torch.randn(6, dtype=torch.float64)
        model.loss(x, target).backward()
        param = model.core.layers[0].r
        analytical = float(param.grad[1, 2])
        eps = 1e-5
        with torch.no_grad():
            original = float(param[1, 2])
            param[1, 2] = original + eps
            high = float(model.loss(x, target))
            param[1, 2] = original - eps
            low = float(model.loss(x, target))
            param[1, 2] = original
        self.assertAlmostEqual(analytical, (high - low) / (2 * eps), delta=1e-7)

    def test_symmetry_with_unequal_role_normalizers(self):
        mean = np.linspace(-0.8, 0.7, self.layout.input_dim).astype(np.float32)
        scale = np.linspace(0.7, 1.4, self.layout.input_dim).astype(np.float32)
        for kind, branches in [("symmetric_mlp", 1), ("tabm", 1), ("tabm", 4), ("tabm", 8), ("tabm", 16), ("independent_ensemble", 4)]:
            with self.subTest(kind=kind, branches=branches):
                model = build_model(kind, self.layout, width=17, depth=2, branches=branches, mean=mean, scale=scale).eval()
                torch.testing.assert_close(model(self.x), model(self.layout.swap(self.x)), atol=0, rtol=0)

    def test_plain_mlp_does_not_force_symmetry(self):
        model = build_model("plain_mlp", self.layout).eval()
        self.assertGreater((model(self.x) - model(self.layout.swap(self.x))).abs().max().item(), 1e-5)

    def test_parameter_matched_independent_ensemble(self):
        model = build_model("tabm", self.layout, width=64, depth=3, branches=8)
        target = count_parameters(model)
        width = matching_ensemble_width(self.layout.input_dim, target, depth=3, branches=4)
        ensemble = build_model("independent_ensemble", self.layout, width=width, depth=3, branches=4)
        actual = count_parameters(ensemble)
        self.assertEqual(actual, mlp_parameter_count(self.layout.input_dim, width, 3, 4))
        self.assertLess(abs(actual - target) / target, 0.025)
        self.assertNotEqual(ensemble.core.members[0].layers[0].weight.data_ptr(), ensemble.core.members[1].layers[0].weight.data_ptr())

    def test_export_and_state_roundtrip(self):
        model = build_model("tabm", self.layout, width=17, depth=3, branches=4).eval()
        model.set_normalization(torch.randn(self.layout.input_dim), torch.rand(self.layout.input_dim) + 0.2)
        clone = build_model(**json.loads(json.dumps(model.export_config()))).eval()
        clone.load_state_dict(model.state_dict())
        torch.testing.assert_close(model(self.x), clone(self.x), rtol=0, atol=0)

    def fixture(self, kind="tabm", branches=8, signed=False, dtype=torch.float32):
        layout = self.layout if not signed else FeatureLayout(5, 4, 6, 9,
            action_swap=[0, 1, 3, 2, 4, 5], context_swap=[1, 0, 3, 2, 4, 5, 6, 7, 8],
            context_sign=[1, 1, 1, 1, 1, -1, 1, 1, 1])
        model = build_model(kind, layout, width=23, depth=3, branches=branches).to(dtype).eval()
        model.set_normalization(torch.randn(layout.input_dim), torch.rand(layout.input_dim) + 0.5)
        users, games = torch.randn(13, 5, dtype=dtype), torch.randn(17, 4, dtype=dtype)
        batch = CandidateBatch(torch.randint(13, (257,)), torch.randint(13, (257,)),
                               torch.randint(17, (257,)), torch.arange(257) % 6,
                               torch.randn(257, 9, dtype=dtype))
        return model, FactorizedPredictor(model, users, games), batch

    def test_factorization_all_architectures_and_branches(self):
        for kind, branches in [("plain_mlp", 1), ("symmetric_mlp", 1), ("tabm", 1), ("tabm", 4), ("tabm", 8), ("tabm", 16), ("independent_ensemble", 4)]:
            with self.subTest(kind=kind, branches=branches):
                _, predictor, batch = self.fixture(kind, branches)
                ordinary = predictor.predict_ordinary(batch, batch_size=37, return_members=True)
                actual = predictor.predict_members(batch, batch_size=37)
                self.assertLess((actual - ordinary).abs().max().item(), 1e-5)
                torch.testing.assert_close(actual, ordinary, atol=1e-6, rtol=1e-5)

    def test_factorization_signed_features_float64(self):
        _, predictor, batch = self.fixture(signed=True, dtype=torch.float64)
        y = predictor.predict_ordinary(batch, batch_size=29, return_members=True)
        z = predictor.predict_members(batch, batch_size=29)
        torch.testing.assert_close(y, z, atol=1e-12, rtol=1e-12)

    def test_factorization_nearly_constant_features(self):
        model, _, batch = self.fixture()
        mean = torch.full((self.layout.input_dim,), 5.0)
        scale = torch.full_like(mean, 1e-5)
        action = self.layout.slices["action"]
        mean[action] = 0
        scale[action] = 1
        model.set_normalization(mean, scale)
        users = 5 + torch.randn(13, 5) * 1e-5
        games = 5 + torch.randn(17, 4) * 1e-5
        batch.context = 5 + torch.randn(257, 9) * 1e-5
        predictor = FactorizedPredictor(model, users, games)
        torch.testing.assert_close(predictor.predict(batch), predictor.predict_ordinary(batch), atol=1e-6, rtol=1e-5)

    def test_cache_invalidation_after_model_change(self):
        model, predictor, batch = self.fixture()
        predictor.predict(batch)
        with torch.no_grad():
            model.core.layers[0].weight.add_(0.01)
        with self.assertRaises(RuntimeError):
            predictor.predict(batch)
        predictor.build_cache()
        torch.testing.assert_close(predictor.predict(batch), predictor.predict_ordinary(batch), atol=1e-6, rtol=1e-5)

    def test_dropout_cannot_use_training_cache(self):
        model, predictor, batch = self.fixture()
        model.train()
        with self.assertRaises(RuntimeError):
            predictor.predict(batch)

    def test_illegal_entity_indices_are_rejected(self):
        _, predictor, batch = self.fixture()
        batch.u[3] = -1
        with self.assertRaises(ValueError):
            predictor.predict(batch)

    def test_factorization_empty_batch_and_inconsistent_normalizer(self):
        model, predictor, batch = self.fixture()
        empty = batch.subset(slice(0, 0))
        self.assertEqual(tuple(predictor.predict(empty).shape), (0,))
        self.assertEqual(tuple(predictor.predict_ordinary(empty).shape), (0,))
        with self.assertRaises(ValueError):
            FactorizedPredictor(model, predictor.tables, mean=torch.zeros(self.layout.input_dim), scale=torch.ones(self.layout.input_dim))


if __name__ == "__main__":
    started = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ModelTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    output = {"timestamp_unix": time.time(), "torch_version": torch.__version__, "device": "cpu",
              "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
              "success": result.wasSuccessful(), "seconds": time.perf_counter() - started,
              "failure_details": [{"test": str(t), "traceback": s} for t, s in result.failures + result.errors],
              "command": "PYTHONPATH=src python tests/test_models.py"}
    dest = Path(__file__).resolve().parents[1] / "audit" / "model_functional_tests.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(output, indent=2))
    sys.exit(0 if result.wasSuccessful() else 1)
