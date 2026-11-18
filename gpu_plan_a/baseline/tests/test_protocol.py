"""Protocol tests with explicit tiny counterexamples and independent oracles.

Model/factorization-specific tests live in their separate test module. These
tests cover training-graph semantics, ranking, simulator outcomes and allocation.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
from scipy import sparse
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from togetherplay.backbone import LightGCN, normalized_graph, ranking
from togetherplay.simulator import World, market_candidates, training_candidates
from togetherplay.allocation import greedy, exact
sys.path.insert(0, str(PROJECT / "scripts"))
from verify_new_run import validate_candidates


class LightGCNProtocolTests(unittest.TestCase):
    def setUp(self):
        # User 2 and game 3 are isolated; holdout game 2 for user 0 is absent.
        self.train = sparse.csr_matrix(
            (np.ones(3, np.float32), ([0, 0, 1], [0, 1, 1])), shape=(3, 4)
        )
        self.dataset = SimpleNamespace(train=self.train, n_users=3, n_games=4)

    def test_bipartite_normalization_matches_hand_computation(self):
        actual = normalized_graph(self.dataset).to_dense().numpy()
        expected = np.zeros((7, 7), np.float32)
        # Degrees: u0=2, u1=1, g0=1, g1=2.
        expected[0, 3] = expected[3, 0] = 1 / np.sqrt(2)
        expected[0, 4] = expected[4, 0] = 1 / 2
        expected[1, 4] = expected[4, 1] = 1 / np.sqrt(2)
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-7)
        self.assertEqual(float(actual[0, 5]), 0.0)  # heldout relation absent

    def test_two_layer_lightgcn_is_layer_average_without_extra_activation(self):
        graph = normalized_graph(self.dataset)
        e0 = np.linspace(-1, 1, 21).reshape(7, 3).astype(np.float32)
        model = LightGCN(7, dim=3, layers=2)
        with torch.no_grad():
            model.embedding.weight.copy_(torch.from_numpy(e0))
            actual = model(graph).numpy()
        dense_graph = graph.to_dense().numpy()
        expected = (e0 + dense_graph @ e0 + dense_graph @ dense_graph @ e0) / 3
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(actual[2], e0[2] / 3, rtol=1e-6, atol=1e-7)

    def test_embedding_receives_nonzero_training_gradient(self):
        torch.manual_seed(17)
        model = LightGCN(7, dim=3, layers=2)
        values = model(normalized_graph(self.dataset))
        diff = torch.dot(values[0], values[3] - values[6])
        loss = torch.nn.functional.softplus(-diff)
        loss.backward()
        self.assertTrue(torch.isfinite(model.embedding.weight.grad).all())
        self.assertGreater(float(model.embedding.weight.grad.abs().sum()), 0.0)


class RankingProtocolTests(unittest.TestCase):
    @staticmethod
    def data():
        # Owned catalog 0..24; train 0,1; validation 2,24; test 3,23.
        labels = np.zeros(25, np.uint8)
        labels[[0, 1]] = 1
        labels[[2, 24]] = 2
        labels[[3, 23]] = 3
        return SimpleNamespace(
            n_users=1, n_games=25, shape=(1, 25), row=np.zeros(25, np.int32),
            game=np.arange(25), split=labels, owned=sparse.csr_matrix(np.ones((1, 25)))
        )

    def test_owned_only_recall_ndcg_and_test_excludes_validation(self):
        d = self.data()
        # Descending numeric game ID puts one target first and the other outside
        # top20 for both splits. Expected discounted numerator is exactly 1.
        ideal = 1 + 1 / np.log2(3)
        for split in (2, 3):
            metrics, rows = ranking(d, lambda users: np.tile(np.arange(25, dtype=np.float32), (len(users), 1)), split=split)
            self.assertEqual(metrics["users"], 1)
            self.assertAlmostEqual(metrics["recall20"], 0.5, places=12)
            self.assertAlmostEqual(metrics["ndcg20"], 1 / ideal, places=12)
            self.assertEqual(rows[0][0], 0)

    def test_ties_use_canonical_game_id(self):
        d = self.data()
        metrics, _ = ranking(d, lambda users: np.zeros((len(users), 25), np.float32), split=2)
        # Candidate 2 is first among tied allowed IDs, candidate 24 ranks last.
        self.assertAlmostEqual(metrics["recall20"], 0.5, places=12)
        self.assertAlmostEqual(metrics["ndcg20"], 1 / (1 + 1 / np.log2(3)), places=12)

    def test_unowned_items_cannot_displace_owned_truth(self):
        # The 26th item has overwhelming score but is unowned.
        d = self.data()
        d.shape = (1, 26)
        d.n_games = 26
        d.owned = sparse.csr_matrix(np.r_[np.ones(25), 0][None, :])
        scores = np.r_[np.arange(25, dtype=np.float32), 1e6]
        metrics, _ = ranking(d, lambda users: np.tile(scores, (len(users), 1)), split=2)
        self.assertAlmostEqual(metrics["recall20"], 0.5, places=12)
        self.assertAlmostEqual(metrics["ndcg20"], 1 / (1 + 1 / np.log2(3)), places=12)

    def test_fewer_than_twenty_eligible_items_do_not_count_masked_positions(self):
        d = SimpleNamespace(n_users=1, n_games=3, shape=(1, 3), row=np.zeros(3, np.int32),
                            game=np.arange(3), split=np.array([1, 2, 3]), owned=sparse.csr_matrix(np.ones((1, 3))))
        metrics, _ = ranking(d, lambda users: np.array([[1000, 500, -5]], np.float32), split=3)
        self.assertAlmostEqual(metrics["recall20"], 1.0)
        self.assertAlmostEqual(metrics["ndcg20"], 1.0)


def tiny_world():
    """Make a completely explicit toy world without reading a checkpoint."""
    libraries = [np.array(v, np.int32) for v in [[0, 1, 2, 3], [0, 1, 3], [0, 2, 3], [0, 1, 2]]]
    pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]], np.int32)
    shared = [np.intersect1d(libraries[x], libraries[y]) for x, y in pairs]
    d = SimpleNamespace(n_users=4, n_games=4, pairs=pairs, pair_split=np.array(["train"] * 5),
                        owned_games=lambda u: libraries[u], shared_games=lambda e: shared[e])
    w = World.__new__(World)
    w.d, w.seed = d, 17
    w.s = {"outside_option": .35, "exposure_cost": .025, "invitation_cost": .008,
           "linked_cost": .012, "feedback_rate": .85, "beta_concentration": 35}
    w.config = {"seed": 17, "simulation": w.s, "market": {"budget_fraction": .75}}
    w.taste = np.array([[1., .5], [.3, 1.], [.8, .7], [.6, .6]])
    w.taste /= np.linalg.norm(w.taste, axis=1, keepdims=True)
    w.content = np.array([[1., 0], [0, 1.], [.6, .8], [.8, .6]])
    w.role = np.array([[.8, .2, .5], [.2, .8, .6], [.4, .6, .7], [.5, .5, .5]])
    w.skill = np.array([.75, .40, .65, .55])
    w.pace = np.array([.3, .8, .5, .6])
    w.social = np.array([.75, .45, .7, .6])
    w.need = np.array([[.6, .5, .4], [.4, .7, .7], [.6, .7, .5], [.6, .5, .5]])
    w.difficulty = np.array([.5, .8, .6, .7])
    w.sync = np.array([.7, .4, .8, .5])
    w.requires_two = np.array([False, True, False, False])
    w.trust = np.array([.7, .6, .5, .8, .65])
    w.competitive = np.array([1., 0, 1., 0])
    w.quality = np.array([.9, .75, .7, .8])
    w.user_norm = w.taste.copy()
    w.game_norm = w.content.copy()
    # Observed tables are independent copies; latent trait mutation must not
    # magically change the already-observed predictor input.
    w.users = np.column_stack([w.taste, w.role + .02]).astype(np.float32)
    w.games = np.column_stack([w.content, w.need + .02]).astype(np.float32)
    return d, w


def six_actions(w, game=0):
    u = np.zeros(6, np.int32)
    v = np.array([0, 0, 1, 1, 1, 1], np.int32)
    g = np.full(6, game, np.int32)
    return {"u": u, "v": v, "g": g, "a": np.arange(6, dtype=np.int32),
            "pair": np.array([-1, -1, 0, 0, 0, 0], np.int32),
            "context": w.context(u, v, g, np.full(6, .8), np.full(6, .6),
                                 np.full(6, 1.2), np.full(6, .7), np.full(6, .2))}


class SimulationProtocolTests(unittest.TestCase):
    def setUp(self):
        self.d, self.w = tiny_world()
        self.c = six_actions(self.w)

    def test_all_families_probability_simplex_and_zero_noop(self):
        for family in ["null", "fixed", "similarity", "complement", "skill", "coordination", "conflict", "threshold"]:
            truth = self.w.truth(self.c, family)
            self.assertTrue((truth["probs"] >= 0).all())
            np.testing.assert_allclose(truth["probs"].sum(1), 1, atol=1e-7)
            self.assertEqual(float(truth["expected"][0]), 0.)
            self.assertEqual(float(truth["cost"][0]), 0.)

    def test_invitation_direction_is_not_discarded(self):
        truth = self.w.truth(self.c, "coordination")
        # Action 2 exposes u directly, action 3 exposes v directly.
        self.assertAlmostEqual(truth["acceptance_u"][2], truth["acceptance_u"][4])
        self.assertLess(truth["acceptance_v"][2], truth["acceptance_v"][4])
        self.assertLess(truth["acceptance_u"][3], truth["acceptance_u"][4])
        self.assertAlmostEqual(truth["acceptance_v"][3], truth["acceptance_v"][4])
        self.assertNotAlmostEqual(float(truth["expected"][2]), float(truth["expected"][3]), places=5)

    def test_role_exchange_preserves_total_value_and_exchanges_outputs(self):
        c = {k: value[2:].copy() for k, value in self.c.items()}
        swapped = {k: value.copy() for k, value in c.items()}
        swapped["u"], swapped["v"] = c["v"].copy(), c["u"].copy()
        swapped["a"] = np.array([0, 1, 3, 2, 4, 5])[c["a"]]
        swapped["context"] = c["context"][:, [1, 0, 3, 2, 4, 5, 6, 7, 8]]
        for family in ["null", "fixed", "similarity", "complement", "skill", "coordination", "conflict", "threshold"]:
            first = self.w.truth(c, family)
            second = self.w.truth(swapped, family)
            np.testing.assert_allclose(first["expected"], second["expected"], atol=1e-7, rtol=1e-7)
            np.testing.assert_allclose(first["joint_u"], second["joint_v"], atol=1e-7, rtol=1e-7)
            np.testing.assert_allclose(first["acceptance_u"], second["acceptance_v"], atol=1e-7, rtol=1e-7)

    def test_hidden_state_is_not_read_by_feature_matrix(self):
        before = self.w.feature_matrix(self.c).copy()
        self.w.role[:] = 0
        low = self.w.truth(self.c, "threshold")["expected"]
        self.w.role[:] = 1
        high = self.w.truth(self.c, "threshold")["expected"]
        after = self.w.feature_matrix(self.c)
        np.testing.assert_array_equal(before, after)
        self.assertGreater(float(np.max(abs(high - low))), .01)

    def test_sampling_matches_analytic_probabilities_and_expected_utility(self):
        # Six separately specified actions, 40,000 new outcomes per action.
        repetitions = 40000
        c = {key: np.repeat(value, repetitions, axis=0) for key, value in self.c.items()}
        expected = self.w.truth(self.c, "coordination")
        execution = self.w.execute(c, "coordination", seed=910117)
        for action in range(6):
            sl = slice(action * repetitions, (action + 1) * repetitions)
            states = execution["state"][sl]
            for state in range(5):
                rate = float((states == state).mean())
                probability = float(expected["probs"][action, state])
                tolerance = 6 * np.sqrt(probability * (1 - probability) / repetitions) + 2e-4
                self.assertLessEqual(abs(rate - probability), tolerance)
            values = execution["realized"][sl].astype(np.float64)
            tolerance = 6 * values.std(ddof=1) / np.sqrt(repetitions) + 2e-4
            self.assertLessEqual(abs(values.mean() - expected["expected"][action]), tolerance)
        for suffix in ["u", "v"]:
            self.assertTrue(np.isnan(execution[f"experience_{suffix}"][~execution[f"participated_{suffix}"]]).all())
        self.assertTrue(np.isnan(execution["label"][~execution["feedback_complete"]]).all())

    def test_two_person_gate_cancels_incomplete_groups(self):
        c = {key: np.repeat(value, 4000, axis=0) for key, value in six_actions(self.w, game=1).items()}
        truth = self.w.truth(c, "coordination")
        np.testing.assert_array_equal(truth["probs"][:, 1:4], 0)
        result = self.w.execute(c, "coordination", seed=177)
        self.assertTrue(np.isin(result["state"], [0, 4]).all())
        self.assertTrue(np.isnan(result["experience_u"][result["state"] == 0]).all())


class CandidateAndAllocationProtocolTests(unittest.TestCase):
    def setUp(self):
        self.d, self.w = tiny_world()
        self.market_config = {"users": 4, "games_per_edge": 3, "personal_games": 1}

    def assert_candidates_legal(self, c):
        personal = set(zip(c["u"][c["a"] == 1], c["g"][c["a"] == 1]))
        for i in range(len(c["a"])):
            u, v, g, action, pair = (int(c[key][i]) for key in ["u", "v", "g", "a", "pair"])
            self.assertIn(g, self.d.owned_games(u))
            if action >= 2:
                self.assertEqual((u, v), tuple(self.d.pairs[pair]))
                self.assertIn(g, self.d.shared_games(pair))
                if not self.w.requires_two[g]:
                    self.assertIn((u, g), personal)
                    self.assertIn((v, g), personal)
            elif action == 1:
                self.assertEqual(u, v)
                self.assertEqual(pair, -1)
                self.assertFalse(self.w.requires_two[g])

    def test_market_candidates_are_real_edges_and_personal_fallback_is_complete(self):
        c, roster = market_candidates(self.d, self.w, "train", 998, self.market_config)
        self.assertEqual(len(roster), 4)
        self.assert_candidates_legal(c)
        self.assertTrue(np.isin(c["a"], np.arange(6)).all())
        self.assertEqual(int((c["a"] == 0).sum()), len(roster))
        self.assertGreater(len(set(c["v"][(c["u"] == 0) & (c["a"] >= 2)])), 1)

    def test_training_candidates_keep_both_personal_alternatives(self):
        c = training_candidates(self.d, self.w, 50, "train", 981)
        self.assert_candidates_legal(c)
        self.assertTrue((c["a"] > 0).all())

    def audit_source(self):
        return SimpleNamespace(n_users=self.d.n_users, n_games=self.d.n_games, pairs=self.d.pairs,
                               pair_split=self.d.pair_split, mp=np.ones(self.d.n_games, bool),
                               requires_two=self.w.requires_two,
                               owns=lambda users, games: np.array([g in self.d.owned_games(u) for u, g in zip(users, games)]))

    def test_independent_guard_rejects_forged_friendship(self):
        c, roster = market_candidates(self.d, self.w, "train", 998, self.market_config)
        validate_candidates(c, roster, self.audit_source())
        i = np.flatnonzero(c["a"] >= 2)[0]
        c["pair"][i] = (c["pair"][i] + 1) % len(self.d.pairs)
        with self.assertRaisesRegex(AssertionError, "forged/misaligned friendship"):
            validate_candidates(c, roster, self.audit_source())

    def test_independent_guard_rejects_unowned_game(self):
        c, roster = market_candidates(self.d, self.w, "train", 998, self.market_config)
        i = np.flatnonzero((c["u"] == 1) & (c["a"] == 1))[0]
        c["g"][i] = 2  # user1 owns only games0,1,3
        with self.assertRaisesRegex(AssertionError, "not owned"):
            validate_candidates(c, roster, self.audit_source())

    def test_independent_guard_detects_unfair_personal_candidate_pool(self):
        c, roster = market_candidates(self.d, self.w, "train", 998, self.market_config)
        i = np.flatnonzero((c["a"] >= 2) & ~self.w.requires_two[c["g"]])[0]
        remove = (c["a"] == 1) & (c["u"] == c["u"][i]) & (c["g"] == c["g"][i])
        check = {key: value[~remove] for key, value in c.items()}
        with self.assertRaisesRegex(AssertionError, "lack same-game personal fallback"):
            validate_candidates(check, roster, self.audit_source())

    def test_seen_pair_regime_restricts_actual_edges(self):
        allowed = np.array([0, 1, 2])
        c, roster = market_candidates(self.d, self.w, "train", 401, self.market_config, allowed_pair_ids=allowed)
        self.assertTrue(np.isin(c["pair"][c["a"] >= 2], allowed).all())

    def test_milp_finds_non_greedy_combination_without_user_conflict(self):
        c = {"u": np.array([0, 0, 1]), "v": np.array([1, 2, 3]), "a": np.array([4, 4, 4])}
        scores = np.array([.9, .8, .8])
        fast = greedy(c, scores, budget=4)
        best, metadata = exact(c, scores, budget=4)
        np.testing.assert_array_equal(fast, [0])
        self.assertEqual(set(best.tolist()), {1, 2})
        self.assertTrue(metadata["success"])
        self.assertAlmostEqual(metadata["objective"], 1.6)

    def test_personal_mode_and_budget_have_explicit_meaning(self):
        c = {"u": np.array([0, 0, 1, 2]), "v": np.array([1, 0, 1, 2]), "a": np.array([5, 1, 1, 0])}
        scores = np.array([1., .4, .3, 99.])
        ids = greedy(c, scores, budget=1, mode="personal")
        np.testing.assert_array_equal(ids, [1])
        ids, _ = exact(c, scores, budget=1, mode="personal")
        np.testing.assert_array_equal(ids, [1])
        ids = greedy(c, scores, budget=0)
        self.assertEqual(len(ids), 0)

    def test_strict_additive_control_has_no_extra_milp_value(self):
        c, _ = market_candidates(self.d, self.w, "train", 188, self.market_config)
        keep = (c["a"] == 1) | ((c["a"] == 4) & ~self.w.requires_two[c["g"]])
        c = {key: value[keep] for key, value in c.items()}
        rng = np.random.default_rng(701)
        single_values = {(int(u), int(g)): float(value) for u, g, value in zip(c["u"][c["a"] == 1], c["g"][c["a"] == 1], rng.uniform(-.2, .8, (c["a"] == 1).sum()))}
        scores = np.array([single_values[(int(u), int(g))] + (single_values[(int(v), int(g))] if a == 4 else 0.) for u, v, g, a in zip(c["u"], c["v"], c["g"], c["a"])])
        singles, info_s = exact(c, scores, budget=3, mode="personal")
        combined, info_c = exact(c, scores, budget=3, mode="joint")
        self.assertTrue(info_s["success"] and info_c["success"])
        self.assertAlmostEqual(scores[singles].sum(), scores[combined].sum(), places=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
