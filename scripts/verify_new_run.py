#!/usr/bin/env python3
"""Independent audit of new-run artifacts; does not import metric aggregators.

Saved candidate arrays are authoritative inputs to independent utility and
ranking recomputation. Model replay is separately labelled as replay, while the
strict additive control has a closed-form optimum independent of the MILP code.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import re
import sys
import time
import unittest
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
EXPOSURES = np.array([0, 1, 1, 1, 2, 2], np.int64)
AUDIT_OUTPUT = None


def audit_file(root, name):
    directory = Path(AUDIT_OUTPUT) if AUDIT_OUTPUT is not None else Path(root) / "audit"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    def convert(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v).__name__)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert), encoding="utf-8")


def check(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def close(actual, expected, message, atol=1e-10, rtol=1e-9):
    check(np.isclose(actual, expected, atol=atol, rtol=rtol), f"{message}: {actual} != {expected}")


class Source:
    def __init__(self, root=PROJECT):
        self.root = Path(root)
        p = self.root / "data/dense_capped2000"
        with np.load(p / "interactions.npz", allow_pickle=False) as z:
            self.ptr, self.game, self.split = z["indptr"], z["game_index"], z["positive_split"]
            self.minutes, self.shape = z["playtime_forever"], tuple(z["shape"])
        self.n_users, self.n_games = self.shape
        self.rows = np.repeat(np.arange(self.n_users, dtype=np.int64), np.diff(self.ptr))
        self.keys = self.rows * self.n_games + self.game
        self.friends = pd.read_csv(p / "friendships.csv.gz")
        self.pairs = self.friends[["user_u", "user_v"]].to_numpy(np.int64)
        self.pair_split = self.friends.pair_split.to_numpy()
        with np.load(p / "pair_games.npz", allow_pickle=False) as z:
            self.pair_ptr, self.pair_games = z["indptr"], z["game_index"]
        self.games = pd.read_csv(self.root / "data/games.csv.gz")
        self.mp = self.games.multiplayer_tag_proxy.to_numpy(bool)
        with np.load(self.root / "data/observable_features.npz", allow_pickle=False) as z:
            self.observable_users, self.observable_games = z["users"], z["games"]
        self.requires_two = self.observable_games[:, -1] > .5

    def owns(self, users, games):
        keys = np.asarray(users, np.int64) * self.n_games + np.asarray(games, np.int64)
        positions = np.searchsorted(self.keys, keys)
        valid = positions < len(self.keys)
        valid[valid] &= self.keys[positions[valid]] == keys[valid]
        return valid

    def shared(self, edge):
        return self.pair_games[self.pair_ptr[edge]:self.pair_ptr[edge + 1]]


def validate_candidates(c, roster, source, regime=None, observed_pairs=None):
    u, v, g, a, pairs = [np.asarray(c[k]) for k in ["u", "v", "g", "a", "pair"]]
    n = len(a)
    check(all(x.shape == (n,) for x in [u, v, g, pairs]), "Candidate scalar arrays must align")
    check(c["context"].shape == (n, 9) and np.isfinite(c["context"]).all(), "Candidate context shape/finite")
    check(np.isin(a, np.arange(6)).all(), "Unknown recommendation action")
    check(len(np.unique(roster)) == len(roster), "Repeated user in market roster")
    check(np.isin(u, roster).all() and np.isin(v, roster).all(), "Candidate user not in roster")
    check((u >= 0).all() and (v >= 0).all() and (u < source.n_users).all() and (v < source.n_users).all(), "User index bounds")
    check((g >= 0).all() and (g < source.n_games).all(), "Game index bounds")
    check(source.owns(u, g).all(), "Game is not owned by the first player")
    joint = a >= 2
    check((u[joint] != v[joint]).all(), "Self-friend cannot be a group activity")
    check(((pairs[joint] >= 0) & (pairs[joint] < len(source.pairs))).all(), "Invalid friendship index")
    actual_pair = np.sort(np.column_stack([u[joint], v[joint]]), axis=1)
    check(np.array_equal(actual_pair, source.pairs[pairs[joint]]), "Group activity has a forged/misaligned friendship")
    check(source.owns(v[joint], g[joint]).all() and source.mp[g[joint]].all(), "Illegal common multiplayer candidate")
    individual = a == 1
    check((u[~joint] == v[~joint]).all() and (pairs[~joint] == -1).all(), "Personal/no-op role convention")
    check(not source.requires_two[g[individual]].any(), "Two-person-only game entered individual fallback")
    personal_codes = np.unique(u[individual].astype(np.int64) * source.n_games + g[individual])
    eligible_group = joint & ~source.requires_two[g]
    required_fallback = np.r_[u[eligible_group].astype(np.int64) * source.n_games + g[eligible_group],
                              v[eligible_group].astype(np.int64) * source.n_games + g[eligible_group]]
    check(np.isin(required_fallback, personal_codes).all(), "Joint candidates lack same-game personal fallback")
    check(((c["context"][:, :2] >= 0) & (c["context"][:, :2] <= 1)).all(), "Invalid availability probability")
    if regime == "A":
        check((source.pair_split[pairs[joint]] == "train").all(), "A contains a non-training pair")
        check(observed_pairs is not None and np.isin(pairs[joint], observed_pairs).all(), "A contains a pair with no observed training activity")
    elif regime == "B":
        check((source.pair_split[pairs[joint]] == "test").all(), "B contains training/validation pair feedback")
        check(observed_pairs is not None and not np.isin(pairs[joint], observed_pairs).any(), "B pair leaked into training feedback")
    return {"candidates": n, "group_candidates": int(joint.sum()), "individual_candidates": int(individual.sum()),
            "fallback_obligations_checked": int(len(required_fallback)), "users": len(roster)}


def independent_greedy(c, predictions, budget, alpha, penalty, mode):
    """Separate sorting/selection implementation for replay, not imported code."""
    values = [float(x) - (penalty if action >= 2 else 0.) for x, action in zip(predictions, c["a"])]
    fixed = {}
    if mode == "fixed_partner":
        for x, y, action in zip(c["u"], c["v"], c["a"]):
            if action >= 2:
                for first, other in [(int(x), int(y)), (int(y), int(x))]:
                    if first not in fixed or other < fixed[first]:
                        fixed[first] = other
    options = []
    for i, (x, y, action, value) in enumerate(zip(c["u"], c["v"], c["a"], values)):
        legal = action != 0 and math.isfinite(value) and value > 0
        if mode == "personal":
            legal &= action == 1
        elif mode == "fixed_partner" and action >= 2:
            legal &= fixed.get(int(x)) == y and fixed.get(int(y)) == x
        elif mode == "invite_only":
            legal &= action < 4
        elif mode == "double_only":
            legal &= action not in [2, 3]
        if legal:
            options.append((-(value / max(int(EXPOSURES[action]), 1) ** alpha), i))
    options.sort()
    chosen, used, consumed = [], set(), 0
    for _, i in options:
        members = {int(c["u"][i])}
        if c["a"][i] >= 2:
            members.add(int(c["v"][i]))
        cost = int(EXPOSURES[c["a"][i]])
        if not members.intersection(used) and consumed + cost <= budget:
            chosen.append(i)
            used.update(members)
            consumed += cost
    return np.array(chosen, np.int32)


def validate_selection(c, ids, budget):
    check(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer), "Selection must be integer indices")
    check(((ids >= 0) & (ids < len(c["a"]))).all() and len(np.unique(ids)) == len(ids), "Invalid/repeated selected candidate")
    check((c["a"][ids] > 0).all(), "No-op should be represented by leaving a user unmatched")
    participants = []
    for i in ids:
        participants.append(int(c["u"][i]))
        if c["a"][i] >= 2:
            participants.append(int(c["v"][i]))
    check(len(participants) == len(set(participants)), "Selected users participate in conflicting activities")
    cost = sum(int(EXPOSURES[c["a"][i]]) for i in ids)
    check(cost <= budget, "Selected exposures exceed budget")
    return {"actions": len(ids), "users": len(participants), "exposures": cost,
            "joint_actions": sum(int(c["a"][i] >= 2) for i in ids)}


def run_protocol_tests(root):
    started = time.perf_counter()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern="test_protocol.py")
    outcome = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    text = stream.getvalue()
    audit_file(root, "protocol_test_run.log").write_text(text)
    result = {"status": "PASS" if outcome.wasSuccessful() else "FAIL", "tests_run": outcome.testsRun,
              "failures": [str(case) for case, _ in outcome.failures], "errors": [str(case) for case, _ in outcome.errors],
              "skipped": [str(case) for case, _ in outcome.skipped], "elapsed_seconds": time.perf_counter() - started,
              "monte_carlo": {"actions": 6, "samples_per_action": 40000, "world": "explicit toy world", "seed": 910117},
              "source_sha256": {name: digest(root / "src/togetherplay" / name) for name in ["backbone.py", "simulator.py", "allocation.py"]}}
    write_json(audit_file(root, "protocol_tests.json"), result)
    check(outcome.wasSuccessful(), text)
    return result


def verify_backbone(root):
    import torch
    started = time.perf_counter()
    inventory = pd.read_csv(root / "audit/data_files.csv")
    original_hashes = {row.path: row.sha256 for row in inventory.itertuples(index=False) if row.group == "dense_release"}
    active_paths = ["data/game_mapping.csv", "data/games.csv.gz"] + [
        "data/dense_capped2000/" + name for name in ["users.csv", "friendships.csv.gz", "interactions.npz", "pair_games.npz", "audit.json"]
    ]
    for path in active_paths:
        check(digest(root / path) == original_hashes[path], f"Active dataset differs from source-reconciled original: {path}")
    p = root / "data/dense_capped2000"
    with np.load(p / "interactions.npz", allow_pickle=False) as z:
        ptr, game, split, shape, minutes = z["indptr"], z["game_index"], z["positive_split"], tuple(z["shape"]), z["playtime_forever"]
    rows = np.repeat(np.arange(shape[0]), np.diff(ptr))
    train = split == 1
    check(int(train.sum()) == 1363989, "New backbone training graph differs from independently audited source")
    keep_keys = rows[train] * shape[1] + game[train]
    withheld_keys = rows[split >= 2] * shape[1] + game[split >= 2]
    check(not np.intersect1d(keep_keys, withheld_keys, assume_unique=True).size, "Training graph contains heldout positives")
    check((minutes[train] > 0).all(), "Training graph contains zero-time edges")
    f = np.load(root / "data/train_features.npz", allow_pickle=False)
    cnt = np.bincount(rows[train], minlength=shape[0])
    total = np.bincount(rows[train], weights=np.log1p(minutes[train]), minlength=shape[0])
    np.testing.assert_allclose(f["user_stats"][:, 0], np.log1p(cnt) / 8, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(f["user_stats"][:, 1], total / cnt / 10, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(f["user_stats"][:, 2], np.log1p(np.diff(ptr)) / 8, rtol=1e-6, atol=1e-7)
    popularity = np.bincount(game[train], minlength=shape[1]).astype(np.float32)
    np.testing.assert_array_equal(popularity, np.load(root / "checkpoints/backbone/popularity.npy", allow_pickle=False))
    np.testing.assert_allclose(f["game_stats"][:, 7], np.log1p(popularity) / 9, rtol=1e-6, atol=1e-7)

    frozen = json.loads((root / "audit/backbone_selection_frozen.json").read_text())
    selected = frozen["selected"]
    checkpoint = torch.load(root / selected["checkpoint"], map_location="cpu", weights_only=True)
    embedding0 = checkpoint["state_dict"]["embedding.weight"].detach().numpy()
    left, right = rows[train], game[train] + shape[0]
    arows, acols = np.r_[left, right], np.r_[right, left]
    degrees = np.bincount(arows, minlength=sum(shape)).astype(np.float32)
    adjacency = sparse.csr_matrix((1 / np.sqrt(degrees[arows] * degrees[acols]), (arows, acols)), shape=(sum(shape), sum(shape)))
    accumulated, propagated = embedding0.copy(), embedding0.copy()
    for _ in range(checkpoint["layers"]):
        propagated = adjacency @ propagated
        accumulated += propagated
    expected_embedding = accumulated / (checkpoint["layers"] + 1)
    with np.load(root / "checkpoints/backbone/embeddings.npz", allow_pickle=False) as z:
        le_users, le_games = z["users"], z["games"]
    stored_embedding = np.r_[le_users, le_games]
    embedding_error = float(np.max(abs(expected_embedding - stored_embedding)))
    check(embedding_error <= 1e-6, f"LightGCN checkpoint-to-embedding replay mismatch: {embedding_error}")

    svd_path = root / "checkpoints/backbone/svd_embeddings.npz"
    with np.load(svd_path, allow_pickle=False) as z:
        # Named-key convention is accepted explicitly, never guessed by shape.
        if {"users", "components"}.issubset(z.files):
            svd_users, svd_items = z["users"], z["components"]
        elif {"users", "games"}.issubset(z.files):
            svd_users, svd_items = z["users"], z["games"].T
        elif {"u", "v"}.issubset(z.files):
            svd_users, svd_items = z["u"], z["v"]
        else:
            raise AssertionError(f"Unknown SVD keys: {z.files}")
    results, detail = [], []
    totals = defaultdict(lambda: [0., 0., 0])
    for name in ["LightGCN", "Popularity", "TruncatedSVD"]:
        for start in range(0, shape[0], 64):
            user_ids = np.arange(start, min(start + 64, shape[0]))
            if name == "LightGCN":
                scores = le_users[user_ids] @ le_games.T
            elif name == "Popularity":
                scores = np.tile(popularity, (len(user_ids), 1))
            else:
                scores = svd_users[user_ids] @ svd_items
            scores = np.asarray(scores, np.float32)
            for j, user in enumerate(user_ids):
                owned = game[ptr[user]:ptr[user + 1]]
                labels = split[ptr[user]:ptr[user + 1]]
                for target_split in [2, 3]:
                    eligible = owned[(labels != 1) & ((labels != 2) if target_split == 3 else True)]
                    targets = set(owned[labels == target_split].tolist())
                    check(len(targets) > 0, "Ranking user has no target")
                    order = np.lexsort((eligible, -scores[j, eligible]))
                    top = eligible[order[:20]]
                    hits = [1. if int(item) in targets else 0. for item in top]
                    recall = sum(hits) / len(targets)
                    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
                    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(20, len(targets))))
                    ndcg = dcg / ideal
                    accum = totals[(name, target_split)]
                    accum[0] += recall; accum[1] += ndcg; accum[2] += 1
                    detail.append({"model": name, "split": target_split, "user": int(user), "recall20": recall, "ndcg20": ndcg})
    recorded = pd.read_csv(root / "results/backbone_metrics.csv").set_index(["model", "split"])
    for (name, target_split), (recall_sum, ndcg_sum, count) in sorted(totals.items()):
        values = {"model": name, "split": target_split, "users": count, "recall20": recall_sum / count, "ndcg20": ndcg_sum / count}
        row = recorded.loc[(name, target_split)]
        close(values["recall20"], row.recall20, f"{name}/{target_split} Recall@20")
        close(values["ndcg20"], row.ndcg20, f"{name}/{target_split} NDCG@20")
        check(count == int(row.users), "Ranking denominator mismatch")
        results.append(values)
    pd.DataFrame(detail).to_csv(audit_file(root, "new_backbone_independent_rows.csv.gz"), index=False, compression="gzip")
    pd.DataFrame(results).to_csv(audit_file(root, "new_backbone_independent_metrics.csv"), index=False)
    report = {"status": "PASS", "scope": "Independent owned-catalog ranking from saved model parameters and direct dataset arrays; no production ranking function imported.",
              "active_data_files_matched_to_source_sha256": len(active_paths),
              "training_edges": int(train.sum()), "withheld_overlap": 0, "embedding_replay_max_abs_error": embedding_error,
              "user_metric_rows_recomputed": len(detail), "aggregate_rows_recomputed": len(results), "results": results,
              "elapsed_seconds": time.perf_counter() - started}
    write_json(audit_file(root, "new_backbone_independent.json"), report)
    return report


def strict_additive_controls(root, source, config):
    from togetherplay.allocation import exact
    started = time.perf_counter()
    rng = np.random.default_rng(20261104)
    adjacency = [[] for _ in range(source.n_users)]
    for edge, (u, v) in enumerate(source.pairs):
        adjacency[u].append((int(v), edge)); adjacency[v].append((int(u), edge))
    records = []
    for market in range(20):
        anchor = int(rng.integers(source.n_users))
        neighbours = adjacency[anchor]
        take = rng.choice(len(neighbours), min(5, len(neighbours)), replace=False)
        roster = sorted([anchor] + [neighbours[i][0] for i in take])
        roster_set = set(roster)
        pair_ids = sorted({edge for u in roster for v, edge in adjacency[u] if v in roster_set})
        solo_set, group_rows = set(), []
        for edge in pair_ids:
            possible = source.shared(edge)
            possible = possible[~source.requires_two[possible]]
            for g in rng.choice(possible, min(2, len(possible)), replace=False):
                u, v = source.pairs[edge]
                solo_set.add((int(u), int(g))); solo_set.add((int(v), int(g)))
                group_rows.append((int(u), int(v), int(g), 4, edge))
        for u in roster:
            own = source.game[source.ptr[u]:source.ptr[u + 1]]
            legal = own[~source.requires_two[own]]
            if len(legal):
                solo_set.add((u, int(rng.choice(legal))))
        solo_values = {item: float(rng.uniform(-.2, .9)) for item in sorted(solo_set)}
        candidate_rows = [(u, u, g, 1, -1) for u, g in sorted(solo_set)] + group_rows
        array = np.asarray(candidate_rows, np.int32)
        c = {key: array[:, i] for i, key in enumerate(["u", "v", "g", "a", "pair"])}
        scores = np.array([solo_values[(u, g)] + (solo_values[(v, g)] if action == 4 else 0.)
                           for u, v, g, action, _ in candidate_rows])
        budget = int(.75 * len(roster))
        per_user_best = [max([0.] + [value for (x, _), value in solo_values.items() if x == user]) for user in roster]
        # With unit exposure per individual and at most one action per user, the
        # strict-additive optimum is exactly the largest B positive user values.
        closed_form = sum(sorted(per_user_best, reverse=True)[:budget])
        individual, si = exact(c, scores, budget, mode="personal")
        combined, sj = exact(c, scores, budget, mode="joint")
        validate_selection(c, individual, budget); validate_selection(c, combined, budget)
        check(si["success"] and sj["success"], "Strict control MILP did not establish optimum")
        solo_total, combined_total = float(scores[individual].sum()), float(scores[combined].sum())
        close(solo_total, closed_form, "Personal MILP versus analytic optimum", atol=1e-8)
        close(combined_total, closed_form, "Group MILP versus analytic optimum", atol=1e-8)
        records.append({"market": market, "anchor": anchor, "users": len(roster), "real_friend_pairs": len(pair_ids),
                        "candidates": len(scores), "budget": budget, "personal_optimum": solo_total, "joint_optimum": combined_total,
                        "closed_form_optimum": closed_form, "absolute_difference": abs(solo_total - combined_total)})
    pd.DataFrame(records).to_csv(audit_file(root, "strict_additive_control_markets.csv"), index=False)
    report = {"status": "PASS", "markets": len(records), "seed": 20261104,
              "maximum_absolute_difference": max(r["absolute_difference"] for r in records),
              "tolerance": 1e-8, "real_friend_edges_used": True,
              "definition": "Pair action is a=4 only, utility exactly equals two corresponding individual utilities, exposure cost2=1+1, identical participants; no single-invite economy or two-person-only games.",
              "independent_optimum": "Sum of largest budget positive per-user best individual values; checked against both production MILP solves.",
              "is_synthetic_software_control_not_empirical_gain": True, "elapsed_seconds": time.perf_counter() - started}
    write_json(audit_file(root, "strict_additive_control.json"), report)
    return report


def verify_training_logs(root, source, config):
    records, observed = [], {}
    for family in config["families"]:
        folder = root / "data/simulation" / family
        with np.load(folder / "training.npz", allow_pickle=False) as z:
            a, pair = z["a"], z["pair"]
            complete, labels, weights = z["feedback_complete"], z["label"], z["weight"]
            check(np.isfinite(labels[complete]).all() and np.isnan(labels[~complete]).all(), "Feedback missingness mask")
            check((source.pair_split[pair[a >= 2]] == "train").all(), "Training activity has heldout pair")
            count_participants = z["participated_u"].astype(int) + z["participated_v"].astype(int)
            rate = config["simulation"]["feedback_rate"]
            np.testing.assert_allclose(weights, rate ** (-count_participants), rtol=1e-6, atol=1e-7)
            for suffix in ["u", "v"]:
                check(np.isnan(z[f"experience_{suffix}"][~z[f"participated_{suffix}"]]).all(), "Unplayed experience is not missing")
            actual_seen = np.unique(pair[complete & (pair >= 0)])
            saved_seen = np.load(folder / "observed_train_pairs.npy", allow_pickle=False)
            check(np.array_equal(actual_seen, saved_seen), "Observed-pair index differs from complete training feedback")
            observed[family] = saved_seen
            training_events, feedback_rows = len(a), int(complete.sum())
        with np.load(folder / "validation.npz", allow_pickle=False) as z:
            check((source.pair_split[z["pair"][z["a"] >= 2]] == "validation").all(), "Prediction validation pair leakage")
            check(np.isfinite(z["expected"]).all(), "Invalid validation ground truth")
        frozen = json.loads((root / f"audit/selection_{family}.json").read_text())
        check(frozen["config_sha256"] == digest(root / "configs/cpu_rebuild.json"), "Configuration changed after model selection")
        check(frozen["training_events"] == training_events and frozen["complete_feedback_rows"] == feedback_rows and frozen["training_pair_count"] == len(saved_seen), "Frozen training counts do not match logs")
        for name, model in frozen["models"].items():
            check(digest(root / model["checkpoint"]) == model["sha256"], f"Frozen checkpoint changed: {family}/{name}")
        records.append({"family": family, "training_events": training_events, "complete_feedback_rows": feedback_rows, "observed_pairs": len(saved_seen)})
    frozen_all = json.loads((root / "audit/all_models_frozen_before_test.json").read_text())
    for family, expected_hash in frozen_all["selections"].items():
        check(digest(root / f"audit/selection_{family}.json") == expected_hash, "Selection changed after global freeze")
    for path, expected_hash in frozen_all.get("frozen_artifacts", {}).items():
        check(digest(root / path) == expected_hash, f"Frozen artifact changed after final pre-test freeze: {path}")
    write_json(audit_file(root, "new_training_log_verification.json"), {"status": "PASS", "families": records})
    return observed


def verify_markets(root, source, config):
    started = time.perf_counter()
    observed = verify_training_logs(root, source, config)
    selections = {family: json.loads((root / f"audit/selection_{family}.json").read_text()) for family in config["families"]}
    # The mechanism named "null" is an identifier, never a missing value.
    saved = pd.read_csv(root / "results/market_metrics.csv", keep_default_na=False).set_index(["family", "regime", "market", "method"])
    saved_errors = pd.read_csv(root / "results/prediction_error_sums.csv", keep_default_na=False).set_index(["family", "regime", "market", "model"])
    recomputed, error_rows, coverage_rows = [], [], []
    counts = defaultdict(int)
    max_error_delta = 0.
    paths = sorted((root / "results/predictions").glob("*.npz"))
    expected_files = len(config["families"]) * 2 * config["market"]["test_markets_per_regime"]
    check(len(paths) == expected_files, "Incomplete/extra test market archive set")
    for path in paths:
        match = re.fullmatch(r"(.+)_([AB])_market(\d+)\.npz", path.name)
        check(match is not None, "Unrecognized prediction archive filename")
        family, regime, market_id = match.group(1), match.group(2), int(match.group(3))
        check(family in config["families"] and 0 <= market_id < config["market"]["test_markets_per_regime"], "Unexpected market identity")
        with np.load(path, allow_pickle=False) as z:
            c = {key: z[key] for key in ["u", "v", "g", "a", "pair", "context"]}
            roster, expected, realized, state = z["roster"], z["expected"], z["realized"], z["state"]
            check(np.isfinite(expected).all() and np.isfinite(realized).all(), "Nonfinite test utility")
            check(np.isin(state, [0, 1, 2, 3, 4]).all(), "Invalid participation state")
            checked = validate_candidates(c, roster, source, regime, observed[family])
            for name, value in checked.items():
                counts[name] += value
            counts["markets"] += 1
            check(int((c["a"] == 0).sum()) == len(roster), "Missing explicit no-recommendation options")
            np.testing.assert_allclose(expected[c["a"] == 0], 0, atol=1e-8)
            costs = EXPOSURES[c["a"]] * config["simulation"]["exposure_cost"] + np.isin(c["a"], [2, 3]) * config["simulation"]["invitation_cost"] + (c["a"] == 5) * config["simulation"]["linked_cost"]
            np.testing.assert_allclose(realized[state == 0], -costs[state == 0], atol=1e-7, rtol=1e-6)
            check(np.isin(state[source.requires_two[c["g"]]], [0, 4]).all(), "Two-person activity executed without both participants")
            budget = int(config["market"]["budget_fraction"] * len(roster))
            frozen = selections[family]
            model_names = frozen["models"].keys()
            check({key[5:] for key in z.files if key.startswith("pred_")} == set(model_names), "Models did not share one recorded candidate pool")
            neighbours = {int(u): set() for u in roster}
            for u, v in np.unique(np.column_stack([c["u"][c["a"] >= 2], c["v"][c["a"] >= 2]]), axis=0):
                neighbours[int(u)].add(int(v)); neighbours[int(v)].add(int(u))
            coverage_rows.append({"family": family, "regime": regime, "market": market_id, "users": len(roster),
                                  "users_with_two_plus_candidates": sum(len(v) >= 2 for v in neighbours.values()),
                                  "users_with_no_partner": sum(len(v) == 0 for v in neighbours.values())})
            selected_methods = [key[9:] for key in z.files if key.startswith("selected_")]
            expected_methods = set(model_names) | {"personal_only", "fixed_partner", "invite_only", "double_only", "milp", "no_recommendation", "oracle"}
            check(set(selected_methods) == expected_methods, "Missing recommendation baseline in saved market")
            for method in selected_methods:
                ids = z["selected_" + method]
                actual = validate_selection(c, ids, budget)
                counts["action_records_checked"] += actual["actions"]
                counts["allocation_records_checked"] += 1
                expected_sum = math.fsum(float(expected[i]) for i in ids)
                realized_sum = math.fsum(float(realized[i]) for i in ids)
                row = saved.loc[(family, regime, market_id, method)]
                close(expected_sum, row.expected_sum, "Market expected utility sum")
                close(realized_sum, row.realized_sum, "Market realized utility sum")
                check(int(row.users) == len(roster) and int(row.candidates) == len(c["a"]) and int(row.budget) == budget, "Market denominator/candidate/budget mismatch")
                for name in ["actions", "exposures", "joint_actions"]:
                    check(actual[name] == int(row[name]), f"Recorded {name} mismatch")
                if "assigned_users" in row.index:
                    check(actual["users"] == int(row.assigned_users), "Assigned participant count mismatch")
                if method == "no_recommendation":
                    check(len(ids) == 0, "No recommendation baseline selected an action")
                elif method not in ["milp", "oracle"]:
                    name = method if method in model_names else frozen["selected_tabm"]
                    mode = {"personal_only": "personal", "fixed_partner": "fixed_partner", "invite_only": "invite_only", "double_only": "double_only"}.get(method, "joint")
                    policy = frozen["models"][name]["validation_policy"]
                    independent_ids = independent_greedy(c, z["pred_" + name], budget, policy["alpha"], policy["penalty"], mode)
                    check(np.array_equal(ids, independent_ids), f"Independent deterministic greedy replay differs: {path.name}/{method}")
                    counts["greedy_replays_checked"] += 1
                if str(row.milp_success).strip().lower() == "true" and method == "oracle":
                    for baseline in selected_methods:
                        other = z["selected_" + baseline]
                        check(math.fsum(float(expected[i]) for i in other) <= expected_sum + 1e-5, "A feasible strategy exceeded certified oracle objective")
                recomputed.append({"family": family, "regime": regime, "market": market_id, "method": method,
                                   "users": len(roster), "candidates": len(c["a"]), "budget": budget,
                                   "expected_sum": expected_sum, "realized_sum": realized_sum, "actions": actual["actions"],
                                   "exposures": actual["exposures"], "joint_actions": actual["joint_actions"]})
            for name in model_names:
                values = z["pred_" + name]
                check(values.shape == expected.shape and np.isfinite(values).all(), "Nonfinite/misaligned predictions")
                np.testing.assert_array_equal(values[c["a"] == 0], 0)
                # No recommendation has known utility zero and is not a learned
                # recommendation target; all models use the identical a>0 mask.
                active = c["a"] > 0
                difference = (values.astype(np.float64) - expected.astype(np.float64))[active]
                ae = math.fsum(abs(float(value)) for value in difference)
                se = math.fsum(float(value) ** 2 for value in difference)
                row = saved_errors.loc[(family, regime, market_id, name)]
                close(ae, row.sum_abs_error, "Independent absolute prediction error sum", atol=1e-5, rtol=2e-7)
                close(se, row.sum_sq_error, "Independent squared prediction error sum", atol=1e-5, rtol=2e-7)
                max_error_delta = max(max_error_delta, abs(ae - row.sum_abs_error), abs(se - row.sum_sq_error))
                check(len(difference) == int(row.rows), "Prediction error denominator mismatch")
                error_rows.append({"family": family, "regime": regime, "market": market_id, "model": name,
                                   "rows": len(difference), "sum_abs_error": ae, "sum_sq_error": se})
        if counts["markets"] % 160 == 0:
            print("Independently verified test markets", counts["markets"], flush=True)

    totals = defaultdict(lambda: defaultdict(float))
    for row in recomputed:
        group = totals[(row["family"], row["regime"], row["method"])]
        for key in ["users", "expected_sum", "realized_sum", "joint_actions", "exposures"]:
            group[key] += row[key]
        group["markets"] += 1
    main = pd.read_csv(root / "results/main_comparison.csv", keep_default_na=False).set_index(["family", "regime", "method"])
    check(len(main) == len(totals), "Main table has missing/extra method rows")
    main_rows = []
    for key, values in sorted(totals.items()):
        recorded = main.loc[key]
        expected_ratio, realized_ratio = values["expected_sum"] / values["users"], values["realized_sum"] / values["users"]
        close(expected_ratio, recorded.expected_net_per_user, "Main expected utility per actual user opportunity")
        close(realized_ratio, recorded.realized_net_per_user, "Main realized utility per actual user opportunity")
        close(values["exposures"] / values["markets"], recorded.mean_exposures, "Mean exposure use")
        check(values["markets"] == recorded.markets and values["users"] == recorded.users and values["joint_actions"] == recorded.joint_actions, "Main aggregate counts differ")
        main_rows.append(dict(zip(["family", "regime", "method"], key), expected_net_per_user=expected_ratio, realized_net_per_user=realized_ratio, markets=int(values["markets"]), users=int(values["users"])))
    prediction_totals = defaultdict(lambda: [0., 0., 0])
    for row in error_rows:
        value = prediction_totals[(row["family"], row["regime"], row["model"])]
        value[0] += row["sum_abs_error"]; value[1] += row["sum_sq_error"]; value[2] += row["rows"]
    metrics = pd.read_csv(root / "results/prediction_metrics.csv", keep_default_na=False).set_index(["family", "regime", "model"])
    error_metrics = []
    for key, (ae, se, n) in sorted(prediction_totals.items()):
        mae, rmse = ae / n, math.sqrt(se / n)
        row = metrics.loc[key]
        close(mae, row.mae, "Aggregate MAE", atol=1e-8, rtol=1e-7)
        close(rmse, row.rmse, "Aggregate RMSE", atol=1e-8, rtol=1e-7)
        check(n == row.rows, "Aggregate prediction denominator")
        error_metrics.append(dict(zip(["family", "regime", "model"], key), rows=n, mae=mae, rmse=rmse))
    contrast_count = 0
    contrasts = pd.read_csv(root / "results/paired_contrasts.csv", keep_default_na=False)
    for contrast in contrasts.itertuples(index=False):
        a = sorted([r for r in recomputed if r["family"] == contrast.family and r["regime"] == contrast.regime and r["method"] == contrast.method], key=lambda r: r["market"])
        b = sorted([r for r in recomputed if r["family"] == contrast.family and r["regime"] == contrast.regime and r["method"] == contrast.baseline], key=lambda r: r["market"])
        check([r["market"] for r in a] == [r["market"] for r in b], "Unpaired contrast markets")
        difference = np.array([x["expected_sum"] - y["expected_sum"] for x, y in zip(a, b)])
        denominators = np.array([r["users"] for r in a])
        actual = difference.sum() / denominators.sum()
        close(actual, contrast.difference, "Paired utility difference")
        rng = np.random.default_rng(17)
        resampled = []
        for _ in range(config["joint"]["bootstrap_resamples"]):
            indices = rng.integers(0, len(a), size=len(a))
            resampled.append(float(difference[indices].sum() / denominators[indices].sum()))
        interval = np.quantile(resampled, [.025, .975])
        close(interval[0], contrast.ci_low, "Bootstrap lower bound")
        close(interval[1], contrast.ci_high, "Bootstrap upper bound")
        contrast_count += 1
    pd.DataFrame(recomputed).to_csv(audit_file(root, "independent_market_metrics.csv.gz"), index=False, compression="gzip")
    pd.DataFrame(main_rows).to_csv(audit_file(root, "independent_main_comparison.csv"), index=False)
    pd.DataFrame(error_metrics).to_csv(audit_file(root, "independent_prediction_metrics.csv"), index=False)
    pd.DataFrame(coverage_rows).to_csv(audit_file(root, "test_market_partner_coverage.csv"), index=False)
    report = {"status": "PASS", "counts": dict(counts), "aggregate_method_rows": len(main_rows), "aggregate_prediction_rows": len(error_metrics),
              "paired_bootstrap_intervals_recomputed": contrast_count, "maximum_fp32_vs_fp64_error_sum_difference": max_error_delta,
              "scope": "All saved markets, source candidate legality, honest missingness, train/test pairs, same-game personal coverage, budget/conflict, deterministic greedy replay, independent expected/realized sums and MAE/RMSE/paired bootstrap.",
              "not_claimed": ["No live Steam invitation or real satisfaction validation", "Conditional overlapping-market bootstrap is not a multi-seed or independent-user confidence interval", "Candidate selection and hidden simulator assumptions remain synthetic"],
              "elapsed_seconds": time.perf_counter() - started}
    write_json(audit_file(root, "new_market_independent_verification.json"), report)
    return report


def replay_checkpoints(root, source, config):
    import torch
    import joblib
    from togetherplay.models import build_model
    started = time.perf_counter()
    records = []
    for family in config["families"]:
        selection = json.loads((root / f"audit/selection_{family}.json").read_text())
        with np.load(root / f"results/predictions/{family}_B_market000.npz", allow_pickle=False) as z:
            x = np.column_stack([source.observable_users[z["u"]], source.observable_users[z["v"]], source.observable_games[z["g"]],
                                 np.eye(6, dtype=np.float32)[z["a"]], z["context"]]).astype(np.float32)
            for name, chosen in selection["models"].items():
                path = root / chosen["checkpoint"]
                check(digest(path) == chosen["sha256"], "Checkpoint hash differs from frozen selection")
                if path.suffix == ".joblib":
                    model = joblib.load(path)
                    values = model.predict(x).astype(np.float32)
                else:
                    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                    model = build_model(**checkpoint["config"])
                    model.load_state_dict(checkpoint["state_dict"]); model.eval()
                    parts = []
                    with torch.inference_mode():
                        for start in range(0, len(x), 4096):
                            parts.append(model(torch.from_numpy(x[start:start + 4096])).numpy())
                    values = np.concatenate(parts)
                values[z["a"] == 0] = 0
                error = float(np.max(abs(values - z["pred_" + name])))
                check(error <= 1e-5, f"Saved checkpoint prediction replay failed: {family}/{name}/{error}")
                records.append({"family": family, "model": name, "rows": len(x), "max_abs_error": error, "checkpoint_sha256": chosen["sha256"]})
    report = {"status": "PASS", "model_replays": len(records), "candidate_prediction_rows": sum(r["rows"] for r in records),
              "max_abs_error": max(r["max_abs_error"] for r in records), "tolerance": 1e-5,
              "scope": "All selected model checkpoints on B market000 per family; inputs reconstructed directly from saved observable entity tables, action one-hot and archived context.",
              "records": records, "elapsed_seconds": time.perf_counter() - started}
    write_json(audit_file(root, "new_checkpoint_replay.json"), report)
    return report


def main():
    global AUDIT_OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT)
    parser.add_argument("--phase", choices=["all", "protocol", "backbone", "controls", "markets", "replay"], default="all")
    parser.add_argument("--out", type=Path, help="Summary path; all generated audit outputs use its parent directory")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.out:
        summary_path = args.out.resolve()
    else:
        directory = root / "audit/reruns" if (root / "audit/new_run_verification.json").exists() else root / "audit"
        name = "new_run_verification.json" if args.phase == "all" else f"new_run_verification_{args.phase}.json"
        summary_path = directory / name
    AUDIT_OUTPUT = summary_path.parent
    AUDIT_OUTPUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((root / "configs/cpu_rebuild.json").read_text())
    phases = ["protocol", "backbone", "controls", "markets", "replay"] if args.phase == "all" else [args.phase]
    result = {"audit_utc": datetime.now(timezone.utc).isoformat(), "phase": args.phase, "status": "PASS", "results": {}}
    source = None
    try:
        for phase in phases:
            if phase in ["controls", "markets", "replay"] and source is None:
                source = Source(root)
            if phase == "protocol":
                result["results"][phase] = run_protocol_tests(root)
            elif phase == "backbone":
                result["results"][phase] = verify_backbone(root)
            elif phase == "controls":
                result["results"][phase] = strict_additive_controls(root, source, config)
            elif phase == "markets":
                result["results"][phase] = verify_markets(root, source, config)
            elif phase == "replay":
                result["results"][phase] = replay_checkpoints(root, source, config)
            print("Verified phase", phase, flush=True)
    except Exception as exc:
        result["status"] = "FAIL"
        result["error"] = {"phase": phase, "type": type(exc).__name__, "message": str(exc)}
        write_json(summary_path, result)
        raise
    write_json(summary_path, result)
    print(json.dumps({"status": result["status"], "phases": list(result["results"])}))


if __name__ == "__main__":
    main()

# 核验本次实验结果
