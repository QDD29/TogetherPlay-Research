#!/usr/bin/env python3
"""Replay trusted supplied historical checkpoints without overwriting archives.

Run the two modes in separate Python processes because both historical projects
contain modules with generic names. All results go to the new audit directory.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def replay_early(source):
    import joblib
    import numpy as np
    import xgboost

    sys.path.insert(0, str(source / "src"))
    import experiment as old

    started = time.perf_counter()
    saved_dir = source / "results/heterogeneous_s17"
    frozen = json.loads((saved_dir / "frozen_before_test.json").read_text())
    model_sha = sha(saved_dir / "models.joblib")
    if model_sha != frozen["model_sha256"]:
        raise ValueError("Historical model SHA256 differs from its freeze record")
    data = old.SteamInputs()
    _, _, test_users = data.partitions(17)
    world = old.make_world(data, test_users, 1600, 17, "heterogeneous", "test")
    models = joblib.load(saved_dir / "models.joblib")
    values, _ = old.predict(world, models)
    counts, mismatches = {}, {}
    with np.load(saved_dir / "decisions.npz", allow_pickle=False) as saved:
        truth_error = float(np.max(np.abs(world["value"] - saved["true_values"])))
        exact_truth = bool(np.array_equal(world["value"], saved["true_values"]))
        pair_ids_exact = bool(np.array_equal(world["uv"], saved["uv"]))
        game_ids_exact = bool(np.array_equal(world["items"], saved["items"]))
        for name in old.CFG["algorithms"]:
            actions = np.concatenate([old.budget_dp(values[name][i:i + 16], 24) for i in range(0, 1600, 16)])
            mismatches[name] = int(np.sum(actions != saved[name]))
            counts[name] = len(actions)
    ownership_checks = 0
    for pair, games in zip(world["uv"], world["items"]):
        for user in pair:
            if not np.isin(games, data.own[user].indices).all():
                raise ValueError("Historical candidate lacks legal ownership")
            ownership_checks += 1
    passed = not any(mismatches.values()) and truth_error <= 1e-6 and pair_ids_exact and game_ids_exact
    return {"status": "PASS" if passed else "FAIL", "type": "Historical checkpoint replay, no retraining", "historical_branch": "2026-10-31 simulated disjoint partner prototype", "source": str(source), "seed": 17, "world": "heterogeneous", "xgboost_version": xgboost.__version__, "model_sha256": model_sha, "pair_ids_exact": pair_ids_exact, "candidate_game_ids_exact": game_ids_exact, "truth_values_bitwise_equal": exact_truth, "max_truth_value_difference": truth_error, "truth_value_atol": 1e-6, "decision_counts": counts, "decision_mismatches": mismatches, "total_decisions_replayed": sum(counts.values()), "candidate_ownership_checks": ownership_checks, "seconds": time.perf_counter() - started, "not_evidence_for": "True-friend dense experiment, new TabM, or new training results"}


def replay_backbone(source, kinds):
    import numpy as np
    import torch
    from scipy import sparse

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    sys.path.insert(0, str(source / "src"))
    from train_transfer import inputs, make_model, predict

    frozen = json.loads((source / "results/frozen_before_test.json").read_text())
    selected = frozen["pretest_residual_backbone_choice"]
    kinds = kinds or list(dict.fromkeys([selected, "lightgcn"]))
    runs = []
    for kind in kinds:
        start = time.perf_counter()
        config = json.loads((source / f"results/selections/{kind}.json").read_text())["selected_config"]
        tag = f"{kind}_s17_c{config}"
        mode = "dm_reference_residual"
        teacher_file = source / f"results/teachers/{tag}/embeddings.npz"
        checkpoint_file = source / f"results/transfers/{tag}__{mode}/checkpoint.pt"
        for file in (teacher_file, checkpoint_file):
            key = str(file.relative_to(source))
            if sha(file) != frozen["hashes"][key]:
                raise ValueError(f"Frozen checkpoint hash mismatch: {key}")
        with np.load(teacher_file, allow_pickle=False) as d:
            teacher = {name: d[name] for name in d.files}
        checkpoint = torch.load(checkpoint_file, weights_only=True, map_location="cpu")
        model = make_model(checkpoint["condition_dim"], checkpoint["cfg"])
        model.load_state_dict(checkpoint["state"])
        conditions, _, references = inputs(mode, "test", teacher)
        vectors = predict(model, mode, conditions, references, 2017)
        previous = np.load(source / f"results/evaluation/{tag}__{mode}__test_vectors.npy", allow_pickle=False)
        vector_error = float(np.max(np.abs(vectors - previous)))
        users = np.load(source / "data/test_users.npy", allow_pickle=False)
        top = []
        for start_idx in range(0, len(users), 256):
            scores = teacher["user"][users[start_idx:start_idx + 256]] @ vectors.T
            top.append(np.argsort(-scores, axis=1, kind="stable")[:, :20])
        top = np.concatenate(top)
        with np.load(source / f"results/evaluation/{tag}__{mode}__test.npz", allow_pickle=False) as previous_scores:
            changed = np.flatnonzero(np.any(top != previous_scores["top"], axis=1))
            mismatched_users = int(len(changed))
            rank_diagnostics = []
            for row in changed[:10]:
                original_top = previous_scores["top"][row]
                replayed_top = top[row]
                changed_positions = np.flatnonzero(original_top != replayed_top)
                candidate_ids = np.unique(np.r_[original_top[changed_positions], replayed_top[changed_positions]])
                old_scores = teacher["user"][users[row]] @ previous[candidate_ids].T
                new_scores = teacher["user"][users[row]] @ vectors[candidate_ids].T
                rank_diagnostics.append({"user_id": int(users[row]), "changed_positions_1based": (changed_positions + 1).tolist(), "historical_top20": original_top.tolist(), "replayed_top20": replayed_top.tolist(), "top20_set_equal": bool(np.array_equal(np.sort(original_top), np.sort(replayed_top))), "changed_item_indices": candidate_ids.tolist(), "historical_changed_item_scores": old_scores.tolist(), "replayed_changed_item_scores": new_scores.tolist(), "max_changed_item_score_difference": float(np.max(np.abs(old_scores - new_scores)))})
            truth = sparse.load_npz(source / "data/test_interactions.npz").tocsr()[users]
            h = truth[np.arange(len(users))[:, None], top]
            hits = h.toarray() if sparse.issparse(h) else np.asarray(h)
            counts = np.diff(truth.indptr)
            discounts = 1 / np.log2(np.arange(2, 22))
            recall = hits.sum(axis=1) / counts
            ndcg = (hits * discounts).sum(axis=1) / np.cumsum(discounts)[np.minimum(counts, 20) - 1]
            original_recall = float(previous_scores["recall"].mean())
            original_ndcg = float(previous_scores["ndcg"].mean())
        passed = vector_error <= 1e-5 and mismatched_users == 0
        runs.append({"status": "PASS" if passed else "FAIL", "tag": tag, "method": mode, "checkpoint_sha256": sha(checkpoint_file), "max_vector_difference": vector_error, "vectors_bitwise_equal": bool(np.array_equal(vectors, previous)), "vector_atol": 1e-5, "users": len(users), "ranking_users_mismatched": mismatched_users, "rank_mismatch_diagnostics": rank_diagnostics, "recall20": float(recall.mean()), "historical_recall20": original_recall, "ndcg20": float(ndcg.mean()), "historical_ndcg20": original_ndcg, "seconds": time.perf_counter() - start})
    return {"status": "PASS" if all(r["status"] == "PASS" for r in runs) else "FAIL", "type": "Historical checkpoint inference replay, no retraining", "source": str(source), "torch_version": torch.__version__, "historical_torch_version": "2.10.0+cpu", "runs": runs, "not_evidence_for": "New dense-friend LightGCN training or TabM outcomes"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["early", "backbone"])
    p.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "audit")
    p.add_argument("--kinds", nargs="*")
    args = p.parse_args()
    base = args.workspace.resolve() / "recovered/nested"
    result = replay_early(base / "early/steam_joint_coordination") if args.mode == "early" else replay_backbone(base / "backbone/steam_backbone_comparison", args.kinds)
    result.update({"executed_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(), "device": "CPU"})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"historical_{args.mode}_checkpoint_replay.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

# 回放历史实验
