"""Compare refit weights and run fixed-market recommendations with fresh weights."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gpu_runtime import neural_predict as predict, setup_cuda

THRESHOLD = 1e-6
FIELDS = ("u", "v", "g", "a", "pair", "context")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def identity(path):
    return {"path": str(path), "sha256": digest(path)}


def difference(left, right):
    assert left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all()
    delta = np.abs(left.astype(np.float64) - right.astype(np.float64))
    return dict(values=delta.size, exact=bool(np.array_equal(left, right)),
                max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                passes_1e_6=bool(delta.max() <= THRESHOLD))


def state_difference(left, right):
    assert left.keys() == right.keys()
    checks = {}
    for name, tensor in left.items():
        assert tensor.dtype == right[name].dtype
        checks[name] = difference(tensor.cpu().numpy(), right[name].cpu().numpy())
    count = sum(item["values"] for item in checks.values())
    return dict(tensor_count=len(checks), values=count,
                exact=all(item["exact"] for item in checks.values()),
                max_abs=max(item["max_abs"] for item in checks.values()),
                mean_abs=sum(item["mean_abs"] * item["values"] for item in checks.values()) / count,
                tensors=checks)


def compare_refits(args, official, first, second):
    def predictions(checkpoint_path):
        with np.load(checkpoint_path.with_name("gpu_validation.npz"), allow_pickle=False) as archive:
            return archive["delivered_gpu"], archive["refit_gpu"]

    original_on_gpu, new1 = predictions(args.checkpoint)
    original_on_gpu2, new2 = predictions(args.second_checkpoint)
    with np.load(args.baseline / "audit/refit/validation_comparison.npz", allow_pickle=False) as archived:
        original_on_linux, old_refit = archived["original"], archived["refit"]
    assert len(new1) == 8450 and np.array_equal(original_on_gpu, original_on_gpu2)
    return {
        "threshold": THRESHOLD,
        "selected_epochs": {"delivered": official["selected_epoch"], "repeat_01": first["selected_epoch"],
                            "repeat_02": second["selected_epoch"]},
        "training_specs_equal": first["training_spec"] == second["training_spec"] == official["training_spec"],
        "parameters": {"repeat_01_vs_delivered": state_difference(first["state_dict"], official["state_dict"]),
                       "repeat_02_vs_delivered": state_difference(second["state_dict"], official["state_dict"]),
                       "repeat_01_vs_repeat_02": state_difference(first["state_dict"], second["state_dict"])},
        "predictions": {"repeat_01_vs_delivered_on_gpu": difference(new1, original_on_gpu),
                        "repeat_02_vs_delivered_on_gpu": difference(new2, original_on_gpu),
                        "repeat_01_vs_archived_linux": difference(new1, original_on_linux),
                        "repeat_02_vs_archived_linux": difference(new2, original_on_linux),
                        "delivered_checkpoint_gpu_vs_archived_linux": difference(original_on_gpu, original_on_linux),
                        "delivered_archived_refit_vs_original": difference(old_refit, original_on_linux),
                        "repeat_01_vs_repeat_02": difference(new1, new2)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "baseline", "checkpoint", "second-checkpoint", "out"):
        parser.add_argument("--" + option, type=lambda path: Path(path).resolve(), required=True)
    args = parser.parse_args()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(root / "src"), str(root / "scripts")]
    from constant_feature_guard import feature_matrix, load_model, project_copy
    from togetherplay.allocation import greedy, validate_allocation
    from togetherplay.common import seed_everything
    from togetherplay.simulator import ACTIONS
    from verify_new_run import independent_greedy, validate_selection

    cfg = read(root / "configs/cpu_rebuild.json")
    selection = read(root / "audit/selection_coordination.json")
    method = selection["selected_tabm"]
    assert method == "tabm8"
    official_path = args.baseline / selection["models"][method]["checkpoint"]
    checkpoint_paths = [official_path, args.checkpoint, args.second_checkpoint]
    checkpoints = [torch.load(path, map_location="cpu", weights_only=True) for path in checkpoint_paths]
    official, first, second = checkpoints
    assert first["seed"] == second["seed"] == cfg["seed"]
    assert all(checkpoint["training_spec"] == selection["models"][method]["training_spec"]
               for checkpoint in checkpoints)
    comparison = compare_refits(args, official, first, second)
    comparison["checkpoints"] = dict(zip(("delivered", "repeat_01", "repeat_02"), map(identity, checkpoint_paths)))
    (out / "gpu_comparison.json").write_text(json.dumps(comparison, indent=2, allow_nan=False), encoding="utf-8")

    seed_everything(cfg["seed"], cfg["threads"])
    device = setup_cuda(torch)
    protocol_path = root / "audit/constant_guard_protocol.json"
    application_path = root / "audit/constant_guard_application.json"
    application = read(application_path)
    assert application["protocol_sha256"] == digest(protocol_path)
    frozen = next(row for row in application["records"] if row["family"] == "coordination" and row["model"] == method)
    guard_path = root / frozen["guard_checkpoint"]
    assert digest(guard_path) == frozen["guard_sha256"]
    assert digest(official_path) == frozen["source_sha256"]
    mask = np.asarray(frozen["mask"], dtype=np.int64)
    policy = read(protocol_path)["models"]["coordination"]["models"][method]["original_policy"]
    assert policy == frozen["original_policy"]
    new_guard, modified = project_copy(load_model(args.checkpoint).to(device), mask)
    old_guard = load_model(guard_path).to(device)
    state = state_difference(new_guard.state_dict(), old_guard.state_dict())
    with np.load(root / "data/observable_features.npz", allow_pickle=False) as tables, np.load(
            root / "data/simulation/coordination/validation.npz", allow_pickle=False) as validation:
        users, game_features = tables["users"], tables["games"]
        x = feature_matrix(validation, users, game_features)
    assert len(x) == 8450
    local_members = predict(new_guard, x, members=True)
    delivered_members = predict(old_guard, x, members=True)
    np.savez_compressed(out / "guard_validation.npz", local_members=local_members,
                        delivered_members=delivered_members)
    validation_members = difference(local_members, delivered_members)
    validation_mean = difference(local_members.mean(1), delivered_members.mean(1))
    games = pd.read_csv(root / "data/games.csv.gz")
    inventory = pd.read_csv(root / "results/constant_guard/candidate_files.csv", keep_default_na=False)
    inventory = inventory.set_index(["family", "regime", "market"])
    market_results = []
    for index in range(3):
        saved_path = root / f"results/constant_guard/predictions/coordination_B_market{index:03}.npz"
        saved_identity = identity(saved_path)
        recorded_pool = inventory.loc[("coordination", "B", index)]
        assert recorded_pool.sha256 == saved_identity["sha256"]
        assert int(recorded_pool.candidate_seed) == 160000 + index
        with np.load(saved_path, allow_pickle=False) as saved:
            candidates = {key: saved[key] for key in FIELDS}
            roster = saved["roster"]
            prediction = predict(new_guard, feature_matrix(candidates, users, game_features))
            prediction[candidates["a"] == 0] = 0.
            budget = int(cfg["market"]["budget_fraction"] * len(roster))
            ids = greedy(candidates, prediction, budget, policy["alpha"], policy["penalty"])
            constraint = validate_allocation(candidates, ids, budget)
            validate_selection(candidates, ids, budget)
            assert np.array_equal(ids, independent_greedy(candidates, prediction, budget,
                                                         policy["alpha"], policy["penalty"], "joint"))
            old_ids = saved["selected_" + method]
            old_prediction = saved["pred_" + method]
            expected, realized = saved["expected"], saved["realized"]
            np.savez_compressed(out / f"coordination_B_market{index:03}.npz", **candidates, roster=roster,
                                prediction=prediction, selected=ids, delivered_prediction=old_prediction,
                                delivered_selected=old_ids, expected=expected, realized=realized)
            actions = []
            for row in ids:
                code = int(candidates["a"][row])
                game = int(candidates["g"][row])
                actions.append(dict(row=int(row), user=int(candidates["u"][row]),
                                    partner=int(candidates["v"][row]) if code >= 2 else None,
                                    game_id=game, game=str(games.iloc[game]["name"]),
                                    action=ACTIONS[code], predicted_net=float(prediction[row])))
            market_results.append(dict(market=index, seed=160000 + index, pool=saved_identity,
                                       candidate_rows=len(prediction), roster_size=len(roster), budget=budget,
                                       constraints=constraint, participant_conflicts=0,
                                       predictions=difference(prediction, old_prediction),
                                       identical_order=bool(np.array_equal(ids, old_ids)),
                                       identical_set=set(ids) == set(old_ids),
                                       shared_actions=len(set(ids) & set(old_ids)),
                                       expected_sum=float(expected[ids].sum(dtype=np.float64)),
                                       delivered_expected_sum=float(expected[old_ids].sum(dtype=np.float64)),
                                       realized_sum=float(realized[ids].sum(dtype=np.float64)), actions=actions))
    result = dict(integration_status="PASS", inference_device=str(device), source_checkpoint=identity(args.checkpoint),
                  delivered_guard=identity(guard_path), guard_application=identity(application_path),
                  protocol=identity(protocol_path), frozen_mask=mask.tolist(), modified_parameters=modified,
                  policy=policy, guard_parameters=state, guard_validation_members=validation_members,
                  guard_validation_mean=validation_mean, scope="coordination/B markets 0,1,2 only",
                  markets=market_results)
    (out / "guard_and_recommendations.json").write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                                  allow_nan=False), encoding="utf-8")
    print("Fresh checkpoint loaded, guard projected, and all three fixed markets allocated.")


if __name__ == "__main__":
    main()
