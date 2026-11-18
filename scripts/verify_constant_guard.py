#!/usr/bin/env python3
"""Independent read-only verification of the isolated post-test guard study.

No guard-generation helper or production metric aggregator is imported.  Raw
source eligibility checks and a separate greedy implementation are shared with
the already independently tested V1 verifier.  Candidate/event regeneration and
checkpoint inference are explicitly labelled replay, not independent simulation.
Existing formal audit evidence is preserved by default; repeat runs go to reruns.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from verify_new_run import (Source, EXPOSURES, check, close, digest, write_json,
                            validate_candidates, validate_selection, independent_greedy)


def read_json(path):
    return json.loads(Path(path).read_text())


def raw_features(c, source):
    return np.column_stack([source.observable_users[c["u"]], source.observable_users[c["v"]],
                            source.observable_games[c["g"]], np.eye(6, dtype=np.float32)[c["a"]],
                            c["context"]]).astype(np.float32)


def raw_swap_permutation(source):
    ud, gd = source.observable_users.shape[1], source.observable_games.shape[1]
    action, context = 2 * ud + gd, 2 * ud + gd + 6
    return np.r_[np.arange(ud, 2 * ud), np.arange(ud), np.arange(2 * ud, action),
                 action + np.array([0, 1, 3, 2, 4, 5]),
                 context + np.array([1, 0, 3, 2, 4, 5, 6, 7, 8])]


def read_model(path):
    import torch
    import joblib
    from togetherplay.models import build_model
    if path.suffix == ".joblib":
        return joblib.load(path), None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def forward(model, x, members=False):
    import torch
    if not isinstance(model, torch.nn.Module):
        return model.predict(x).astype(np.float32)
    pieces = []
    with torch.inference_mode():
        for start in range(0, len(x), 2048):
            tensor = torch.from_numpy(np.ascontiguousarray(x[start:start + 2048]))
            pieces.append((model.forward_members(tensor) if members else model(tensor)).numpy())
    return np.concatenate(pieces)


def verify_integrity(root, protocol):
    start = time.perf_counter()
    frozen = protocol["frozen_v1_sha256"]
    for name, expected in frozen.items():
        check((root / name).is_file() and digest(root / name) == expected, "V1 frozen artifact changed: " + name)
    check(protocol["base_config_sha256"] == digest(root / "configs/cpu_rebuild.json"), "Base config changed")
    check(protocol["config"] == read_json(root / "configs/cpu_rebuild.json"), "Guard config is not V1 config")
    for family, records in protocol["models"].items():
        path = root / f"audit/selection_{family}.json"
        check(records["selection_sha256"] == digest(path), "V1 model selection changed")
        frozen_selection = read_json(path)
        check(records["selected_tabm"] == frozen_selection["selected_tabm"] == "tabm8", "Main model identity changed")
        check(set(records["models"]) == set(frozen_selection["models"]), "Guard omitted or added a V1 evaluation identity")
        for name, item in records["models"].items():
            prior = frozen_selection["models"][name]
            check(item["source_checkpoint"] == prior["checkpoint"], "Source checkpoint identity changed")
            check(item["source_sha256"] == prior["sha256"] == digest(root / item["source_checkpoint"]), "Source checkpoint hash changed")
            check(item["original_policy"] == prior["validation_policy"], "Allocation policy was retuned")
            check(item["training_spec"] == prior["training_spec"], "Training configuration was changed")
    formal = root / "audit/new_run_verification.json"
    check(read_json(formal)["status"] == "PASS", "V1 audit missing")
    return {"status": "PASS", "v1_files_sha256_checked": len(frozen),
            "file_categories": dict((prefix, sum(name.startswith(prefix + "/") for name in frozen))
                                    for prefix in ["src", "configs", "data", "checkpoints", "results", "audit"]),
            "v1_formal_verification_sha256": digest(formal), "elapsed_seconds": time.perf_counter() - start}


def verify_projection(root, source, protocol, application):
    import torch
    started = time.perf_counter()
    protocol_hash = digest(root / "audit/constant_guard_protocol.json")
    check(application["status"] == "PASS" and application["protocol_sha256"] == protocol_hash, "Application provenance")
    check(application["implementation_sha256"] == digest(root / "scripts/constant_feature_guard.py"), "Projection implementation changed")
    records = {(r["family"], r["model"]): r for r in application["records"]}
    check(len(records) == len(application["records"]) == 38, "Guard identity count/uniqueness")
    permutation = raw_swap_permutation(source)
    out, count_rows, max_difference = [], 0, 0.
    for family in protocol["family_order"]:
        with np.load(root / f"data/simulation/{family}/training.npz", allow_pickle=False) as t:
            effective = t["feedback_complete"] & np.isfinite(t["label"]) & np.isfinite(t["weight"]) & (t["weight"] > 0)
            np.testing.assert_array_equal(effective, t["feedback_complete"])
            x = raw_features(t, source)[effective]
        with np.load(root / f"data/simulation/{family}/validation.npz", allow_pickle=False) as v:
            xv = raw_features(v, source)
        swapped = x[:, permutation]
        minimum = np.minimum(np.min(x, axis=0), np.min(swapped, axis=0))
        maximum = np.maximum(np.max(x, axis=0), np.max(swapped, axis=0))
        exact_constant = minimum == maximum
        for name, spec in protocol["models"][family]["models"].items():
            record = records[(family, name)]
            src, dst = root / spec["source_checkpoint"], root / record["guard_checkpoint"]
            check(record["source_sha256"] == spec["source_sha256"] == digest(src), "Source SHA mismatch")
            check(record["guard_sha256"] == digest(dst), "Guard SHA mismatch")
            check(record["original_policy"] == spec["original_policy"], "Guard policy changed")
            original, original_ck = read_model(src)
            guarded, guarded_ck = read_model(dst)
            if original_ck is None:
                mean, scale = x.mean(0), np.maximum(x.std(0), .01)
            else:
                check(original_ck["config"] == guarded_ck["config"], "Model config changed")
                layout = original_ck["config"]["layout"]
                check(list(layout["action_swap"]) == [0, 1, 3, 2, 4, 5] and list(layout["context_swap"]) == [1, 0, 3, 2, 4, 5, 6, 7, 8], "Unexpected role map")
                check(all(s == 1 for s in layout["context_sign"]), "Unexpected signed context map")
                mean = original_ck["state_dict"]["input_mean"].numpy()
                scale = original_ck["state_dict"]["input_scale"].numpy()
            eligible = exact_constant & ((minimum - mean) / scale == 0) & ((maximum - mean) / scale == 0)
            mask = np.flatnonzero(eligible)
            check(np.array_equal(eligible, eligible[permutation]), "Mask not role-swap closed")
            check(mask.tolist() == record["mask"], "Guard mask differs from train-only exact union calculation")
            check(record["train_rows"] == len(x) and record["prediction_validation_rows"] == len(xv), "Application rows mismatch")
            details = {"family": family, "model": name, "mask": mask.tolist(), "constant_values": minimum[mask].tolist(),
                       "effective_training_rows": len(x), "prediction_validation_rows": len(xv),
                       "train_only_mask_role_swap_closed": True, "source_sha256": digest(src), "guard_sha256": digest(dst)}
            if original_ck is None:
                check(digest(src) == digest(dst), "HGB bytes changed")
                used = set()
                for stage in original._predictors:
                    for tree in stage:
                        nodes = tree.nodes
                        used.update(int(j) for j in nodes["feature_idx"][nodes["is_leaf"] == 0])
                check(not used.intersection(mask), "HGB uses a masked constant in a nonleaf split")
                details["hgb_nonleaf_split_mask_overlap"] = []
                details["byte_identical"] = True
            else:
                a, b = original_ck["state_dict"], guarded_ck["state_dict"]
                check(a.keys() == b.keys(), "Parameter/buffer keys changed")
                names = [key for key in a if re.fullmatch(r"core(?:\.members\.\d+)?\.layers\.0\.weight", key)]
                check(names and set(names) == set(record["modified_parameters"]), "Wrong projected layers")
                check(guarded_ck["constant_guard"]["mask"] == mask.tolist(), "Checkpoint mask metadata mismatch")
                check(guarded_ck["constant_guard"]["protocol_sha256"] == protocol_hash, "Checkpoint protocol hash mismatch")
                for key, value in a.items():
                    expected = value.clone()
                    if key in names:
                        expected[:, mask] = 0
                    check(torch.equal(expected, b[key]), "Unexpected state change: " + family + "/" + name + "/" + key)
                for key in original_ck.keys() - {"state_dict"}:
                    check(original_ck[key] == guarded_ck[key], "Nonparameter checkpoint metadata changed: " + key)
                check(set(guarded_ck) == set(original_ck) | {"constant_guard"}, "Unexpected guard metadata field")
                details["only_first_layer_weight_columns_changed"] = names
            for split, features in [("training", x), ("prediction_validation", xv)]:
                first = forward(original, features, members=original_ck is not None)
                second = forward(guarded, features, members=original_ck is not None)
                delta = float(np.max(np.abs(first - second)))
                check(delta <= 1e-6, "Member prediction preservation failed: " + family + "/" + name + "/" + split)
                details[split + "_max_member_abs_difference"] = delta
                max_difference = max(max_difference, delta)
                count_rows += len(features)
            details["status"] = "PASS"
            out.append(details)
            del original, guarded, original_ck, guarded_ck
            gc.collect()
        print("Independent train-only projection verified", family, flush=True)
    return {"status": "PASS", "evaluation_identifiers": len(out), "neural_identities": sum("byte_identical" not in r for r in out),
            "hgb_identities": sum("byte_identical" in r for r in out), "forward_identity_rows_checked": count_rows,
            "maximum_member_difference": max_difference, "records": out,
            "scope": "All effective supervised training rows and all saved prediction-validation rows, every member; policy-validation markets are not asserted unchanged.",
            "elapsed_seconds": time.perf_counter() - started}


def verify_markets(root, source, protocol, output_dir):
    import togetherplay.simulator as sim
    from togetherplay.data import Dataset
    started = time.perf_counter()
    folder = root / "results/constant_guard"
    complete = read_json(folder / "evaluation_complete.json")
    manifest = read_json(folder / "run_manifest.json")
    check(complete["status"] == "COMPLETED", "Holdout evaluation incomplete")
    for recorded in [complete, manifest]:
        check(recorded["protocol_sha256"] == digest(root / "audit/constant_guard_protocol.json"), "Holdout protocol SHA")
        check(recorded["guard_application_sha256"] == digest(root / "audit/constant_guard_application.json"), "Holdout guard SHA")
        check(recorded["implementation_sha256"] == digest(root / "scripts/run_guarded_holdout.py"), "Holdout implementation SHA")
    check(complete == read_json(root / "audit/constant_guard_evaluation.json"), "Completion mirror mismatch")
    application = read_json(root / "audit/constant_guard_application.json")
    times = [datetime.fromisoformat(record[field]) for record, field in [
        (protocol, "created_utc"), (application, "created_utc"),
        (manifest, "started_utc"), (complete, "completed_utc")]]
    check(times == sorted(times), "Recorded protocol/application/holdout order is inconsistent")
    check(protocol["bootstrap"]["seed"] == 17 and protocol["bootstrap"]["resamples"] == 2000, "Bootstrap protocol changed")
    check(protocol["holdout"]["markets_per_family_regime"] == 80 and protocol["holdout"]["expected_markets"] == 1280, "Holdout size changed")
    config = protocol["config"]
    file_table = pd.read_csv(folder / "candidate_files.csv", keep_default_na=False).set_index(["family", "regime", "market"])
    saved = pd.read_csv(folder / "market_metrics.csv", keep_default_na=False).set_index(["family", "regime", "market", "method"])
    errors = pd.read_csv(folder / "prediction_error_sums.csv", keep_default_na=False).set_index(["family", "regime", "market", "model"])
    check(file_table.index.is_unique and saved.index.is_unique and errors.index.is_unique, "Duplicate saved table keys")
    check(len(file_table) == 1280 and len(saved) == complete["method_market_rows"] and len(errors) == complete["model_market_prediction_rows"], "Saved table completeness")
    sim.ROOT = root
    dataset = Dataset(root / "data")
    world = sim.World(dataset, config)
    np.testing.assert_array_equal(world.users, source.observable_users)
    np.testing.assert_array_equal(world.games, source.observable_games)
    observed = {f: np.load(root / f"data/simulation/{f}/observed_train_pairs.npy") for f in protocol["family_order"]}
    counts = defaultdict(int)
    recomputed, error_records = [], []
    grouped = defaultdict(lambda: np.zeros(6, np.float64))
    paths = sorted((folder / "predictions").glob("*.npz"))
    check(len(paths) == 1280, "Guard market archive count")
    maximum_sum_error = 0.
    for path in paths:
        match = re.fullmatch(r"(.+)_([AB])_market(\d+)\.npz", path.name)
        check(match is not None, "Unexpected market filename")
        family, regime, market = match.group(1), match.group(2), int(match.group(3))
        check(family in protocol["family_order"] and 0 <= market < 80, "Unexpected market identity")
        candidate_seed = (150000 if regime == "A" else 160000) + market
        execution_seed = 180000 + protocol["family_order"].index(family) * 2000 + (1000 if regime == "B" else 0) + market
        rowfile = file_table.loc[(family, regime, market)]
        check(int(rowfile.candidate_seed) == candidate_seed and int(rowfile.execution_seed) == execution_seed, "Unfrozen event seed")
        check(rowfile.file == str(path.relative_to(root)) and rowfile.sha256 == digest(path), "Candidate archive hash mismatch")
        with np.load(path, allow_pickle=False) as z:
            c = {k: z[k] for k in ["u", "v", "g", "a", "pair", "context"]}
            roster, expected, realized, state = z["roster"], z["expected"], z["realized"], z["state"]
            checked = validate_candidates(c, roster, source, regime, observed[family])
            for key, value in checked.items(): counts[key] += value
            counts["markets"] += 1
            recreated, recreated_roster = sim.market_candidates(dataset, world, "train" if regime == "A" else "test", candidate_seed, config["market"], observed[family] if regime == "A" else None)
            np.testing.assert_array_equal(roster, recreated_roster)
            for key in c: np.testing.assert_array_equal(c[key], recreated[key])
            outcome = world.execute(c, family, execution_seed)
            for key, value in outcome.items(): np.testing.assert_array_equal(z[key], value)
            counts["seed_candidate_and_event_replays"] += 1
            check(np.isfinite(expected).all() and np.isfinite(realized).all(), "Nonfinite utility")
            check(np.isin(state, np.arange(5)).all(), "Invalid state")
            check((c["a"] == 0).sum() == len(roster), "No-op roster coverage")
            np.testing.assert_array_equal(expected[c["a"] == 0], 0)
            np.testing.assert_array_equal(realized[c["a"] == 0], 0)
            check(np.isin(state[source.requires_two[c["g"]]], [0, 4]).all(), "Two-person gate failed")
            complete_feedback = z["feedback_complete"]
            check(np.isfinite(z["label"][complete_feedback]).all() and np.isnan(z["label"][~complete_feedback]).all(), "Feedback missingness")
            for suffix in ["u", "v"]:
                check(np.isnan(z["experience_" + suffix][~z["participated_" + suffix]]).all(), "Unplayed experience observed")
            frozen = protocol["models"][family]
            names = set(frozen["models"]) | {"original_tabm8"}
            check({k[5:] for k in z.files if k.startswith("pred_")} == names, "Different model candidate pool")
            methods = names | {"personal_only", "fixed_partner", "invite_only", "double_only", "milp", "oracle", "no_recommendation"}
            check({k[9:] for k in z.files if k.startswith("selected_")} == methods, "Missing method")
            budget = int(config["market"]["budget_fraction"] * len(roster))
            flags = source.mp[c["g"]]
            active = c["a"] > 0
            check(int(rowfile.candidates) == len(expected) and int(rowfile.users) == len(roster) and int(rowfile.active_candidates) == active.sum(), "Archive inventory count mismatch")
            check(int(rowfile.nonmultiplayer_active_candidates) == (active & ~flags).sum(), "Nonmultiplayer inventory mismatch")
            for method in sorted(methods):
                ids = z["selected_" + method]
                actual = validate_selection(c, ids, budget)
                counts["allocations_checked"] += 1
                counts["selected_actions_checked"] += actual["actions"]
                expected_sum = math.fsum(float(expected[i]) for i in ids)
                realized_sum = math.fsum(float(realized[i]) for i in ids)
                nonmp = int(((c["a"][ids] == 1) & ~flags[ids]).sum())
                row = saved.loc[(family, regime, market, method)]
                close(expected_sum, row.expected_sum, "Expected sum")
                close(realized_sum, row.realized_sum, "Realized sum")
                for key in ["actions", "exposures", "joint_actions"]: check(actual[key] == int(row[key]), "Allocation count: " + key)
                check(actual["users"] == int(row.assigned_users) and len(roster) == int(row.users), "User denominator")
                check(len(expected) == int(row.candidates) and budget == int(row.budget), "Budget/candidate count")
                check(nonmp == int(row.nonmultiplayer_personal_actions), "Selected nonmultiplayer personal count")
                check(int(row.candidate_seed) == candidate_seed and int(row.execution_seed) == execution_seed, "Method seed mismatch")
                score_name = method if method in names else "tabm8"
                check(row.score_model == score_name, "Allocation score model mismatch")
                if method == "no_recommendation": check(not len(ids), "No recommendation selected action")
                elif method not in ["milp", "oracle"]:
                    policy = frozen["models"]["tabm8" if score_name == "original_tabm8" else score_name]["original_policy"]
                    mode = {"personal_only": "personal", "fixed_partner": "fixed_partner", "invite_only": "invite_only", "double_only": "double_only"}.get(method, "joint")
                    independent_ids = independent_greedy(c, z["pred_" + score_name], budget, policy["alpha"], policy["penalty"], mode)
                    np.testing.assert_array_equal(ids, independent_ids)
                    counts["greedy_replays_checked"] += 1
                if method == "oracle" and str(row.milp_success).lower() == "true":
                    for other in methods:
                        check(math.fsum(float(expected[i]) for i in z["selected_" + other]) <= expected_sum + 1e-5, "Feasible method exceeds certified oracle")
                recomputed.append(dict(family=family, regime=regime, market=market, method=method, users=len(roster),
                                       expected_sum=expected_sum, realized_sum=realized_sum, joint_actions=actual["joint_actions"],
                                       exposures=actual["exposures"], nonmultiplayer_personal_actions=nonmp))
            for name in sorted(names):
                prediction = z["pred_" + name]
                check(prediction.shape == expected.shape and np.isfinite(prediction).all(), "Bad prediction")
                np.testing.assert_array_equal(prediction[~active], 0)
                difference = prediction.astype(np.float64) - expected.astype(np.float64)
                totals = [int(active.sum()), math.fsum(abs(float(v)) for v in difference[active]),
                          math.fsum(float(v) ** 2 for v in difference[active]), math.fsum(float(v) for v in difference[active])]
                row = errors.loc[(family, regime, market, name)]
                check(totals[0] == int(row.rows), "Error denominator")
                for index, key in enumerate(["sum_abs_error", "sum_sq_error", "sum_error"], 1):
                    close(totals[index], row[key], "Prediction error sum", atol=1e-9)
                    maximum_sum_error = max(maximum_sum_error, abs(totals[index] - row[key]))
                error_records.append(dict(family=family, regime=regime, market=market, model=name,
                                          rows=totals[0], sum_abs_error=totals[1], sum_sq_error=totals[2], sum_error=totals[3]))
                strata = {"active": active, "multiplayer_active": active & flags, "nonmultiplayer_active": active & ~flags}
                for action in range(6):
                    for flag in range(2): strata[f"action_{action}_mp_{flag}"] = (c["a"] == action) & (flags == bool(flag))
                for group, mask in strata.items():
                    error = difference[mask]
                    grouped[(family, regime, name, group)] += [int(mask.sum()), np.abs(error).sum(), np.square(error).sum(), error.sum(),
                                                            prediction[mask].sum(dtype=np.float64), expected[mask].sum(dtype=np.float64)]
        if counts["markets"] % 160 == 0: print("Independent guard markets verified", counts["markets"], flush=True)
    check(len(recomputed) == len(saved) and len(error_records) == len(errors), "Missing/extra detailed rows")
    table = pd.DataFrame(recomputed)
    main = pd.read_csv(folder / "main_comparison.csv", keep_default_na=False).set_index(["family", "regime", "method"])
    group_main = table.groupby(["family", "regime", "method"])
    check(len(main) == len(group_main), "Main table row set")
    for key, part in group_main:
        row = main.loc[key]
        close(part.expected_sum.sum() / part.users.sum(), row.expected_net_per_user, "Aggregate expected utility")
        close(part.realized_sum.sum() / part.users.sum(), row.realized_net_per_user, "Aggregate realized utility")
        close(part.exposures.mean(), row.mean_exposures, "Mean exposures")
        for field in ["users", "joint_actions", "nonmultiplayer_personal_actions"]: check(part[field].sum() == int(row[field]), "Main count")
        check(len(part) == int(row.markets) == 80, "Markets per comparison")
    metric = pd.read_csv(folder / "prediction_metrics.csv", keep_default_na=False).set_index(["family", "regime", "model"])
    metric_records = []
    for key, part in pd.DataFrame(error_records).groupby(["family", "regime", "model"]):
        n = int(part.rows.sum())
        row = metric.loc[key]
        values = dict(rows=n, mae=part.sum_abs_error.sum() / n, rmse=math.sqrt(part.sum_sq_error.sum() / n), bias=part.sum_error.sum() / n)
        for field in ["mae", "rmse", "bias"]: close(values[field], row[field], "Aggregate " + field)
        check(n == int(row.rows), "Metric row denominator")
        metric_records.append(dict(zip(["family", "regime", "model"], key), **values))
    check(len(metric_records) == len(metric), "Metric row set")
    saved_groups = pd.read_csv(folder / "prediction_error_groups.csv", keep_default_na=False).set_index(["family", "regime", "model", "group"])
    check(saved_groups.index.is_unique and len(saved_groups) == len(grouped), "Grouped error row set")
    for key, values in grouped.items():
        row = saved_groups.loc[key]
        n, ae, se, bias, ps, ys = values
        for field, value in zip(["rows", "sum_abs_error", "sum_sq_error", "sum_error", "prediction_sum", "truth_sum"], values): close(value, row[field], "Grouped error " + field, atol=1e-8)
        if n:
            # keep_default_na=False preserves the literal mechanism "null" and
            # empty groups. Such mixed numeric/empty columns have string dtype.
            for field, value in zip(["mae", "rmse", "bias"], [ae / n, math.sqrt(se / n), bias / n]): close(value, float(row[field]), "Grouped ratio")
        else:
            check(all(row[field] == "" for field in ["mae", "rmse", "bias"]), "Empty group reported finite ratio")
    contrasts = pd.read_csv(folder / "paired_contrasts.csv", keep_default_na=False)
    expected_contrast_keys = {(f, r, "tabm8", b) for f, r, b in main.index if b != "tabm8"}
    check(set(zip(contrasts.family, contrasts.regime, contrasts.method, contrasts.baseline)) == expected_contrast_keys and len(contrasts) == len(expected_contrast_keys), "Contrast row set")
    ci_records = []
    for contrast in contrasts.itertuples(index=False):
        selected = table[(table.family == contrast.family) & (table.regime == contrast.regime)]
        first = selected[selected.method == contrast.method].sort_values("market")
        second = selected[selected.method == contrast.baseline].sort_values("market")
        np.testing.assert_array_equal(first.market, second.market)
        np.testing.assert_array_equal(first.users, second.users)
        diff = first.expected_sum.to_numpy() - second.expected_sum.to_numpy()
        denom = first.users.to_numpy()
        value = float(diff.sum() / denom.sum())
        close(value, contrast.difference, "Same-market contrast difference")
        close(first.expected_sum.sum() / denom.sum(), contrast.value, "Contrast value")
        close(second.expected_sum.sum() / denom.sum(), contrast.baseline_value, "Contrast baseline")
        if float(contrast.baseline_value) != 0:
            close(100 * value / float(contrast.baseline_value), float(contrast.relative_percent), "Relative paired difference")
        else:
            check(contrast.relative_percent == "", "Zero-baseline contrast must not invent a relative percentage")
        rng = np.random.default_rng(17)
        resamples = []
        for _ in range(2000):
            indices = rng.integers(0, len(diff), size=len(diff))
            resamples.append(float(diff[indices].sum() / denom[indices].sum()))
        lo, hi = np.quantile(resamples, [.025, .975])
        close(lo, contrast.ci_low, "Paired bootstrap lower")
        close(hi, contrast.ci_high, "Paired bootstrap upper")
        ci_records.append(dict(family=contrast.family, regime=contrast.regime, method=contrast.method, baseline=contrast.baseline,
                               difference=value, ci_low=float(lo), ci_high=float(hi)))
    table.to_csv(output_dir / "guard_independent_market_metrics.csv.gz", index=False, compression="gzip")
    pd.DataFrame(metric_records).to_csv(output_dir / "guard_independent_prediction_metrics.csv", index=False)
    pd.DataFrame(ci_records).to_csv(output_dir / "guard_independent_paired_contrasts.csv", index=False)
    return {"status": "PASS", "counts": dict(counts), "method_market_rows": len(recomputed), "model_market_error_rows": len(error_records),
            "aggregate_method_rows": len(main), "aggregate_prediction_rows": len(metric), "grouped_error_rows": len(grouped),
            "paired_bootstrap_intervals_recomputed": len(ci_records), "paired_original_tabm8_intervals": sum(r["baseline"] == "original_tabm8" for r in ci_records),
            "max_error_sum_difference": maximum_sum_error, "scope": "All fresh events: archived SHA, frozen candidate/execution seed replay, independent source legality, fallback/budget/conflict, greedy replay, sums/errors/strata and 2000-resample paired-market intervals.",
            "elapsed_seconds": time.perf_counter() - started}


def verify_checkpoint_replay(root, source, protocol, application):
    start = time.perf_counter()
    records = {(r["family"], r["model"]): r for r in application["records"]}
    result = []
    for family in protocol["family_order"]:
        for regime in ["A", "B"]:
            with np.load(root / f"results/constant_guard/predictions/{family}_{regime}_market000.npz", allow_pickle=False) as z:
                x = raw_features(z, source)
                names = list(protocol["models"][family]["models"]) + ["original_tabm8"]
                for name in names:
                    if name == "original_tabm8": path = root / protocol["models"][family]["models"]["tabm8"]["source_checkpoint"]
                    else: path = root / records[(family, name)]["guard_checkpoint"]
                    model, _ = read_model(path)
                    prediction = forward(model, x)
                    prediction[z["a"] == 0] = 0
                    error = float(np.max(np.abs(prediction - z["pred_" + name])))
                    check(error <= 1e-6, "Guard checkpoint replay failed: " + family + "/" + regime + "/" + name)
                    result.append(dict(family=family, regime=regime, model=name, rows=len(x), max_abs_error=error, checkpoint_sha256=digest(path)))
                    del model
    return {"status": "PASS", "checkpoint_identities": 46, "replay_checks": len(result),
            "candidate_prediction_rows": sum(r["rows"] for r in result), "max_abs_error": max(r["max_abs_error"] for r in result),
            "scope": "All 38 guarded evaluation identifiers and 8 original TabM8 references on both A/market000 and B/market000; full checkpoint-to-archive inference.",
            "records": result, "elapsed_seconds": time.perf_counter() - start}


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT)
    parser.add_argument("--out", type=Path, help="Summary path; companion audit files use its parent. Defaults to audit, or audit/reruns when formal evidence exists.")
    args = parser.parse_args()
    root = args.root.resolve()
    baseline = root / "audit/constant_guard_verification.json"
    target = args.out.resolve() if args.out else (root / "audit/reruns/guard_verification.json" if baseline.exists() else baseline)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    protocol = read_json(root / "audit/constant_guard_protocol.json")
    application = read_json(root / "audit/constant_guard_application.json")
    source = Source(root)
    report = {"status": "PASS", "root": str(root), "audit_utc": datetime.now(timezone.utc).isoformat(), "implementation_sha256": digest(Path(__file__)),
              "protocol_sha256": digest(root / "audit/constant_guard_protocol.json"), "results": {},
              "limitations": ["Post-test engineering intervention prompted by exposed V1 outcomes; not a replacement test-blind success claim.",
                              "Fresh event streams share world seed17, users, backbone and original pair partitions.",
                              "Only training and prediction-validation member outputs are invariant; original allocation policies remain frozen, not retuned for guard.",
                              "Personal supervision still originates from common multiplayer games; removal of constant directions does not establish generalization to all owned games.",
                              "Paired-market intervals are conditional and overlap users; not independent-user or multi-seed uncertainty."]}
    started = time.perf_counter()
    phase = "integrity_before"
    try:
        report["results"][phase] = verify_integrity(root, protocol)
        phase = "projection"
        report["results"][phase] = verify_projection(root, source, protocol, application)
        phase = "markets"
        report["results"][phase] = verify_markets(root, source, protocol, target.parent)
        phase = "checkpoint_replay"
        report["results"][phase] = verify_checkpoint_replay(root, source, protocol, application)
        phase = "integrity_after"
        report["results"][phase] = verify_integrity(root, protocol)
        check(report["results"][phase]["v1_formal_verification_sha256"] == report["results"]["integrity_before"]["v1_formal_verification_sha256"], "V1 formal audit overwritten")
    except Exception as exc:
        report["status"] = "FAIL"
        report["failure"] = {"phase": phase, "type": type(exc).__name__, "message": str(exc)}
        report["elapsed_seconds"] = time.perf_counter() - started
        write_json(target, report)
        raise
    report["elapsed_seconds"] = time.perf_counter() - started
    write_json(target, report)
    print(json.dumps(dict(status=report["status"], output=str(target), phases=list(report["results"]), elapsed_seconds=report["elapsed_seconds"])), flush=True)


if __name__ == "__main__":
    main()

# 核验常数特征修复结果
