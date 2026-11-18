#!/usr/bin/env python3
"""Audit supplied historical artifacts without importing their model/evaluator code.

This independently recomputes saved ranking and policy metrics; it never trains a
model and never labels those saved historical outcomes as a new experiment.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def visible_files(path):
    return sorted(p for p in path.rglob("*") if p.is_file() and not any(t.startswith(".") or t == "__pycache__" for t in p.relative_to(path).parts))


def manifest_check(root):
    if (root / "MANIFEST.json").exists():
        entries = json.loads((root / "MANIFEST.json").read_text())
    elif (root / "manifest.sha256").exists():
        entries = {}
        for line in (root / "manifest.sha256").read_text().splitlines():
            if line.strip():
                sha, rel = line.split(maxsplit=1)
                entries[rel.strip().lstrip("*")] = {"sha256": sha}
    else:
        return {"status": "NOT VERIFIED", "reason": "No original manifest supplied"}
    failures = []
    for rel, rec in entries.items():
        p = root / rel
        if not p.is_file():
            failures.append({"file": rel, "error": "missing"})
            continue
        actual = digest(p)
        if actual != rec["sha256"]:
            failures.append({"file": rel, "error": "sha256", "expected": rec["sha256"], "actual": actual})
        if "bytes" in rec and p.stat().st_size != rec["bytes"]:
            failures.append({"file": rel, "error": "size"})
    return {"status": "PASS" if not failures else "FAIL", "original_manifest_entries_checked": len(entries), "failures": failures}


def inventory(roots, project):
    rows = []
    out = {}
    for label, root in roots.items():
        files = visible_files(root)
        for p in files:
            rows.append({"stage": label, "relative_path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": digest(p)})
        suffixes = dict(collections.Counter(p.suffix for p in files))
        out[label] = {"root": str(root), "files": len(files), "bytes": sum(p.stat().st_size for p in files), "suffix_counts": suffixes, "python_files": suffixes.get(".py", 0), "pytorch_checkpoints": suffixes.get(".pt", 0), "joblib_objects": suffixes.get(".joblib", 0)}
    p = project / "audit/history_files.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "relative_path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
    return out


def independent_backbone(root):
    """Recompute relevance from original sparse truth and saved top-20 item IDs."""
    started = time.perf_counter()
    matrices = {
        "val": sparse.load_npz(root / "data/val_interactions.npz").tocsr(),
        "test": sparse.load_npz(root / "data/test_interactions.npz").tocsr(),
        "warm_val": sparse.load_npz(root / "data/warm_validation.npz").tocsr(),
        "warm_test": sparse.load_npz(root / "data/warm_test.npz").tocsr(),
    }
    train = sparse.load_npz(root / "data/graph_train.npz").tocsr()
    failures = []
    intersections = {"train_validation": int(train.multiply(matrices["warm_val"]).nnz), "train_test": int(train.multiply(matrices["warm_test"]).nnz), "validation_test": int(matrices["warm_val"].multiply(matrices["warm_test"]).nnz)}
    if any(intersections.values()):
        failures.append({"error": "training split leakage", "intersections": intersections})
    ids = {k: np.load(root / f"data/{k}_item_ids.npy", allow_pickle=False) for k in ("warm", "val", "test")}
    item_overlap = {f"{a}_{b}": int(len(np.intersect1d(ids[a], ids[b]))) for a, b in (("warm", "val"), ("warm", "test"), ("val", "test"))}
    if any(item_overlap.values()):
        failures.append({"error": "cold item overlap", "intersections": item_overlap})
    table = pd.read_csv(root / "results/all_metrics.csv", keep_default_na=False)
    rows, metric_checks, array_checks, user_rankings = [], 0, 0, 0
    maximum = 0.0
    for file in sorted((root / "results/evaluation").glob("*.npz")):
        stem = file.stem
        split = stem.split("__")[-1]
        if split not in matrices:
            failures.append({"file": file.name, "error": "unknown evaluation split"})
            continue
        with np.load(file, allow_pickle=False) as d:
            users, top = d["users"], d["top"]
            truth = matrices[split][users].tocsr()
            if top.shape != (len(users), 20):
                failures.append({"file": file.name, "error": "ranking shape"})
            if np.any(top < 0) or np.any(top >= truth.shape[1]):
                failures.append({"file": file.name, "error": "invalid item ID"})
                continue
            if np.any(np.diff(np.sort(top, axis=1), axis=1) == 0):
                failures.append({"file": file.name, "error": "duplicate recommendation"})
            h = truth[np.arange(len(users))[:, None], top]
            hits = (h.toarray() if sparse.issparse(h) else np.asarray(h)).astype(np.float64)
            counts = np.diff(truth.indptr)
            discounts = 1.0 / np.log2(np.arange(2, 22))
            idcg = np.cumsum(discounts)[np.minimum(counts, 20) - 1]
            arrays = {"recall": hits.sum(axis=1) / counts, "ndcg": (hits * discounts).sum(axis=1) / idcg, "hits": hits.sum(axis=1), "counts": counts, "precision": hits.mean(axis=1)}
            for name, values in arrays.items():
                delta = float(np.max(np.abs(values - d[name])))
                maximum = max(maximum, delta)
                array_checks += 1
                if delta > 1e-12:
                    failures.append({"file": file.name, "metric": name, "max_error": delta})
            if split.startswith("warm"):
                seen = train[users[:, None], top]
                if np.any(seen.toarray() if sparse.issparse(seen) else np.asarray(seen)):
                    failures.append({"file": file.name, "error": "training item recommended"})
            item_hits = np.bincount(top.ravel(), weights=hits.ravel(), minlength=truth.shape[1])
            item_n = np.asarray(truth.sum(axis=0)).ravel()
            mask = item_n > 0
            met = {"n_users": len(users), "n_items": truth.shape[1], "n_targets": truth.nnz, "recall20": float(arrays["recall"].mean()), "ndcg20": float(arrays["ndcg"].mean()), "precision20": float(arrays["precision"].mean()), "catalog_coverage": float(len(np.unique(top)) / truth.shape[1]), "item_macro_recall": float(np.mean(item_hits[mask] / item_n[mask]))}
            parts = stem.split("__")
            if len(parts) == 3:
                selected = table[(table.tag == parts[0]) & (table.transfer == parts[1]) & (table.split == split)]
            elif split.startswith("warm"):
                selected = table[(table.tag == parts[0]) & (table.transfer == "observed_item") & (table.split == split)]
            else:
                selected = table[(table.tag == parts[0]) & (table.transfer == parts[0]) & (table.split == split)]
            if len(selected) != 1:
                failures.append({"file": file.name, "error": "aggregate row cannot be resolved", "matches": len(selected)})
            else:
                record = selected.iloc[0]
                for name, val in met.items():
                    delta = abs(float(record[name]) - val)
                    maximum = max(maximum, delta)
                    metric_checks += 1
                    if delta > 1e-12:
                        failures.append({"file": file.name, "metric": name, "aggregate_error": delta})
            user_rankings += len(users)
            rows.append({"file": file.name, "split": split, **met})
    return {"status": "PASS" if not failures else "FAIL", "scope": "Independent recomputation from saved rankings and original sparse relevance, not model retraining", "evaluation_files": len(rows), "user_ranking_records": user_rankings, "per_user_array_checks": array_checks, "aggregate_scalar_checks": metric_checks, "max_numeric_difference": maximum, "graph_shape": list(train.shape), "graph_train_edges": int(train.nnz), "warm_split_edge_intersections": intersections, "warm_cold_item_intersections": item_overlap, "seconds": time.perf_counter() - started, "failures": failures, "rows": rows}


def independent_early(root):
    """Recompute all stored policy values without importing historical simulator."""
    started = time.perf_counter()
    cfg = json.loads((root / "configs/protocol.json").read_text())
    modes = np.array([0, 1, 2, 3] + [a for _ in range(cfg["candidate_games_per_pair"]) for a in (4, 5, 6, 7)])
    costs = np.array(cfg["costs"])[modes]
    price = costs * cfg["cost_per_exposure"] + (modes == 7) * cfg["linked_cost_extra"]
    own = sparse.load_npz(root / "data/coop_owned.npz").tocsr()
    sources = sorted((root / "results").glob("*_s*/summary.csv")) + sorted((root / "results").glob("*_s*/shift_*/summary.csv")) + sorted((root / "results").glob("sensitivity/*_s*/summary.csv"))
    failures, rows = [], []
    checks = scalar_checks = decision_count = session_count = candidate_checks = 0
    maximum = max_formula_error = 0.0
    for file in sources:
        with np.load(file.parent / "decisions.npz", allow_pickle=False) as d:
            uv, items = d["uv"], d["items"]
            n = len(uv)
            idx = np.arange(n)
            pair_n = cfg["session_pairs"]
            budget = cfg["exposure_budget_per_session"]
            for start in range(0, n, pair_n):
                if len(np.unique(uv[start:start + pair_n])) != 2 * min(pair_n, n - start):
                    failures.append({"run": str(file.parent), "error": "overlapping participants", "session": start // pair_n})
                checks += 1
                session_count += 1
            for side in (0, 1):
                v = own[uv[:, side, None], items]
                present = v.toarray() if sparse.issparse(v) else np.asarray(v)
                if not np.all(present):
                    failures.append({"run": str(file.parent), "error": "candidate not owned", "side": side})
                candidate_checks += int(items.size)
            calculated = d["true_delta"].sum(axis=-1) - price
            calculated[:, 0] = 0.0
            ferr = float(np.max(np.abs(calculated - d["true_values"])))
            max_formula_error = max(max_formula_error, ferr)
            if ferr > 1e-7:
                failures.append({"run": str(file.parent), "error": "net value formula", "max_difference": ferr})
            oracle = d["true_values"][idx, d["oracle_unconstrained"]].reshape(-1, pair_n).sum(axis=1)
            for rec in pd.read_csv(file).to_dict("records"):
                a = d[rec["policy"]]
                if not np.all((0 <= a) & (a < len(modes))):
                    failures.append({"run": str(file.parent), "policy": rec["policy"], "error": "invalid action index"})
                spend = costs[a].reshape(-1, pair_n).sum(axis=1)
                if np.any(spend > budget):
                    failures.append({"run": str(file.parent), "policy": rec["policy"], "error": "budget"})
                m = modes[a]
                values = d["true_values"][idx, a]
                joint = d["true_joint"][idx, a]
                delta = d["true_delta"][idx, a]
                harm = joint * (d["true_H"][idx, a].min(axis=1) < cfg["utility_floor"])
                met = {"mean_net_gain_per_pair": float(values.mean()), "extra_joint_per_100_pairs": float(joint.mean() * 100), "harmful_joint_per_100_pairs": float(harm.mean() * 100), "negative_recipient_delta_per_pair": float(np.maximum(-delta, 0).sum() / n), "linked_pair_pct": float(np.mean(m == 7) * 100), "unlinked_pair_pct": float(np.mean(m == 6) * 100), "personal_pair_pct": float(np.isin(m, [1, 2, 3]).mean() * 100), "single_invite_pair_pct": float(np.isin(m, [4, 5]).mean() * 100), "abstain_pair_pct": float(np.mean(m == 0) * 100), "budget_utilization": float(costs[a].sum() / (n // pair_n * budget))}
                for key, value in met.items():
                    err = abs(value - rec[key])
                    maximum = max(maximum, err)
                    scalar_checks += 1
                    if err > 1e-6:
                        failures.append({"run": str(file.parent), "policy": rec["policy"], "metric": key, "difference": err})
                if np.any(values.reshape(-1, pair_n).sum(axis=1) > oracle + 1e-7):
                    failures.append({"run": str(file.parent), "policy": rec["policy"], "error": "oracle dominance"})
                checks += 3
                decision_count += n
                rows.append({"run": str(file.parent.relative_to(root)), "policy": rec["policy"], **met})
            model_dir = file.parent if (file.parent / "models.joblib").exists() else file.parent.parent
            frozen = json.loads((model_dir / "frozen_before_test.json").read_text())
            if digest(model_dir / "models.joblib") != frozen["model_sha256"]:
                failures.append({"run": str(model_dir), "error": "frozen model hash"})
            checks += 1
    logs = sorted((root / "results").glob("*_s*/train_log.npz")) + sorted((root / "results").glob("sensitivity/*_s*/train_log.npz"))
    log_rows = absent_count = 0
    for file in logs:
        with np.load(file, allow_pickle=False) as d:
            no_play = d["joint"] == 0
            if not np.isnan(d["joint_experience_feedback"][no_play]).all():
                failures.append({"run": str(file.parent), "error": "non-participant experience not missing"})
            if not np.isfinite(d["joint_experience_feedback"][~no_play]).all():
                failures.append({"run": str(file.parent), "error": "participant experience not finite"})
            if not np.allclose(d["propensity"], 1.0 / len(modes)):
                failures.append({"run": str(file.parent), "error": "logging propensity"})
            log_rows += len(no_play)
            absent_count += int(no_play.sum()) * 2
            checks += 3
    return {"status": "PASS" if not failures else "FAIL", "scope": "Independent recomputation of existing simulated-pair historical records; these are not true Steam friends", "saved_runs": len(sources), "policy_rows": len(rows), "decision_records": decision_count, "scalar_metrics_recomputed": scalar_checks, "constraint_checks": checks, "sessions_with_disjoint_members_checked": session_count, "candidate_ownership_cells_checked": candidate_checks, "training_logs_checked": len(logs), "training_log_rows": log_rows, "nonparticipant_experience_cells_verified_missing": absent_count, "max_metric_difference": maximum, "max_net_formula_difference": max_formula_error, "seconds": time.perf_counter() - started, "failures": failures, "rows": rows}


def dense_summary(root):
    table = pd.read_csv(root / "results/analysis/all_test_summary.csv", keep_default_na=False)
    contrasts = pd.read_csv(root / "results/analysis/paired_contrasts.csv", keep_default_na=False)
    b = table[table.regime == "B"]
    checks, maximum, failures = 0, 0.0, []
    for rec in contrasts[contrasts.regime == "B"].to_dict("records"):
        left = b[(b.family == rec["family"]) & (b.method == rec["method_a"])].iloc[0]
        right = b[(b.family == rec["family"]) & (b.method == rec["method_b"])].iloc[0]
        for key, value in {"difference": left.net_per_user - right.net_per_user, "relative_percent": 100 * (left.net_per_user - right.net_per_user) / right.net_per_user}.items():
            err = abs(value - rec[key])
            maximum = max(maximum, err)
            checks += 1
            if err > 1e-10:
                failures.append({"family": rec["family"], "left": rec["method_a"], "right": rec["method_b"], "metric": key, "error": err})
    freeze = json.loads((root / "audit/global_selection_freeze.json").read_text())
    for family in freeze["families"]:
        for regime in ("A", "B"):
            chunk = table[(table.family == family["family"]) & (table.regime == regime)]
            selected = chunk[chunk.method == "selected_system"].iloc[0]
            champion = chunk[chunk.method == family["champion"]].iloc[0]
            checks += 1
            if selected.net_per_user != champion.net_per_user:
                failures.append({"family": family["family"], "regime": regime, "error": "selection freeze inconsistent with summary"})
    coord = b[b.family == "coordination"]
    names = ["selected_system", "selected_personal_only", "raw_hgb", "selected_fixed_partner", "set_attention", "selected_exact"]
    return {"status": "PASS" if not failures else "FAIL", "scope": "Saved aggregate-table arithmetic only; missing candidate arrays and checkpoints prevent independent decision replay", "main_summary_rows": len(table), "families": sorted(table.family.unique()), "aggregate_consistency_checks": checks, "max_difference": maximum, "historical_coordination_B": {name: float(coord[coord.method == name].iloc[0].net_per_user) for name in names}, "historical_execution_record": json.loads((root / "results/analysis/execution_summary.json").read_text()), "missing_for_strict_replay": ["src/core.py", "src/models.py", "run.py", "configs/protocol.json", "checkpoints/", "per-market candidate arrays", "per-candidate predictions", "Optuna study database"], "failures": failures}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "audit")
    args = parser.parse_args()
    work = args.workspace.resolve()
    project = args.output.resolve().parent
    nested = work / "recovered/nested"
    delivery = work / "recovered/TogetherPlay_Delivery_2026-11-03"
    roots = {"historical_backbone": nested / "backbone/steam_backbone_comparison", "early_simulated_partners": nested / "early/steam_joint_coordination", "dense_partial": delivery / "05_密集好友单种子实验_仅现存材料/dense_joint_experiment", "multi_partial": delivery / "04_多模拟器实验_仅现存材料/joint_simulator_study"}
    start = time.perf_counter()
    inv = inventory(roots, project)
    for label in ("historical_backbone", "early_simulated_partners"):
        inv[label]["original_manifest_check"] = manifest_check(roots[label])
    pdf = work / "upload/TogetherPlay_Existing_Reports_2026-11-03.pdf"
    inv["historical_pdf"] = {"bytes": pdf.stat().st_size, "sha256": digest(pdf), "pages": 23, "scope": "2 delivery explanation pages + 12 dense study pages + 9 multi-simulator pages; complete text extracted, tables visually reviewed"}
    inv["frontier"] = {"status": "NOT VERIFIED", "found": False, "evidence": "delivery/00_交付说明/缺失材料清单.json and delivery/06_前沿增强实验_缺失说明/必须先读.md", "historical_2_87_and_1_55_percent": "Not independently verifiable from the supplied files"}
    write_json(args.output / "history_inventory.json", inv)
    back = independent_backbone(roots["historical_backbone"])
    early = independent_early(roots["early_simulated_partners"])
    dense = dense_summary(roots["dense_partial"])
    for name, result in [("historical_backbone_independent", back), ("historical_early_independent", early), ("historical_dense_summary_check", dense)]:
        rows = result.pop("rows", None)
        if rows is not None:
            pd.DataFrame(rows).to_csv(args.output / f"{name}_rows.csv", index=False)
        write_json(args.output / f"{name}.json", result)
    statuses = [inv[s]["original_manifest_check"]["status"] for s in ("historical_backbone", "early_simulated_partners")] + [back["status"], early["status"], dense["status"]]
    result = {"executed_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(), "numpy": np.__version__, "device": "CPU", "status": "PASS" if all(s == "PASS" for s in statuses) else "FAIL", "historical_backbone": back, "historical_early": early, "dense_saved_table_consistency": dense, "strict_dense_model_replay": "NOT VERIFIED: historical source and checkpoints absent", "strict_frontier_replay": "NOT VERIFIED: all original frontier implementation artifacts absent", "seconds": time.perf_counter() - start}
    write_json(args.output / "history_independent_summary.json", result)
    print(json.dumps({"status": result["status"], "backbone_evaluations": back["evaluation_files"], "early_decisions": early["decision_records"], "early_metric_max_error": early["max_metric_difference"], "dense_table_checks": dense["aggregate_consistency_checks"], "seconds": result["seconds"]}, ensure_ascii=False, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

# 核查历史实验资料
