"""Grouped, frozen-teacher-world evaluation; no test-driven model selection."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .optimizer import full_teacher_oracle, optimize
from .student import SEED, predict_student


def regression_metrics(rows: list[dict], prediction=None) -> dict:
    if not rows:
        raise ValueError("Metrics require nonempty rows")
    pred = np.asarray(prediction if prediction is not None else [r["prediction"] for r in rows], dtype=float)
    truth = np.asarray([r["y"] for r in rows], dtype=float)
    if pred.shape != truth.shape or not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("Invalid predictions or labels")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["context_id"]].append(i)
    top, pairwise, regrets = [], [], []
    for ids in groups.values():
        # Highest truth ties are all valid. Prediction ties use stable action-name ordering.
        ids = sorted(ids, key=lambda i: rows[i]["action"])
        chosen = max(ids, key=lambda i: pred[i])
        best = max(truth[i] for i in ids)
        top.append(float(np.isclose(truth[chosen], best, atol=1e-10, rtol=0)))
        regrets.append(float(best - truth[chosen]))
        comparisons = []
        for p, i in enumerate(ids):
            for j in ids[p + 1:]:
                delta = truth[i] - truth[j]
                if abs(delta) <= 1e-10:
                    continue
                pd = pred[i] - pred[j]
                comparisons.append(0.5 if abs(pd) <= 1e-10 else float(pd * delta > 0))
        if comparisons:
            pairwise.append(float(np.mean(comparisons)))
    return {"n_rows": len(rows), "n_contexts": len(groups),
            "mae": float(np.abs(pred - truth).mean()), "rmse": float(np.sqrt(np.square(pred - truth).mean())),
            "context_macro_top1": float(np.mean(top)),
            "context_macro_pairwise_accuracy": float(np.mean(pairwise)) if pairwise else None,
            "contexts_with_nontied_pairs": len(pairwise), "context_macro_choice_regret": float(np.mean(regrets)),
            "tie_policy": "truth ties excluded from pairwise; prediction ties half credit; top1 any true maximum"}


def evaluate_student(model, rows: list[dict], output_dir: str | Path | None = None, feature_fn=None) -> dict:
    if not rows or any(r["split"] not in {"test_A", "test_B"} for r in rows):
        raise ValueError("Final evaluator accepts test_A/test_B only")
    test_ids = {r["context_id"] for r in rows}
    if test_ids & (model.train_context_ids | model.validation_context_ids):
        raise ValueError("Test context overlaps fit/selection contexts")
    seen = {}
    for row in rows:
        previous = seen.setdefault(row["context_id"], row["split"])
        if previous != row["split"]:
            raise ValueError("Context is split between test_A and test_B")
    predictions, timing = predict_student(model, rows, feature_fn)
    result_rows = []
    for row, pred in zip(rows, predictions):
        # Preserve allocation metadata and labels, never carry audit traces to prediction outputs.
        keep = {k: row[k] for k in ("context_id", "market_id", "split", "u", "v", "g", "action", "y", "cost",
                                     "experiences", "feedback_mask", "state") if k in row}
        keep["prediction"] = float(pred)
        result_rows.append(keep)
    by_split = {s: regression_metrics([r for r in result_rows if r["split"] == s])
                for s in ("test_A", "test_B") if any(r["split"] == s for r in result_rows)}
    result = {"by_split": by_split, "inference": timing, "predictions": result_rows,
              "scope": "single frozen synthetic teacher outcome, not expected real player satisfaction"}
    if output_dir is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "metrics.json").write_text(json.dumps({k: v for k, v in result.items() if k != "predictions"},
                                                      ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        (path / "predictions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                                                       for r in result_rows), encoding="utf-8")
    return result


def _selection_summary(result: dict, n_users: int) -> dict:
    selected = result["selected"]
    participant_experiences = []
    joint_lower_experiences = []
    for row in selected:
        exp = [float(v) for v in row.get("experiences", {}).values() if v is not None]
        participant_experiences.extend(exp)
        if len(exp) == 2:
            joint_lower_experiences.append(min(exp))
    return {k: result[k] for k in ("method", "status", "predicted_total", "actual_total", "exposure_used", "budget")} | {
        "actual_net_utility_per_market_user": result["actual_total"] / n_users,
        "mean_participant_synthetic_experience": float(np.mean(participant_experiences)) if participant_experiences else None,
        "mean_lower_side_experience_when_both_participate": float(np.mean(joint_lower_experiences)) if joint_lower_experiences else None,
        "selected": [{"context_id": r["context_id"], "action": r["action"], "y": r["y"],
                      "prediction": r.get("prediction")} for r in selected]}


def evaluate_markets(prediction_rows: list[dict], markets: list[dict], output_dir: str | Path | None = None) -> dict:
    """All rows from each declared market must be present; oracle checks full action coverage."""
    entries = []
    by_id = defaultdict(list)
    for row in prediction_rows:
        if row["split"] not in {"test_A", "test_B"}:
            raise ValueError("Decision evaluation only on frozen test markets")
        by_id[row["market_id"]].append(row)
    declared_ids = {m["market_id"] for m in markets}
    if set(by_id) - declared_ids:
        raise ValueError("Predictions contain undeclared markets")
    for market in markets:
        if market["split"] not in {"test_A", "test_B"}:
            continue
        rows = by_id.get(market["market_id"], [])
        if not rows:
            continue
        if any(r["split"] != market["split"] for r in rows):
            raise ValueError("Market split mismatch")
        if {r["context_id"] for r in rows} != set(market["context_ids"]):
            raise ValueError("Evaluation must cover every market context")
        n = int(market["actual_n_users"])
        if n <= 0 or n != len(set(market["roster"])):
            raise ValueError("Market denominator must be actual declared unique roster size")
        if any(r["u"] not in market["roster"] or r["v"] not in market["roster"] for r in rows):
            raise ValueError("Candidate has a player outside declared market")
        oracle = None
        oracle_reason = None
        try:
            oracle = full_teacher_oracle(rows, market)
        except ValueError as error:
            oracle_reason = str(error)
        methods = {method: optimize(rows, market["budget"], method=method) for method in ("greedy", "milp")}
        methods["personal_only"] = optimize([r for r in rows if r["action"] in {"none", "personal"}], market["budget"])
        methods["one_sided_only"] = optimize([r for r in rows if r["action"] in {"none", "invite_u", "invite_v"}], market["budget"])
        summaries = {}
        for name, selection in methods.items():
            summary = _selection_summary(selection, n)
            summary["gain_over_personal_actual_total"] = selection["actual_total"] - methods["personal_only"]["actual_total"]
            if oracle is not None:
                gap = oracle["actual_total"] - selection["actual_total"]
                if gap < -1e-7:
                    raise RuntimeError("Feasible selection exceeds certified fixed-world oracle")
                summary["oracle_gap_total"] = max(0.0, gap)
                summary["oracle_gap_per_market_user"] = max(0.0, gap) / n
            else:
                summary["oracle_gap_total"] = None
            summaries[name] = summary
        entries.append({"market_id": market["market_id"], "split": market["split"], "actual_n_users": n,
                        "methods": summaries, "oracle": _selection_summary(oracle, n) if oracle else None,
                        "oracle_unavailable_reason": oracle_reason})
    aggregates = {}
    for split in ("test_A", "test_B"):
        entries_split = [e for e in entries if e["split"] == split]
        if not entries_split:
            continue
        aggregates[split] = {}
        for method in entries_split[0]["methods"]:
            vals = [e["methods"][method]["actual_net_utility_per_market_user"] for e in entries_split]
            aggregates[split][method] = {"n_markets": len(vals), "mean_market_net_utility_per_user": float(np.mean(vals)),
                                         "market_bootstrap_95ci": bootstrap_mean_ci(vals)}
    result = {"markets": entries, "by_split": aggregates,
              "uncertainty_scope": "market bootstrap of frozen teacher labels; not LLM or human population uncertainty"}
    if output_dir is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "decision_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


def bootstrap_mean_ci(values, repeats: int = 2000) -> list[float] | None:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None
    rng = np.random.default_rng(SEED)
    means = rng.choice(values, size=(repeats, len(values)), replace=True).mean(1)
    return np.quantile(means, [0.025, 0.975]).tolist()
