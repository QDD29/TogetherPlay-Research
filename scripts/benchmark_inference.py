#!/usr/bin/env python3
"""Fair CPU benchmarks for a trained model and real candidate rows.

Every method/size/batch-size combination runs in a fresh worker process. Scoring
includes joined feature materialization (ordinary) or entity lookup and context
projection (factorized). It excludes common model/data loading. Full recommendation
measurements include candidate generation, scoring, and the same greedy allocator.

The million-row workload resamples complete stored candidate rows, including their
original context, with replacement. It is NOT one million distinct game sessions.
No synthetic random features are substituted for the supplied model/data.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from togetherplay.common import dump_json, read_json, sha256
from togetherplay.models import build_model, count_parameters
from togetherplay.factorized import CandidateBatch, FactorizedPredictor

CANDIDATE_KEYS = ("u", "v", "g", "a", "context")


def resolved(path: str | Path) -> Path:
    p = Path(path)
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def array_digest(arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.view(np.uint8))
    return h.hexdigest()


def peak_rss_mib() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value) / (1024 * 1024 if sys.platform == "darwin" else 1024)


def load_model(path: Path, threads: int):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.float().eval(), checkpoint


def percentile(a, q):
    return float(np.percentile(a, q))


def score_worker(request: dict[str, Any]) -> dict[str, Any]:
    model, _ = load_model(Path(request["checkpoint"]), request["threads"])
    with np.load(request["tables"]) as f:
        users = f["users"].astype(np.float32); games = f["games"].astype(np.float32)
    indices = np.load(request["indices"])
    with np.load(request["source_candidates"]) as f:
        arrays = {k: f[k][indices] for k in CANDIDATE_KEYS}
    batch = CandidateBatch(**arrays)
    predictor = FactorizedPredictor(model, users, games)
    # Identical tiny ordinary forward warms PyTorch dispatch in every worker;
    # projection caches remain empty. 'Cold' means cold projection cache.
    predictor.predict_ordinary(batch.subset(slice(0, min(64, len(batch)))), batch_size=64)
    gc.collect()
    baseline_peak = peak_rss_mib()
    mode = request["mode"]
    initial_cache = predictor.build_cache() if mode == "hot_factorized" else None
    seconds, cache_seconds, maxima = [], [], []
    reference = None
    for repeat in range(request["repeats"]):
        if mode == "cold_factorized":
            predictor.clear_cache()
        gc.collect()
        start = perf_counter()
        y = (predictor.predict_ordinary(batch, request["batch_size"]) if mode == "ordinary"
             else predictor.predict(batch, request["batch_size"]))
        elapsed = perf_counter() - start
        values = y.cpu().numpy().copy()
        seconds.append(elapsed)
        cache_seconds.append(float(predictor.cache_build_seconds or 0.0) if mode == "cold_factorized" else 0.0)
        if reference is None:
            reference = values
            np.save(request["predictions"], values)
        else:
            maxima.append(float(np.max(np.abs(values - reference))) if len(values) else 0.0)
        del y, values
    median = float(np.median(seconds))
    return {"kind": "scoring", "mode": mode, "candidate_count": len(batch),
            "batch_size": request["batch_size"], "repeats": request["repeats"],
            "seconds": seconds, "median_seconds": median, "min_seconds": float(min(seconds)),
            "p95_seconds": percentile(seconds, 95), "rows_per_second": len(batch) / median,
            "cold_cache_build_seconds": cache_seconds,
            "hot_initial_cache": initial_cache, "final_cache": predictor.cache_info(),
            "baseline_peak_rss_mib": baseline_peak, "peak_rss_mib": peak_rss_mib(),
            "max_repeat_prediction_difference": max(maxima, default=0.0),
            "prediction_sha256": sha256(Path(request["predictions"])),
            "workload_sha256": array_digest([arrays[k] for k in CANDIDATE_KEYS]),
            "device": "cpu", "dtype": "float32", "threads": request["threads"],
            "parameters": count_parameters(model), "branches": model.branches,
            "torch": torch.__version__, "pid": os.getpid(),
            "timing_scope": "Prepared candidate indices and context -> joined materialization or factorized lookups -> full network output; model and table loading excluded; cold includes cache construction.",
            "memory_scope": "Fresh worker ru_maxrss including imports, model, entity tables, candidate arrays, outputs and projection caches; not GPU memory or an isolated tensor-allocation measure."}


def recommendation_worker(request: dict[str, Any]) -> dict[str, Any]:
    from togetherplay.data import Dataset
    from togetherplay.simulator import World, market_candidates
    from togetherplay.allocation import greedy, validate_allocation
    config = read_json(request["config"])
    model, _ = load_model(Path(request["checkpoint"]), request["threads"])
    data = Dataset()
    world = World(data, config)
    with np.load(request["tables"]) as f:
        if not np.array_equal(f["users"], world.users) or not np.array_equal(f["games"], world.games):
            raise AssertionError("World observable tables differ from saved inference tables")
    predictor = FactorizedPredictor(model, world.users, world.games)
    # Warm only tensor dispatch outside the measured market loop.
    with torch.inference_mode():
        model(torch.zeros(1, model.layout.input_dim))
    baseline_peak = peak_rss_mib()
    mode = request["mode"]
    initial_cache = predictor.build_cache() if mode == "hot_factorized" else None
    totals, market_rows, references = [], [], {}
    for repeat in range(request["repeats"]):
        if mode == "cold_factorized":
            predictor.clear_cache()
        gc.collect()
        total_start = perf_counter()
        for market in range(request["markets"]):
            start = perf_counter()
            candidates, roster = market_candidates(data, world, request["pair_split"],
                request["market_seed"] + market, config["market"])
            generation_done = perf_counter()
            batch = CandidateBatch(**{k: candidates[k] for k in CANDIDATE_KEYS})
            scores = (predictor.predict_ordinary(batch, request["batch_size"]) if mode == "ordinary"
                      else predictor.predict(batch, request["batch_size"])).numpy()
            scoring_done = perf_counter()
            budget = int(len(roster) * config["market"]["budget_fraction"])
            chosen = greedy(candidates, scores, budget, alpha=request["alpha"], penalty=request["penalty"])
            end = perf_counter()
            validation = validate_allocation(candidates, chosen, budget)
            # Check/hash after timing; the timed allocator itself is unchanged.
            digest = array_digest([candidates[k] for k in CANDIDATE_KEYS])
            if market in references:
                if references[market][0] != digest or references[market][1] != chosen.tolist():
                    raise AssertionError("Repeated market construction or decisions were nondeterministic")
            else:
                references[market] = (digest, chosen.tolist())
            market_rows.append({"repeat": repeat, "market": market, "candidate_count": len(scores),
                "users": len(roster), "budget": budget, "generation_seconds": generation_done - start,
                "scoring_seconds": scoring_done - generation_done,
                "allocation_seconds": end - scoring_done, "total_seconds": end - start,
                "candidate_sha256": digest, "selected_indices": chosen.tolist(),
                "cache_built_this_market": mode == "cold_factorized" and market == 0,
                "cache_build_seconds": float(predictor.cache_build_seconds or 0.0) if mode == "cold_factorized" and market == 0 else 0.0,
                **validation})
        # The sum excludes only out-of-band audit/hash overhead; use this exact
        # staged sum for the end-to-end timing claim.
        totals.append(sum(r["total_seconds"] for r in market_rows if r["repeat"] == repeat))
    per_market = [r["total_seconds"] for r in market_rows]
    return {"kind": "recommendation", "mode": mode, "market_count": request["markets"],
        "repeats": request["repeats"], "batch_size": request["batch_size"],
        "total_seconds_per_repeat": totals, "median_batch_seconds": float(np.median(totals)),
        "mean_market_seconds": float(np.mean(per_market)), "p50_market_seconds": percentile(per_market, 50),
        "p95_market_seconds": percentile(per_market, 95),
        "first_market_seconds": [r["total_seconds"] for r in market_rows if r["market"] == 0],
        "hot_initial_cache": initial_cache, "final_cache": predictor.cache_info(),
        "baseline_peak_rss_mib": baseline_peak, "peak_rss_mib": peak_rss_mib(),
        "alpha": request["alpha"], "penalty": request["penalty"],
        "market_seed": request["market_seed"], "pair_split": request["pair_split"],
        "device": "cpu", "dtype": "float32", "threads": request["threads"],
        "rows": market_rows, "pid": os.getpid(),
        "timing_scope": "For each real market: candidate construction -> joined or factorized full scoring -> greedy allocation. Static data/World/model loading and post-hoc validity/hash auditing excluded equally. Cold cache is built once at the first market in each fresh 24-market batch, then reused; hot cache is built before the measured batch.",
        "memory_scope": "Fresh worker ru_maxrss across all repetitions, including static data, World, full candidate arrays, outputs and any cache."}


def worker_main(path: Path):
    request = read_json(path)
    result = score_worker(request) if request["kind"] == "scoring" else recommendation_worker(request)
    dump_json(request["result"], result)
    print(json.dumps({k: result[k] for k in ["kind", "mode", "peak_rss_mib"]}), flush=True)


def run_worker(request: dict, out: Path, label: str):
    request["result"] = str(out / "workers" / f"{label}.json")
    path = out / "requests" / f"{label}.json"
    dump_json(path, request)
    log = out / "logs" / f"{label}.log"; log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running {label}", flush=True)
    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = str(request["threads"])
    with log.open("w") as stream:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(path)],
                       cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return read_json(request["result"])


def compare_predictions(reference: np.ndarray, alternative: np.ndarray, floor=1e-6):
    difference = np.abs(reference.astype(np.float64) - alternative.astype(np.float64))
    relative = difference / np.maximum(np.abs(reference), floor)
    index = int(np.argmax(difference))
    return {"max_absolute_error": float(difference[index]), "mean_absolute_error": float(difference.mean()),
            "max_relative_error": float(relative.max()), "p95_relative_error": percentile(relative, 95),
            "relative_denominator_floor": floor, "worst_row": index,
            "ordinary_at_worst": float(reference[index]), "factorized_at_worst": float(alternative[index]),
            "absolute_tolerance": 1e-5, "absolute_tolerance_pass": bool(difference.max() <= 1e-5)}


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main(args):
    checkpoint, tables, source, config = (resolved(x) for x in [args.checkpoint, args.tables, args.candidates, args.config])
    for p in [checkpoint, tables, source, config]:
        if not p.is_file():
            raise FileNotFoundError(p)
    out = resolved(args.output); out.mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(exist_ok=True); (out / "indices").mkdir(exist_ok=True)
    with np.load(source) as f:
        count = len(f["u"])
        for k in CANDIDATE_KEYS:
            if len(f[k]) != count:
                raise ValueError("Candidate arrays have inconsistent lengths")
    rng = np.random.default_rng(args.seed)
    longest = rng.integers(count, size=max(args.counts), dtype=np.int32)
    workloads = []
    for n in args.counts:
        path = out / "indices" / f"source_indices_{n}.npy"
        np.save(path, longest[:n])
        workloads.append({"n": n, "path": str(path), "unique_source_rows": int(np.unique(longest[:n]).size),
                          "source_rows": count, "sampling": "Uniform with replacement; each entire stored row and its original context are preserved; smaller counts use the prefix of the same sampled sequence."})
    common = {"checkpoint": str(checkpoint), "tables": str(tables), "threads": args.threads,
              "repeats": args.repeats}
    scoring, scoring_flat, correctness = [], [], []
    for workload in workloads:
        for batch_size in args.batch_sizes:
            results = {}
            for mode in ["ordinary", "cold_factorized", "hot_factorized"]:
                label = f"scoring_n{workload['n']}_b{batch_size}_{mode}"
                request = {**common, "kind": "scoring", "mode": mode, "indices": workload["path"],
                           "source_candidates": str(source), "batch_size": batch_size,
                           "predictions": str(out / "predictions" / f"{label}.npy")}
                results[mode] = run_worker(request, out, label)
            reference_path = out / "predictions" / f"scoring_n{workload['n']}_b{batch_size}_ordinary.npy"
            reference = np.load(reference_path)
            ordinary_seconds = results["ordinary"]["median_seconds"]
            for mode, result in results.items():
                pred_path = out / "predictions" / f"scoring_n{workload['n']}_b{batch_size}_{mode}.npy"
                if mode != "ordinary":
                    difference = compare_predictions(reference, np.load(pred_path))
                    difference.update(candidate_count=workload["n"], batch_size=batch_size, mode=mode,
                                      source_row_at_worst=int(longest[difference["worst_row"]]))
                    correctness.append(difference)
                    if results[mode]["workload_sha256"] != results["ordinary"]["workload_sha256"]:
                        raise AssertionError("Methods used different workloads")
                result["speedup_vs_ordinary"] = ordinary_seconds / result["median_seconds"]
                scoring.append(result)
                scoring_flat.append({k: result[k] for k in ["candidate_count", "batch_size", "mode", "median_seconds", "p95_seconds", "rows_per_second", "speedup_vs_ordinary", "peak_rss_mib"]})
                if not args.keep_predictions:
                    pred_path.unlink()
    recommendation, recommendation_flat, decision_checks = [], [], []
    if not args.skip_recommendation:
        for batch_size in args.batch_sizes:
            results = {}
            for mode in ["ordinary", "cold_factorized", "hot_factorized"]:
                label = f"recommendation_b{batch_size}_{mode}"
                request = {**common, "kind": "recommendation", "mode": mode, "config": str(config),
                           "batch_size": batch_size, "markets": args.markets, "pair_split": args.pair_split,
                           "market_seed": args.seed + 70000, "alpha": args.alpha, "penalty": args.penalty}
                results[mode] = run_worker(request, out, label)
            for mode, result in results.items():
                result["speedup_vs_ordinary"] = results["ordinary"]["median_batch_seconds"] / result["median_batch_seconds"]
                recommendation.append(result)
                recommendation_flat.append({k: result[k] for k in ["batch_size", "mode", "market_count", "median_batch_seconds", "mean_market_seconds", "p95_market_seconds", "speedup_vs_ordinary", "peak_rss_mib"]})
                if mode != "ordinary":
                    for reference, alternative in zip(results["ordinary"]["rows"], result["rows"]):
                        decision_checks.append({"batch_size": batch_size, "mode": mode, "repeat": reference["repeat"], "market": reference["market"],
                            "candidate_pool_equal": reference["candidate_sha256"] == alternative["candidate_sha256"],
                            "selected_indices_equal": reference["selected_indices"] == alternative["selected_indices"],
                            "ordinary_selected": reference["selected_indices"], "factorized_selected": alternative["selected_indices"]})
    summary = {"checkpoint": str(checkpoint.relative_to(ROOT)), "checkpoint_sha256": sha256(checkpoint),
        "tables": str(tables.relative_to(ROOT)), "tables_sha256": sha256(tables),
        "source_candidates": str(source.relative_to(ROOT)), "source_sha256": sha256(source),
        "config": str(config.relative_to(ROOT)), "config_sha256": sha256(config),
        "seed": args.seed, "threads": args.threads, "repeats": args.repeats,
        "workloads": workloads, "scoring": scoring, "numerical_correctness": correctness,
        "recommendation": recommendation, "decision_checks": decision_checks,
        "all_absolute_error_checks_pass": all(c["absolute_tolerance_pass"] for c in correctness),
        "all_candidate_pools_equal": None if args.skip_recommendation else all(c["candidate_pool_equal"] for c in decision_checks),
        "all_decisions_equal": None if args.skip_recommendation else all(c["selected_indices_equal"] for c in decision_checks),
        "gpu_tested": False, "large_workload_reuses_source_rows": True,
        "interpretation": "Speedups apply only to this checkpoint, sampled workload, batch size, hardware and cache condition. Scoring results are not full recommendation latency. Full pipeline results are reported separately. ru_maxrss is per fresh method worker, includes common process overhead and remains a high-water mark across its repetitions."}
    dump_json(out / "inference_benchmark.json", summary)
    write_csv(out / "scoring.csv", scoring_flat); write_csv(out / "recommendation.csv", recommendation_flat)
    dump_json(resolved(args.verification_output), {
        "summary": str((out / "inference_benchmark.json").relative_to(ROOT)),
        "numerical_comparisons": len(correctness), "max_absolute_error": max(c["max_absolute_error"] for c in correctness),
        "absolute_error_pass": summary["all_absolute_error_checks_pass"], "decision_comparisons": len(decision_checks),
        "candidate_pool_equal": summary["all_candidate_pools_equal"], "decisions_equal": summary["all_decisions_equal"],
        "recommendation_tested": not args.skip_recommendation, "gpu_tested": False})
    print(json.dumps({k: summary[k] for k in ["all_absolute_error_checks_pass", "all_candidate_pools_equal", "all_decisions_equal"]}), flush=True)
    if any(summary[k] is False for k in ["all_absolute_error_checks_pass", "all_candidate_pools_equal", "all_decisions_equal"]):
        raise SystemExit("Benchmark completed with a numerical/decision correctness failure; inspect saved evidence")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path)
    p.add_argument("--checkpoint")
    p.add_argument("--tables", default="data/observable_features.npz")
    p.add_argument("--candidates", default="data/simulation/coordination/validation.npz")
    p.add_argument("--config", default="configs/cpu_rebuild.json")
    p.add_argument("--output", default="results/performance")
    p.add_argument("--verification-output", default="audit/factorized_performance_verification.json",
                   help="Verification JSON path; set a separate path when benchmarking a distinct checkpoint/version.")
    p.add_argument("--counts", nargs="+", type=int, default=[10000, 100000, 1000000])
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1024, 8192])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--markets", type=int, default=24)
    p.add_argument("--pair-split", choices=["train", "validation", "test"], default="validation")
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--penalty", type=float, default=0.0)
    p.add_argument("--keep-predictions", action="store_true")
    p.add_argument("--skip-recommendation", action="store_true")
    args = p.parse_args()
    if not args.worker and not args.checkpoint:
        p.error("--checkpoint is required")
    if min(args.counts) < 1 or min(args.batch_sizes) < 1 or args.repeats < 1 or args.markets < 1:
        p.error("counts, batch sizes, repeats and markets must be positive")
    return args


if __name__ == "__main__":
    args = parse_args()
    worker_main(args.worker) if args.worker else main(args)

# 测量模型预测速度
