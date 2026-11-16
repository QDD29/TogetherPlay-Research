"""CUDA-only inference ablation on real Steam owned-catalog held-out play labels.

No fitting and no simulated joint feedback. The existing LightGCN export is
frozen. Social propagation and matrix scoring run on CUDA; sorting and metrics
run on CPU. --smoke-metrics checks only tiny hand-constructed CPU examples.
"""
from __future__ import annotations

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import hashlib
import json
import math
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

STUDY = Path(__file__).resolve().parents[1]
WORKSPACE = STUDY.parent
DEFAULT_BASE = WORKSPACE / ".togetherplay_work/baseline"
ALPHAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
EXPERIMENT_SEED = 17
PERMUTATION_SEEDS = (EXPERIMENT_SEED,)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def user_metric(owned, labels, scores, split):
    """Exact candidate filter and game-index tie convention of verify_backbone."""
    if split not in (2, 3):
        raise ValueError("Only validation=2 and test=3 are supported")
    eligible = owned[(labels != 1) & ((labels != 2) if split == 3 else True)]
    targets = owned[labels == split]
    if not len(targets):
        raise AssertionError("Ranking user has no target")
    if not np.isfinite(scores[eligible]).all():
        raise AssertionError("Nonfinite eligible score")
    order = np.lexsort((eligible, -scores[eligible]))
    top = eligible[order[:20]]
    hits = np.isin(top, targets)
    discount = 1.0 / np.log2(np.arange(2, len(top) + 2))
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(20, len(targets))))
    return dict(recall20=float(hits.sum() / len(targets)),
                ndcg20=float(np.dot(hits, discount) / ideal),
                targets=len(targets), eligible=len(eligible), top=top)


def smoke_metrics():
    # Train-positive exclusion, validation eligibility, test validation exclusion,
    # and stable ascending game-id ordering for exactly tied scores.
    owned = np.array([0, 1, 2, 3, 4], np.int64)
    labels = np.array([1, 2, 3, 0, 3], np.int64)
    scores = np.array([100.0, 0.5, 0.5, 0.5, 0.5], np.float32)
    val = user_metric(owned, labels, scores, 2)
    test = user_metric(owned, labels, scores, 3)
    np.testing.assert_array_equal(val["top"], [1, 2, 3, 4])
    np.testing.assert_array_equal(test["top"], [2, 3, 4])
    assert val["recall20"] == 1 and val["ndcg20"] == 1
    assert test["recall20"] == 1
    np.testing.assert_allclose(test["ndcg20"], (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3)))
    # Cutoff matters: both positive targets lie outside the tied top-20 list.
    many = np.arange(25)
    many_labels = np.zeros(25, np.int64)
    many_labels[-2:] = 3
    cutoff = user_metric(many, many_labels, np.zeros(25, np.float32), 3)
    assert cutoff["recall20"] == cutoff["ndcg20"] == 0
    print(json.dumps({"status": "PASS", "scope": "CPU tiny metric smoke only; no model scoring/training"}))


def social_embedding(torch, users, edges, device):
    n_users = len(users)
    rows = np.r_[edges[:, 0], edges[:, 1]]
    columns = np.r_[edges[:, 1], edges[:, 0]]
    adjacency = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, columns)), shape=(n_users, n_users))
    degree = np.asarray(adjacency.sum(1)).ravel()
    adjacency.data /= np.repeat(np.maximum(degree, 1), np.diff(adjacency.indptr))
    graph = torch.sparse_csr_tensor(
        torch.from_numpy(adjacency.indptr.astype(np.int64)).to(device),
        torch.from_numpy(adjacency.indices.astype(np.int64)).to(device),
        torch.from_numpy(adjacency.data).to(device), size=adjacency.shape, device=device)
    assert graph.device.type == users.device.type == "cuda"
    result = torch.sparse.mm(graph, users)
    isolated = torch.from_numpy(degree == 0).to(device)
    result[isolated] = users[isolated]
    return result, degree


def ranking(torch, users, games, ptr, item, labels, split, batch_users, device):
    assert users.device.type == games.device.type == "cuda"
    rows, top_users, top_items = [], [], []
    started = time.perf_counter()
    for start in range(0, len(users), batch_users):
        stop = min(start + batch_users, len(users))
        scores = (users[start:stop] @ games.T).cpu().numpy()
        for local, user in enumerate(range(start, stop)):
            positions = slice(ptr[user], ptr[user + 1])
            value = user_metric(item[positions], labels[positions], scores[local], split)
            top = value.pop("top")
            rows.append(dict(user=user, **value))
            top_users.extend([user] * len(top))
            top_items.extend(top.tolist())
    torch.cuda.synchronize(device)
    frame = pd.DataFrame(rows)
    summary = dict(split=split, users=len(frame), recall20=float(frame.recall20.mean()),
                   ndcg20=float(frame.ndcg20.mean()), scoring_and_metric_seconds=time.perf_counter() - started)
    return summary, frame, np.asarray(top_users, np.int32), np.asarray(top_items, np.int32)


def save_ranking(output, label, split, result):
    summary, frame, top_users, top_items = result
    frame.to_csv(output / "per_user" / f"{label}_split{split}.csv.gz", index=False, compression="gzip")
    np.savez_compressed(output / "top20" / f"{label}_split{split}.npz", users=top_users, game_index=top_items)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output", type=Path, default=STUDY / "results/real_graph")
    parser.add_argument("--batch-users", type=int, default=64)
    parser.add_argument("--baseline-atol", type=float, default=1e-6)
    parser.add_argument("--smoke-metrics", action="store_true")
    args = parser.parse_args()
    if args.smoke_metrics:
        smoke_metrics()
        return
    if args.batch_users < 1 or args.baseline_atol < 0:
        raise ValueError("Invalid batch size or metric tolerance")
    root, output = args.source_root.resolve(), args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Preserve existing outputs; use a fresh --output directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "per_user").mkdir()
    (output / "top20").mkdir()
    input_names = ["data/dense_capped2000/interactions.npz", "data/dense_capped2000/friendships.csv.gz",
                   "checkpoints/backbone/embeddings.npz", "results/backbone_metrics.csv",
                   "audit/backbone_selection_frozen.json", "scripts/verify_new_run.py"]
    protocol = dict(study="Real played-label social residual inference ablation", evidence="real Steam observed play labels; constructed random holdout, not future behavior",
                    source_root=str(root), alphas=list(ALPHAS), experiment_seed=EXPERIMENT_SEED,
                    permutation_seeds=list(PERMUTATION_SEEDS),
                    selection="Maximum validation split=2 NDCG@20; exact ties choose smaller alpha; freeze every graph before any test scoring",
                    score="((1-alpha)*frozen_user_embedding + alpha*mean_train_friend_embedding) @ frozen_game_embedding.T",
                    candidate_rule="owned games; exclude split1 for validation; exclude splits1,2 for test; retain split0 unplayed candidates",
                    tie_rule="Descending score, then ascending game_index", k=20,
                    zero_degree="Fall back to user's frozen original embedding", retrained=False,
                    social_graph="Only pair_split=train; undirected mean; negative controls globally permute endpoint labels and preserve degree multiset, not each user's degree",
                    test_rule="One evaluation for baseline and each validation-selected graph; no test alpha sweep",
                    baseline_absolute_tolerance=args.baseline_atol, batch_users=args.batch_users,
                    limitations=["Known users and owned catalog, not cold-start or full-catalog retrieval", "Existing backbone already validation-selected", "One frozen embedding checkpoint and fixed seed17 only, no multi-seed stability claim", "One graph permutation is a negative control, not an independent dataset replication", "No real invitation, joint enjoyment or causal social-effect evidence"],
                    command=[sys.executable, *sys.argv], source_hashes={name:sha(root / name) for name in input_names},
                    gpu_runtime_sha256=sha(WORKSPACE / "local_reproduction_results/gpu_runtime.py"),
                    code_sha256=sha(__file__), started_utc=datetime.now(timezone.utc).isoformat())
    dump(output / "protocol.json", protocol)
    metadata = dict(status="RUNNING", protocol_sha256=sha(output / "protocol.json"))
    dump(output / "metadata.json", metadata)
    def record_failure(exception_type, exception, exception_traceback):
        current = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
        current.update(status="FAIL", error="".join(traceback.format_exception(exception_type, exception, exception_traceback)),
                       failed_utc=datetime.now(timezone.utc).isoformat())
        dump(output / "metadata.json", current)
        sys.__excepthook__(exception_type, exception, exception_traceback)
    sys.excepthook = record_failure
    import torch
    sys.path.insert(0, str(WORKSPACE / "local_reproduction_results"))
    from gpu_runtime import setup_cuda
    device = setup_cuda(torch)
    torch.manual_seed(EXPERIMENT_SEED)
    np.random.seed(EXPERIMENT_SEED)
    torch.set_num_threads(4)
    metadata.update(python=sys.version, platform=platform.platform(), numpy=np.__version__, torch=torch.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device), device=str(device),
                    deterministic=torch.are_deterministic_algorithms_enabled(), fp32_precision=torch.backends.cuda.matmul.fp32_precision)
    dump(output / "metadata.json", metadata)
    with np.load(root / input_names[0], allow_pickle=False) as source:
        ptr, item, labels, shape = [source[key] for key in ["indptr", "game_index", "positive_split", "shape"]]
    with np.load(root / input_names[2], allow_pickle=False) as export:
        user_np, game_np = export["users"], export["games"]
    assert user_np.shape[0] == shape[0] and game_np.shape[0] == shape[1] and user_np.shape[1] == game_np.shape[1]
    assert np.isfinite(user_np).all() and np.isfinite(game_np).all()
    friends = pd.read_csv(root / input_names[1])
    edges = friends.loc[friends.pair_split == "train", ["user_u", "user_v"]].to_numpy(np.int64)
    assert len(edges) and edges.min() >= 0 and edges.max() < shape[0]
    assert not (edges[:, 0] == edges[:, 1]).any()
    assert len(np.unique(np.sort(edges, axis=1), axis=0)) == len(edges)
    user_gpu = torch.from_numpy(np.ascontiguousarray(user_np, dtype=np.float32)).to(device)
    game_gpu = torch.from_numpy(np.ascontiguousarray(game_np, dtype=np.float32)).to(device)
    recorded = pd.read_csv(root / "results/backbone_metrics.csv")
    validation, test, selections, graph_details, checks = [], [], {}, {}, []
    started = time.perf_counter()
    with torch.inference_mode():
        base_val_result = ranking(torch, user_gpu, game_gpu, ptr, item, labels, 2, args.batch_users, device)
        base_val = save_ranking(output, "base_alpha0", 2, base_val_result)
        validation.append(dict(graph="base", alpha=0.0, **base_val))
        representations = {}
        for graph_name, seed in [("social", None)] + [(f"shuffled_{s}", s) for s in PERMUTATION_SEEDS]:
            graph_edges = edges if seed is None else np.random.default_rng(seed).permutation(len(user_np))[edges]
            neighbor_gpu, degree = social_embedding(torch, user_gpu, graph_edges, device)
            graph_details[graph_name] = dict(permutation_seed=seed, edges=len(edges), isolated_users=int((degree == 0).sum()),
                                            endpoint_sha256=hashlib.sha256(graph_edges.tobytes()).hexdigest(),
                                            degree_sha256=hashlib.sha256(degree.tobytes()).hexdigest())
            # alpha=0 is exactly the same frozen baseline, reused without scoring.
            candidates = [dict(graph=graph_name, alpha=0.0, **base_val)]
            validation.append(candidates[0])
            for alpha in ALPHAS[1:]:
                combined = (1.0 - alpha) * user_gpu + alpha * neighbor_gpu
                result = ranking(torch, combined, game_gpu, ptr, item, labels, 2, args.batch_users, device)
                metric = save_ranking(output, f"{graph_name}_alpha{alpha:g}", 2, result)
                row = dict(graph=graph_name, alpha=alpha, **metric)
                candidates.append(row)
                validation.append(row)
                print(json.dumps(row), flush=True)
            winner = min(candidates, key=lambda row: (-row["ndcg20"], row["alpha"]))
            alpha = winner["alpha"]
            selections[graph_name] = dict(alpha=alpha, validation_ndcg20=winner["ndcg20"], validation_recall20=winner["recall20"])
            representations[graph_name] = user_gpu if alpha == 0 else (1.0-alpha)*user_gpu + alpha*neighbor_gpu
        pd.DataFrame(validation).to_csv(output / "validation_metrics.csv", index=False)
        dump(output / "selection_frozen.json", dict(selections=selections, graph_details=graph_details,
             validation_metrics_sha256=sha(output / "validation_metrics.csv"), frozen_before_test=True,
             alpha_zero_per_user_reference="per_user/base_alpha0_split2.csv.gz", created_utc=datetime.now(timezone.utc).isoformat()))
        selection_hash = sha(output / "selection_frozen.json")
        # No split3 scoring occurs above this point.
        for graph_name, representation in [("base", user_gpu), *representations.items()]:
            alpha = 0.0 if graph_name == "base" else selections[graph_name]["alpha"]
            result = ranking(torch, representation, game_gpu, ptr, item, labels, 3, args.batch_users, device)
            metric = save_ranking(output, f"{graph_name}_selected_alpha{alpha:g}", 3, result)
            row = dict(graph=graph_name, alpha=alpha, **metric)
            test.append(row)
            print(json.dumps(row), flush=True)
    pd.DataFrame(test).to_csv(output / "test_metrics.csv", index=False)
    for split, actual in [(2, base_val), (3, test[0])]:
        reference = recorded[(recorded.model == "LightGCN") & (recorded.split == split)]
        assert len(reference) == 1
        reference = reference.iloc[0]
        for metric in ("recall20", "ndcg20"):
            delta = abs(actual[metric] - float(reference[metric]))
            checks.append(dict(split=split, metric=metric, actual=actual[metric], historical=float(reference[metric]),
                               absolute_difference=delta, tolerance=args.baseline_atol, passed=delta <= args.baseline_atol))
        assert actual["users"] == int(reference["users"])
    dump(output / "baseline_comparison.json", checks)
    assert sha(output / "selection_frozen.json") == selection_hash
    passed = all(row["passed"] for row in checks)
    metadata.update(status="PASS" if passed else "BASELINE_MISMATCH", elapsed_seconds=time.perf_counter()-started,
                    selection_sha256=selection_hash, validation_metric_rows=len(validation), test_metric_rows=len(test),
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device), completed_utc=datetime.now(timezone.utc).isoformat(),
                    output_hashes={str(path.relative_to(output)):sha(path) for path in output.rglob("*") if path.is_file() and path.name != "metadata.json"})
    dump(output / "metadata.json", metadata)
    if not passed:
        raise AssertionError("Frozen baseline disagrees with historical metrics beyond declared tolerance; inspect baseline_comparison.json")
    print("PASS: validation-selected real-graph ablation; no retraining or synthetic feedback", flush=True)


if __name__ == "__main__":
    main()
