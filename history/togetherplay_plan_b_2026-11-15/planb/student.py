"""Direct net-utility regression; independent TabM-style adaptation, not official TabM.

The BatchEnsembleLinear/DenseMLPCore/TabMCore code is reused from the project's
read-only baseline/src/togetherplay/models.py. No runtime import touches that tree.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

class BatchEnsembleLinear(nn.Module):
    """One shared W and K branch-specific input/output scales and biases."""

    def __init__(self, in_features: int, out_features: int, branches: int, diverse_input: bool = False):
        super().__init__()
        self.in_features, self.out_features, self.branches = in_features, out_features, branches
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.r = nn.Parameter(torch.ones(branches, in_features))
        self.s = nn.Parameter(torch.ones(branches, out_features))
        self.bias = nn.Parameter(torch.empty(branches, out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        with torch.no_grad():
            base = self.weight.new_empty(out_features).uniform_(-in_features ** -0.5, in_features ** -0.5)
            self.bias.copy_(base.expand_as(self.bias))
            if diverse_input and branches > 1:
                self.r.bernoulli_(0.5).mul_(2).sub_(1)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        return F.linear(x * self.r, self.weight) * self.s + self.bias

    def effective_affine(self) -> tuple[Tensor, Tensor]:
        # K x H x D: a representation for exact linear factorization only.
        w = self.weight.unsqueeze(0) * self.r.unsqueeze(1) * self.s.unsqueeze(2)
        return w, self.bias


class DenseMLPCore(nn.Module):
    branches = 1

    def __init__(self, input_dim: int, width: int, depth: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(input_dim if i == 0 else width, width) for i in range(depth)])
        self.head = nn.Linear(width, 1)
        self.dropout = nn.Dropout(dropout)

    def forward_members(self, x: Tensor) -> Tensor:
        return self.after_first(self.layers[0](x).unsqueeze(1))

    def after_first(self, z: Tensor) -> Tensor:
        h = self.dropout(F.relu(z[:, 0]))
        for layer in self.layers[1:]:
            h = self.dropout(F.relu(layer(h)))
        return self.head(h)

    def first_affine(self) -> tuple[Tensor, Tensor]:
        first = self.layers[0]
        return first.weight.unsqueeze(0), first.bias.unsqueeze(0)


class TabMCore(nn.Module):
    """BatchEnsemble hidden blocks and an independent scalar head per branch.

    Only first-layer input scalings differ at initialization; subsequent scales,
    branch biases, and independent output heads start equal across branches.
    """

    def __init__(self, input_dim: int, width: int, depth: int, branches: int, dropout: float):
        super().__init__()
        self.branches = branches
        self.layers = nn.ModuleList([
            BatchEnsembleLinear(input_dim if i == 0 else width, width, branches, diverse_input=(i == 0))
            for i in range(depth)
        ])
        self.head_weight = nn.Parameter(torch.empty(branches, width))
        self.head_bias = nn.Parameter(torch.empty(branches))
        self.dropout = nn.Dropout(dropout)
        with torch.no_grad():
            self.head_weight.copy_(torch.empty(width).uniform_(-width ** -0.5, width ** -0.5).expand(branches, -1))
            self.head_bias.copy_(torch.empty(1).uniform_(-width ** -0.5, width ** -0.5).expand(branches))

    def forward_members(self, x: Tensor) -> Tensor:
        return self.after_first(self.layers[0](x))

    def after_first(self, z: Tensor) -> Tensor:
        h = self.dropout(F.relu(z))
        for layer in self.layers[1:]:
            h = self.dropout(F.relu(layer(h)))
        return (h * self.head_weight).sum(-1) + self.head_bias

    def first_affine(self) -> tuple[Tensor, Tensor]:
        return self.layers[0].effective_affine()


SEED = 17
IMPLEMENTATION = "independent TabM-style shared-weight BatchEnsemble adaptation; not official TabM"


@dataclass(frozen=True)
class TrainConfig:
    kind: str = "tabm"
    width: int = 64
    depth: int = 2
    branches: int = 8
    dropout: float = 0.0
    epochs: int = 250
    patience: int = 30
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    rank_weight: float = 0.0
    ablation: str = "full"
    device: str = "cuda"
    smoke: bool = False
    seed: int = SEED


def set_seed(seed: int = SEED) -> None:
    if seed != SEED:
        raise ValueError("This study freezes all runs to seed 17")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def require_device(device: str, smoke: bool = False) -> torch.device:
    result = torch.device(device)
    if result.type != "cuda" and not smoke:
        raise RuntimeError("Formal neural training/inference requires CUDA; CPU is smoke-only")
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing a silent CPU fallback")
    return result


def assert_grouped_splits(train_rows: list[dict], validation_rows: list[dict]) -> None:
    if not train_rows or not validation_rows:
        raise ValueError("Nonempty train and validation rows required")
    if any(r["split"] != "train" for r in train_rows):
        raise ValueError("Fit accepts train rows only, never test labels")
    if any(r["split"] != "validation" for r in validation_rows):
        raise ValueError("Early stopping accepts validation rows only")
    if {r["context_id"] for r in train_rows} & {r["context_id"] for r in validation_rows}:
        raise ValueError("Context leakage across train/validation")
    for rows in (train_rows, validation_rows):
        if len({(r["context_id"], r["action"]) for r in rows}) != len(rows):
            raise ValueError("Duplicate action labels")
        if any(not math.isfinite(float(r["y"])) for r in rows):
            raise ValueError("Nonfinite labels")
        if any(r["action"] == "none" and float(r["y"]) != 0 for r in rows):
            raise ValueError("none must have exactly zero net utility")


def _feature_dict(row: dict, feature_fn=None) -> dict:
    result = feature_fn(row) if feature_fn else row["X_pre"]
    forbidden = {"y", "y_sim", "state", "s", "final_state", "feedback", "feedback_mask",
                 "experiences", "accept", "accepted", "trace", "teacher_trace", "final_decisions"}
    if any(str(k).lower() in forbidden or any(t in str(k).lower() for t in ("trace", "outcome", "post_", "final_")) for k in result):
        raise ValueError("Post-outcome fields cannot enter X_pre")
    if not result or any(not isinstance(v, (int, float, np.number)) or not math.isfinite(float(v)) for v in result.values()):
        raise ValueError("X_pre must be a nonempty finite numeric feature dictionary")
    return result


def feature_names(rows: list[dict], ablation: str = "full", feature_fn=None) -> list[str]:
    if ablation not in {"full", "noPersona", "noMemory"}:
        raise ValueError("Unknown ablation")
    names = sorted(_feature_dict(rows[0], feature_fn))
    if any(set(_feature_dict(r, feature_fn)) != set(names) for r in rows):
        raise ValueError("Inconsistent X_pre schema")
    if ablation == "noPersona":
        # data.pre_features uses role-prefixed names, not a persona namespace.
        persona_keys = {f"{r}_{k}" for r in ("u", "v") for k in
                        ("interest", "fatigue", "trust", "coordination_tolerance", "prefers_easy")}
        persona_keys |= {"availability_overlap"}
        names = [n for n in names if "persona" not in n.lower() and n not in persona_keys
                 and not any(n.startswith(f"{r}_{prefix}") for r in ("u", "v")
                             for prefix in ("role_", "style_", "available_"))]
    elif ablation == "noMemory":
        names = [n for n in names if "memory" not in n.lower()]
    if not names:
        raise ValueError("Ablation removed all features")
    return names


def matrix(rows: list[dict], names: list[str], feature_fn=None) -> np.ndarray:
    features = [_feature_dict(r, feature_fn) for r in rows]
    return np.asarray([[float(f[n]) for n in names] for f in features], dtype=np.float32)


class Student(nn.Module):
    def __init__(self, names: list[str], config: TrainConfig):
        super().__init__()
        if config.kind not in {"tabm", "mlp"} or config.width < 1 or config.depth < 1 or config.branches < 1:
            raise ValueError("Invalid model configuration")
        self.names, self.config = names, config
        self.core = (TabMCore(len(names), config.width, config.depth, config.branches, config.dropout)
                     if config.kind == "tabm" else DenseMLPCore(len(names), config.width, config.depth, config.dropout))
        self.register_buffer("mean", torch.zeros(len(names)))
        self.register_buffer("scale", torch.ones(len(names)))
        self.train_context_ids: set[str] = set()
        self.validation_context_ids: set[str] = set()

    def forward_members(self, x: Tensor) -> Tensor:
        return self.core.forward_members((x - self.mean) / self.scale)

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_members(x).mean(1)


def branch_mse(predictions: Tensor, y: Tensor) -> Tensor:
    return (predictions - y[:, None]).square().mean()


def pairwise_loss(predictions: Tensor, y: Tensor, context_ids: list[str]) -> Tensor:
    """Optional logistic ranking over non-tied actions in the same context only."""
    pred = predictions.mean(1)
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(context_ids):
        groups.setdefault(c, []).append(i)
    left, right = [], []
    for indices in groups.values():
        for at, i in enumerate(indices):
            for j in indices[at + 1:]:
                left.append(i)
                right.append(j)
    if not left:
        return pred.sum() * 0
    l = torch.tensor(left, device=y.device)
    r = torch.tensor(right, device=y.device)
    signs = torch.sign(y[l] - y[r])
    mask = signs != 0
    if not mask.any():
        return pred.sum() * 0
    return F.softplus(-signs[mask] * (pred[l] - pred[r])[mask]).mean()


def _hash_rows(rows: list[dict], names: list[str]) -> str:
    stable = [{"context_id": r["context_id"], "action": r["action"], "y": r["y"],
               "X_pre": {n: float(r["X_pre"][n]) for n in names}} for r in rows]
    return hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def train_student(train_rows: list[dict], validation_rows: list[dict], output_dir: str | Path,
                  config: TrainConfig | dict | None = None, feature_fn=None) -> Student:
    """No test argument: fit transforms and loss on train, choose epoch on validation MSE."""
    config = TrainConfig(**config) if isinstance(config, dict) else config or TrainConfig()
    if config.epochs < 1 or config.patience < 1 or config.batch_size < 1:
        raise ValueError("Positive epochs, patience and batch size required")
    assert_grouped_splits(train_rows, validation_rows)
    device = require_device(config.device, config.smoke)
    set_seed(config.seed)
    names = feature_names(train_rows, config.ablation, feature_fn)
    model = Student(names, config).to(device)
    model.train_context_ids = {r["context_id"] for r in train_rows}
    model.validation_context_ids = {r["context_id"] for r in validation_rows}
    x = torch.tensor(matrix(train_rows, names, feature_fn), device=device)
    y = torch.tensor([r["y"] for r in train_rows], dtype=torch.float32, device=device)
    vx = torch.tensor(matrix(validation_rows, names, feature_fn), device=device)
    vy = torch.tensor([r["y"] for r in validation_rows], dtype=torch.float32, device=device)
    vn = torch.tensor([r["action"] == "none" for r in validation_rows], device=device)
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(train_rows):
        groups.setdefault(r["context_id"], []).append(i)
    generator = np.random.default_rng(SEED)
    best, best_epoch, stale, logs = float("inf"), 0, 0, []
    best_state = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        context_order = generator.permutation(list(groups))
        batches, current = [], []
        for ctx in context_order:
            if current and len(current) + len(groups[ctx]) > config.batch_size:
                batches.append(current)
                current = []
            current.extend(groups[ctx])
        if current:
            batches.append(current)
        train_loss = 0.0
        for ids in batches:
            idx = torch.tensor(ids, device=device)
            optimizer.zero_grad(set_to_none=True)
            members = model.forward_members(x[idx])
            loss = branch_mse(members, y[idx])
            if config.rank_weight:
                loss = loss + config.rank_weight * pairwise_loss(members, y[idx], [train_rows[i]["context_id"] for i in ids])
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(ids)
        model.eval()
        with torch.no_grad():
            vp = model(vx).masked_fill(vn, 0.0)
            val = float((vp - vy).square().mean())
        if not math.isfinite(val):
            raise RuntimeError("Nonfinite validation loss")
        logs.append({"epoch": epoch, "train_loss": train_loss / len(train_rows), "validation_mse": val})
        if val < best - 1e-10:
            best, best_epoch, stale = val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= config.patience:
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "best.pt").open("wb") as checkpoint_file:
        torch.save({"state_dict": model.state_dict(), "names": names, "config": asdict(config),
                    "train_context_ids": sorted(model.train_context_ids),
                    "validation_context_ids": sorted(model.validation_context_ids)}, checkpoint_file)
    _write_json(output / "training_log.json", logs)
    # Materialize only prefeatures for reproducible hashing; no teacher trace is retained.
    hash_train = [dict(r, X_pre=_feature_dict(r, feature_fn)) for r in train_rows]
    hash_val = [dict(r, X_pre=_feature_dict(r, feature_fn)) for r in validation_rows]
    provenance = {"implementation": IMPLEMENTATION, "seed": SEED, "config": asdict(config),
                  "features": names, "train_hash": _hash_rows(hash_train, names),
                  "validation_hash": _hash_rows(hash_val, names), "test_labels_used_in_fit": False,
                  "best_epoch": best_epoch, "best_validation_mse": best,
                  "training_wall_seconds_cuda_synchronized": elapsed,
                  "scorer_parameters_excludes_lightgcn": sum(p.numel() for p in model.parameters()),
                  "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  "torch_version": torch.__version__, "cpu_smoke_only": config.smoke}
    _write_json(output / "provenance.json", provenance)
    model.provenance = provenance
    return model


def load_student(checkpoint: str | Path, device: str = "cuda", smoke: bool = False) -> Student:
    target = require_device(device, smoke)
    payload = torch.load(checkpoint, map_location=target, weights_only=False)
    config = TrainConfig(**{**payload["config"], "device": device, "smoke": smoke})
    model = Student(payload["names"], config).to(target)
    model.load_state_dict(payload["state_dict"])
    model.train_context_ids = set(payload["train_context_ids"])
    model.validation_context_ids = set(payload["validation_context_ids"])
    return model.eval()


@torch.no_grad()
def predict_student(model: Student, rows: list[dict], feature_fn=None, repeats: int = 20) -> tuple[np.ndarray, dict]:
    if not rows or repeats < 1:
        raise ValueError("Nonempty rows and positive timing repeats required")
    device = require_device(str(next(model.parameters()).device), model.config.smoke)
    model.eval()
    start = time.perf_counter()
    x = torch.tensor(matrix(rows, model.names, feature_fn), device=device)
    none = torch.tensor([r["action"] == "none" for r in rows], device=device)
    for _ in range(5):
        model(x).masked_fill(none, 0.0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(repeats):
            pred = model(x).masked_fill(none, 0.0)
        end.record()
        torch.cuda.synchronize(device)
        seconds = begin.elapsed_time(end) / 1000 / repeats
    else:
        clock = time.perf_counter()
        for _ in range(repeats):
            pred = model(x).masked_fill(none, 0.0)
        seconds = (time.perf_counter() - clock) / repeats
    result = pred.cpu().numpy()
    return result, {"device": str(device), "rows": len(rows), "batch_seconds": seconds,
                    "rows_per_second": len(rows) / max(seconds, 1e-12),
                    "timer": "CUDA events" if device.type == "cuda" else "CPU smoke wall clock",
                    "timing_repeats": repeats, "warmup_batches": 5,
                    "total_wall_seconds_including_preprocessing_and_timing": time.perf_counter() - start}


def train_baselines(train_rows: list[dict]) -> dict:
    """Descriptive train-only means, not CPU learned-model fits."""
    if not train_rows or any(r["split"] != "train" for r in train_rows):
        raise ValueError("Baselines accept nonempty training rows only")
    actions = sorted({r["action"] for r in train_rows})
    return {"global_mean": float(np.mean([r["y"] for r in train_rows])),
            "action_mean": {a: float(np.mean([r["y"] for r in train_rows if r["action"] == a])) for a in actions},
            "fit_context_ids": sorted({r["context_id"] for r in train_rows}),
            "hgb": {"status": "not_executed", "reason": "CPU formal-model training disallowed"}}


def predict_baseline(baseline: dict, rows: list[dict], kind: str = "action_mean") -> np.ndarray:
    kind = "global_mean" if kind == "mean" else kind
    if kind not in {"global_mean", "action_mean"}:
        raise ValueError("Unsupported descriptive baseline")
    return np.asarray([0.0 if r["action"] == "none" else
                       baseline["global_mean"] if kind == "global_mean" else
                       baseline["action_mean"].get(r["action"], baseline["global_mean"]) for r in rows])



