"""GPU student models with shared focal-player behavior supervision.

Independent TabM-style BatchEnsemble adaptation, not official TabM.
Members are ensemble hypotheses, never players. X_pre/Z_pre are the sole inputs.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED = 17
KINDS = {"ptabm", "tabm", "mlp", "ptabm_no_behavior", "ptabm_no_persona"}
IMPLEMENTATION = "Independent Persona-FiLM / concatenation BatchEnsemble adaptation; not official TabM"
CLASSES = ["accept", "reject", "counteroffer"]


@dataclass(frozen=True)
class TrainConfig:
    kind: str = "ptabm"
    width: int = 48
    depth: int = 2
    branches: int = 8
    behavior_weight: float = 0.2
    epochs: int = 200
    patience: int = 25
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    device: str = "cuda"
    smoke: bool = False
    seed: int = SEED

    def __post_init__(self):
        if self.kind not in KINDS or self.seed != SEED:
            raise ValueError("Unknown kind or seed != 17")
        if min(self.width, self.depth, self.branches, self.epochs, self.patience, self.batch_size) < 1:
            raise ValueError("Dimensions and training budgets must be positive")
        if not math.isfinite(self.behavior_weight) or self.behavior_weight < 0:
            raise ValueError("behavior_weight must be finite and nonnegative")
        if not 0 < self.learning_rate or not math.isfinite(self.learning_rate):
            raise ValueError("learning_rate must be finite and positive")
        if not 0 <= self.weight_decay or not math.isfinite(self.weight_decay):
            raise ValueError("weight_decay must be finite and nonnegative")


def require_device(device="cuda", smoke=False):
    target = torch.device(device)
    if target.type not in {"cuda", "cpu"}:
        raise ValueError("Only CUDA formal execution or CPU smoke is supported")
    if target.type != "cuda" and not smoke:
        raise RuntimeError("Formal training and prediction require CUDA; CPU requires smoke=True")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")
    return target


def set_seed(seed=SEED):
    if seed != SEED:
        raise ValueError("seed must be 17")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def _validate_features(features):
    if not isinstance(features, dict) or not features:
        raise ValueError("Features must be nonempty flat numeric dictionaries")
    forbidden = ("trace", "outcome", "post_", "final_", "decision", "satisfaction", "reward", "feedback", "behavior")
    for key, value in features.items():
        name = str(key).lower()
        if name in {"y", "state", "s", "accept", "accepted", "experience", "experiences"} or any(t in name for t in forbidden):
            raise ValueError("Postresponse features forbidden: " + name)
        if not isinstance(value, (int, float, np.number)) or not math.isfinite(float(value)):
            raise ValueError("Features must be finite numeric scalars")


def _schema(rows):
    if not rows:
        raise ValueError("Nonempty rows required")
    first = rows[0]
    names_x = sorted(first["X_pre"])
    names_z = sorted(first["Z_pre"]["u"])
    for row in rows:
        _validate_features(row["X_pre"])
        if sorted(row["X_pre"]) != names_x:
            raise ValueError("Inconsistent X_pre schema")
        for role in ("u", "v"):
            _validate_features(row["Z_pre"][role])
            if sorted(row["Z_pre"][role]) != names_z:
                raise ValueError("Both roles must share the same Z_pre schema")
    return names_x, names_z


def assert_grouped_splits(train_rows, validation_rows):
    for rows, split in ((train_rows, "train"), (validation_rows, "validation")):
        if not rows or any(r["split"] != split for r in rows):
            raise ValueError("Fit uses train rows and early stopping uses validation rows only")
        if len({(r["context_id"], r["action"]) for r in rows}) != len(rows):
            raise ValueError("Duplicate context/action label")
        for row in rows:
            if not math.isfinite(float(row["y"])):
                raise ValueError("Nonfinite utility")
            if row["action"] == "none" and float(row["y"]) != 0:
                raise ValueError("none utility must be zero")
            for role in ("u", "v"):
                mask, label = row["behavior_mask"][role], row["behavior"][role]
                if type(mask) is not bool or type(label) is not int:
                    raise ValueError("Behavior requires bool masks and integer labels")
                if (mask and label not in (0, 1, 2)) or (not mask and label != -1):
                    raise ValueError("Unobserved behavior must be -1 and masked")
                if mask and (row["action"] == "none" or (row["action"] == "personal" and role == "v")):
                    raise ValueError("Unexposed actor cannot supply behavior supervision")
    for field in ("context_id", "block_id", "market_id"):
        if {r[field] for r in train_rows} & {r[field] for r in validation_rows}:
            raise ValueError("Grouped split leakage: " + field)
    pairs = lambda rows: {tuple(sorted((r["u"], r["v"]))) for r in rows}
    if pairs(train_rows) & pairs(validation_rows):
        raise ValueError("Held-out pair leakage")


class BatchEnsembleLinear(nn.Module):
    def __init__(self, n_in, n_out, members, diverse=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_out, n_in))
        self.r = nn.Parameter(torch.ones(members, n_in))
        self.s = nn.Parameter(torch.ones(members, n_out))
        self.bias = nn.Parameter(torch.zeros(members, n_out))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if diverse and members > 1:
            with torch.no_grad():
                self.r.bernoulli_(0.5).mul_(2).sub_(1)

    def forward(self, x):
        if x.ndim == 2:
            x = x[:, None, :]
        return F.linear(x * self.r, self.weight) * self.s + self.bias


class Student(nn.Module):
    """forward_members(x,z) -> utility[B,K], behavior_logits[B,K,2,3].

    Behavior is a pre-action marginal first-response proxy. In particular, an
    invitation recipient's actual earlier partner response is never an input.
    Personal/independent behavior excludes the other player's Z structurally.
    """
    def __init__(self, names_x, names_z, config):
        super().__init__()
        self.names_x, self.names_z, self.config = list(names_x), list(names_z), config
        self.members = 1 if config.kind == "mlp" else config.branches
        self.film_enabled = config.kind.startswith("ptabm")
        self.persona_enabled = config.kind != "ptabm_no_persona"
        self.behavior_enabled = config.kind != "ptabm_no_behavior"
        dx, dz, w = len(names_x), len(names_z), config.width
        if not dx or not dz:
            raise ValueError("Nonempty X and Z schemas required")
        self.register_buffer("x_mean", torch.zeros(dx))
        self.register_buffer("x_scale", torch.ones(dx))
        self.register_buffer("z_mean", torch.zeros(dz))
        self.register_buffer("z_scale", torch.ones(dz))
        self.layers = nn.ModuleList()
        for i in range(config.depth):
            n_in = (dx if self.film_enabled else dx + 2 * dz) if i == 0 else w
            self.layers.append(nn.Linear(n_in, w) if config.kind == "mlp" else
                               BatchEnsembleLinear(n_in, w, self.members, diverse=i == 0))
        self.films = nn.ModuleList([nn.Linear(2 * dz, 2 * w) for _ in range(config.depth)]) if self.film_enabled else nn.ModuleList()
        # Start close to identity while maintaining an immediate conditioning gradient.
        for film in self.films:
            nn.init.normal_(film.weight, std=0.02)
            nn.init.zeros_(film.bias)
        self.utility_weight = nn.Parameter(torch.empty(self.members, w))
        self.utility_bias = nn.Parameter(torch.zeros(self.members))
        nn.init.normal_(self.utility_weight, std=w ** -0.5)
        # One head reused for BOTH roles and every ensemble member.
        self.behavior_head = nn.Sequential(nn.Linear(w + 2 * dz + 2, w), nn.ReLU(), nn.Linear(w, 3))
        self.train_context_ids, self.validation_context_ids = set(), set()
        self.provenance = {}

    def _encode(self, x, z):
        """Shared trunk for normalized inputs; no per-player parameter copies."""
        both = z.flatten(1)
        h = x if self.film_enabled else torch.cat((x, both), dim=-1)
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if self.config.kind == "mlp" and h.ndim == 2:
                h = h[:, None, :]
            if self.film_enabled:
                gamma, beta = self.films[i](both).chunk(2, dim=-1)
                h = (1 + gamma[:, None, :]) * h + beta[:, None, :]
            h = F.relu(h)
        return h

    def forward_members(self, x, z):
        # Read action indicators before train-only normalization changes their values.
        nonsocial = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        for action in ("action_personal", "action_independent"):
            if action in self.names_x:
                nonsocial |= x[:, self.names_x.index(action)] > 0.5
        x = (x - self.x_mean) / self.x_scale
        z = (z - self.z_mean) / self.z_scale
        if not self.persona_enabled:
            z = torch.zeros_like(z)
        h = self._encode(x, z)
        utility = (h * self.utility_weight).sum(-1) + self.utility_bias
        logits = []
        for focal in (0, 1):
            # Mask the other player in BOTH the trunk and the direct head inputs.
            # Zero is the normalized training mean, so absence cannot leak values.
            visible_z = z.clone()
            visible_z[:, 1 - focal] = torch.where(nonsocial[:, None], torch.zeros_like(z[:, 1 - focal]), z[:, 1 - focal])
            focal_h = self._encode(x, visible_z)
            focal_id = h.new_zeros((len(h), self.members, 2))
            focal_id[:, :, focal] = 1
            own = visible_z[:, focal, None, :].expand(-1, self.members, -1)
            other = visible_z[:, 1 - focal, None, :].expand(-1, self.members, -1)
            logits.append(self.behavior_head(torch.cat((focal_h, own, other, focal_id), dim=-1)))
        return utility, torch.stack(logits, dim=2)

    def forward(self, x, z):
        utility, behavior = self.forward_members(x, z)
        return utility.mean(1), behavior.softmax(-1).mean(1)


def masked_behavior_loss(logits, labels, mask):
    """Per-member CE; unexposed -1 targets contribute no loss or gradient."""
    if logits.ndim != 4 or logits.shape[2:] != (2, 3):
        raise ValueError("Expected [batch,members,2,3] logits")
    expanded = mask[:, None, :].expand(-1, logits.shape[1], -1)
    if not bool(expanded.any()):
        return logits.sum() * 0
    targets = labels[:, None, :].expand(-1, logits.shape[1], -1)
    return F.cross_entropy(logits[expanded], targets[expanded])


def _tensors(model, rows, device, labels=False):
    if _schema(rows) != (model.names_x, model.names_z):
        raise ValueError("Prediction schema differs from training schema")
    x = torch.tensor([[r["X_pre"][k] for k in model.names_x] for r in rows], dtype=torch.float32, device=device)
    z = torch.tensor([[[r["Z_pre"][role][k] for k in model.names_z] for role in ("u", "v")] for r in rows], dtype=torch.float32, device=device)
    none = torch.tensor([r["action"] == "none" for r in rows], dtype=torch.bool, device=device)
    if not labels:
        return x, z, none
    y = torch.tensor([r["y"] for r in rows], dtype=torch.float32, device=device)
    b = torch.tensor([[r["behavior"][role] for role in ("u", "v")] for r in rows], dtype=torch.long, device=device)
    mask = torch.tensor([[r["behavior_mask"][role] for role in ("u", "v")] for r in rows], dtype=torch.bool, device=device)
    return x, z, none, y, b, mask


def _hash(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def train_student(train_rows, validation_rows, output_dir, config=None):
    """Fit on train only; select epoch by validation utility MSE; save best.pt.

    config accepts TrainConfig or its keyword dictionary. No teacher calls occur.
    """
    config = TrainConfig(**config) if isinstance(config, dict) else config or TrainConfig()
    device = require_device(config.device, config.smoke)
    assert_grouped_splits(train_rows, validation_rows)
    names_x, names_z = _schema(train_rows + validation_rows)
    set_seed(config.seed)
    model = Student(names_x, names_z, config).to(device)
    model.train_context_ids = {r["context_id"] for r in train_rows}
    model.validation_context_ids = {r["context_id"] for r in validation_rows}
    x, z, none, y, b, mask = _tensors(model, train_rows, device, labels=True)
    vx, vz, vn, vy, vb, vm = _tensors(model, validation_rows, device, labels=True)
    with torch.no_grad():
        model.x_mean.copy_(x.mean(0))
        xs = x.std(0, unbiased=False)
        model.x_scale.copy_(torch.where(xs < 1e-6, torch.ones_like(xs), xs))
        model.z_mean.copy_(z.reshape(-1, z.shape[-1]).mean(0))
        zs = z.reshape(-1, z.shape[-1]).std(0, unbiased=False)
        model.z_scale.copy_(torch.where(zs < 1e-6, torch.ones_like(zs), zs))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    rng = np.random.default_rng(SEED)
    logs, best, stale, best_epoch, best_state = [], math.inf, 0, 0, None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(len(train_rows))
        total, utility_total, behavior_total = 0., 0., 0.
        for offset in range(0, len(order), config.batch_size):
            idx = torch.tensor(order[offset:offset + config.batch_size], device=device)
            optimizer.zero_grad(set_to_none=True)
            members, logits = model.forward_members(x[idx], z[idx])
            members = members.masked_fill(none[idx, None], 0.)
            utility_loss = (members - y[idx, None]).square().mean()
            behavior_loss = masked_behavior_loss(logits, b[idx], mask[idx])
            loss = utility_loss + (config.behavior_weight * behavior_loss if model.behavior_enabled else 0)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
            utility_total += float(utility_loss.detach()) * len(idx)
            behavior_total += float(behavior_loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            pred, logits = model.forward_members(vx, vz)
            val = float((pred.mean(1).masked_fill(vn, 0.) - vy).square().mean())
            val_behavior = float(masked_behavior_loss(logits, vb, vm))
        if not math.isfinite(val):
            raise RuntimeError("Nonfinite validation error")
        logs.append({"epoch": epoch, "train_loss": total / len(order), "train_utility_mse": utility_total / len(order),
                     "train_behavior_ce_batch_weighted": behavior_total / len(order), "validation_utility_mse": val,
                     "validation_behavior_ce": val_behavior})
        if val < best - 1e-10:
            best, best_epoch, stale = val, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= config.patience:
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    model.load_state_dict(best_state)
    model.eval()
    model.provenance = {"implementation": IMPLEMENTATION, "config": asdict(config), "seed": SEED,
        "device": str(device), "cpu_smoke_only": config.smoke, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": str(torch.__version__), "training_wall_seconds": time.perf_counter() - start,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "scorer_parameters": sum(p.numel() for p in model.parameters()), "members": model.members,
        "x_features": names_x, "z_features": names_z, "normalization": "train-only; shared role Z statistics",
        "train_hash": _hash(train_rows), "validation_hash": _hash(validation_rows), "test_labels_used_in_fit": False,
        "best_epoch": best_epoch, "best_validation_utility_mse": best, "behavior_classes": CLASSES,
        "behavior_loss": "masked first-response per-member CE; exposed actors only",
        "behavior_target": "pre-action marginal first response, not conditional on actual partner response",
        "behavior_information_boundary": "personal/independent focal trunk and head mask counterpart Z; social uses both; utility always uses both",
        "behavior_supervised_roles_train": int(mask.sum()), "behavior_head_trained": model.behavior_enabled and config.behavior_weight > 0,
        "no_persona_definition": "All Z_pre conditioning removed, including persona, profile and user embeddings",
        "label_sources": sorted({r.get("label_source", "unspecified") for r in train_rows})}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": best_state, "names_x": names_x, "names_z": names_z, "config": asdict(config),
               "train_context_ids": sorted(model.train_context_ids), "validation_context_ids": sorted(model.validation_context_ids),
               "provenance": model.provenance}
    # Python file handles avoid native Windows Unicode/path handling differences.
    with (out / "best.pt").open("wb") as checkpoint:
        torch.save(payload, checkpoint)
    for filename, value in (("provenance.json", model.provenance), ("training_log.json", logs)):
        (out / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return model


def load_student(path, device="cuda", smoke=False):
    """Load best.pt or a directory containing it, with explicit execution device."""
    target = require_device(device, smoke)
    path = Path(path)
    if path.is_dir():
        path = path / "best.pt"
    with path.open("rb") as checkpoint:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = replace(TrainConfig(**payload["config"]), device=str(target), smoke=smoke)
    model = Student(payload["names_x"], payload["names_z"], config).to(target)
    model.load_state_dict(payload["state_dict"])
    model.train_context_ids = set(payload["train_context_ids"])
    model.validation_context_ids = set(payload["validation_context_ids"])
    model.provenance = payload["provenance"]
    return model.eval()


@torch.no_grad()
def predict_student(model, rows, repeats=10):
    """Return prediction dictionaries and synchronized batch throughput metrics.

    Candidate rows need no labels. Behavior probabilities always have u/v three
    class lists; no_behavior exposes untrained probabilities, flagged in metrics.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    device = require_device(str(next(model.parameters()).device), model.config.smoke)
    model.eval()
    start = time.perf_counter()
    x, z, none = _tensors(model, rows, device)
    for _ in range(3):
        model.forward_members(x, z)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    begin = time.perf_counter()
    for _ in range(repeats):
        utility, logits = model.forward_members(x, z)
        utility = utility.masked_fill(none[:, None], 0.)
        probabilities = logits.softmax(-1).mean(1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = (time.perf_counter() - begin) / repeats
    means, members, probs = utility.mean(1).cpu().tolist(), utility.cpu().tolist(), probabilities.cpu().tolist()
    output = [{"context_id": r["context_id"], "action": r["action"], "prediction": means[i],
               "member_predictions": members[i], "behavior_probabilities": {"u": probs[i][0], "v": probs[i][1]}}
              for i, r in enumerate(rows)]
    return output, {"device": str(device), "rows": len(rows), "members": model.members, "batch_seconds": elapsed,
        "rows_per_second": len(rows) / max(elapsed, 1e-12), "repeats": repeats, "warmup_batches": 3,
        "total_wall_seconds": time.perf_counter() - start, "timer": "synchronized wall clock",
        "behavior_head_trained": model.behavior_enabled and model.config.behavior_weight > 0,
        "behavior_classes": CLASSES, "cpu_smoke_only": model.config.smoke}
