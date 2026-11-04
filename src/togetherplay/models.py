"""Joint utility scorers with explicit branch supervision and player symmetry.

This is an independent TabM-style adaptation, not a copy of the official TabM
package or a reproduction of its benchmark configuration. The shared-weight
BatchEnsemble mechanism and conservative initialization follow the descriptions
in https://github.com/yandex-research/tabm. Raw feature normalization lives inside
the scorer so swapping players remains correct even with unequal feature means.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FeatureLayout:
    """Raw columns: [user_u, user_v, game, action, context].

    ``action_swap[j]`` is the source action column for column j after exchanging
    the players. ``context_swap`` follows the same convention. The maps must be
    involutions; a signed context permutation is supported for differences.
    """

    user_dim: int
    game_dim: int
    action_dim: int
    context_dim: int
    action_swap: Sequence[int] | None = None
    context_swap: Sequence[int] | None = None
    context_sign: Sequence[float] | None = None

    def __post_init__(self) -> None:
        if min(self.user_dim, self.game_dim, self.action_dim) < 1 or self.context_dim < 0:
            raise ValueError("Invalid feature dimensions")
        a = tuple(range(self.action_dim)) if self.action_swap is None else tuple(self.action_swap)
        c = tuple(range(self.context_dim)) if self.context_swap is None else tuple(self.context_swap)
        s = (1.0,) * self.context_dim if self.context_sign is None else tuple(self.context_sign)
        for name, permutation, dim in [("action", a, self.action_dim), ("context", c, self.context_dim)]:
            if sorted(permutation) != list(range(dim)):
                raise ValueError(f"{name} swap must be a permutation")
            if any(permutation[permutation[i]] != i for i in range(dim)):
                raise ValueError(f"{name} swap must be an involution")
        if len(s) != self.context_dim or any(abs(v) != 1 for v in s):
            raise ValueError("context_sign must contain one +1/-1 per context feature")
        if any(s[i] * s[c[i]] != 1 for i in range(self.context_dim)):
            raise ValueError("Signed context swap must also be an involution")
        object.__setattr__(self, "action_swap", a)
        object.__setattr__(self, "context_swap", c)
        object.__setattr__(self, "context_sign", s)

    @property
    def input_dim(self) -> int:
        return 2 * self.user_dim + self.game_dim + self.action_dim + self.context_dim

    @property
    def slices(self) -> dict[str, slice]:
        ends = np.cumsum([0, self.user_dim, self.user_dim, self.game_dim, self.action_dim, self.context_dim])
        return {name: slice(int(ends[i]), int(ends[i + 1])) for i, name in enumerate(("u", "v", "game", "action", "context"))}

    def permutation(self) -> tuple[list[int], list[float]]:
        blocks = self.slices
        p = list(range(self.input_dim))
        p[blocks["u"]] = range(blocks["v"].start, blocks["v"].stop)
        p[blocks["v"]] = range(blocks["u"].start, blocks["u"].stop)
        p[blocks["action"]] = [blocks["action"].start + j for j in self.action_swap]
        p[blocks["context"]] = [blocks["context"].start + j for j in self.context_swap]
        signs = [1.0] * self.input_dim
        signs[blocks["context"]] = list(self.context_sign)
        return p, signs

    def swap(self, x: Tensor | np.ndarray) -> Tensor | np.ndarray:
        if x.shape[-1] != self.input_dim:
            raise ValueError("Input feature count differs from FeatureLayout")
        p, s = self.permutation()
        if isinstance(x, Tensor):
            return x.index_select(-1, torch.as_tensor(p, device=x.device)) * x.new_tensor(s)
        return x[..., p] * np.asarray(s, dtype=x.dtype)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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


class IndependentEnsembleCore(nn.Module):
    """K separately parameterized MLPs; kept as an explicitly distinct baseline."""

    def __init__(self, input_dim: int, width: int, depth: int, branches: int, dropout: float):
        super().__init__()
        self.branches = branches
        self.members = nn.ModuleList([DenseMLPCore(input_dim, width, depth, dropout) for _ in range(branches)])

    def forward_members(self, x: Tensor) -> Tensor:
        return torch.cat([member.forward_members(x) for member in self.members], dim=1)

    def after_first(self, z: Tensor) -> Tensor:
        return torch.cat([member.after_first(z[:, i:i + 1]) for i, member in enumerate(self.members)], dim=1)

    def first_affine(self) -> tuple[Tensor, Tensor]:
        affine = [member.first_affine() for member in self.members]
        return torch.cat([a[0] for a in affine]), torch.cat([a[1] for a in affine])


def branch_mse_loss(predictions: Tensor, targets: Tensor, sample_weight: Tensor | None = None) -> Tensor:
    """Mean of per-branch losses, NEVER MSE of the mean branch prediction."""
    if predictions.ndim != 2:
        raise ValueError("Expected (batch, branches) predictions")
    error = (predictions - targets.reshape(-1, 1)) ** 2
    if sample_weight is None:
        return error.mean()
    w = sample_weight.reshape(-1, 1)
    return (error * w).sum() / (w.sum().clamp_min(torch.finfo(error.dtype).tiny) * predictions.shape[1])


class UtilityScorer(nn.Module):
    """Raw-feature utility regressor with optional role-correct symmetrization."""

    def __init__(self, kind: str, layout: FeatureLayout, width: int = 64, depth: int = 2,
                 branches: int = 8, dropout: float = 0.0, symmetric: bool | None = None):
        super().__init__()
        if width < 1 or depth < 1 or branches < 1 or not 0 <= dropout < 1:
            raise ValueError("Invalid model hyperparameters")
        aliases = {"mlp": "plain_mlp", "sym_mlp": "symmetric_mlp", "ensemble": "independent_ensemble"}
        kind = aliases.get(kind, kind)
        if kind not in {"plain_mlp", "symmetric_mlp", "tabm", "independent_ensemble"}:
            raise ValueError(f"Unknown model kind {kind!r}")
        self.kind, self.layout = kind, layout
        self.width, self.depth, self.dropout_probability = width, depth, dropout
        self.symmetric = (kind != "plain_mlp") if symmetric is None else symmetric
        if kind in {"plain_mlp", "symmetric_mlp"}:
            self.core = DenseMLPCore(layout.input_dim, width, depth, dropout)
        elif kind == "tabm":
            self.core = TabMCore(layout.input_dim, width, depth, branches, dropout)
        else:
            self.core = IndependentEnsembleCore(layout.input_dim, width, depth, branches, dropout)
        self.branches = self.core.branches
        self.register_buffer("input_mean", torch.zeros(layout.input_dim))
        self.register_buffer("input_scale", torch.ones(layout.input_dim))
        permutation, signs = layout.permutation()
        self.register_buffer("swap_indices", torch.tensor(permutation, dtype=torch.long))
        self.register_buffer("swap_signs", torch.tensor(signs))

    def set_normalization(self, mean: Tensor | np.ndarray, scale: Tensor | np.ndarray) -> "UtilityScorer":
        m = torch.as_tensor(mean, device=self.input_mean.device, dtype=self.input_mean.dtype)
        s = torch.as_tensor(scale, device=self.input_scale.device, dtype=self.input_scale.dtype)
        if m.shape != self.input_mean.shape or s.shape != self.input_scale.shape:
            raise ValueError("Normalization arrays must match the raw feature dimension")
        if not torch.isfinite(m).all() or not torch.isfinite(s).all() or (s <= 0).any():
            raise ValueError("Normalization must be finite with strictly positive scales")
        with torch.no_grad():
            self.input_mean.copy_(m)
            self.input_scale.copy_(s)
        return self

    def normalize(self, x: Tensor) -> Tensor:
        return (x - self.input_mean) / self.input_scale

    def swap(self, x: Tensor) -> Tensor:
        return x.index_select(-1, self.swap_indices) * self.swap_signs

    def forward_members(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.layout.input_dim:
            raise ValueError(f"Expected raw feature shape (N, {self.layout.input_dim})")
        y = self.core.forward_members(self.normalize(x))
        if self.symmetric:
            # Exchange raw roles before normalization. This does not assume the
            # empirical u/v means, scales or exposure frequencies are equal.
            y_swap = self.core.forward_members(self.normalize(self.swap(x)))
            y = 0.5 * (y + y_swap)
        return y

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_members(x).mean(dim=1)

    def loss(self, x: Tensor, y: Tensor, sample_weight: Tensor | None = None) -> Tensor:
        return branch_mse_loss(self.forward_members(x), y, sample_weight)

    def first_affine_raw(self) -> tuple[Tensor, Tensor]:
        """Effective first affine map after folding the stored normalization."""
        weight, bias = self.core.first_affine()
        raw_weight = weight / self.input_scale
        raw_bias = bias - (raw_weight * self.input_mean).sum(dim=-1)
        return raw_weight, raw_bias

    def after_first(self, z: Tensor) -> Tensor:
        return self.core.after_first(z)

    def export_config(self) -> dict[str, Any]:
        return {"kind": self.kind, "layout": self.layout.to_dict(), "width": self.width,
                "depth": self.depth, "branches": self.branches,
                "dropout": self.dropout_probability, "symmetric": self.symmetric}


def build_model(kind: str, layout: FeatureLayout | dict[str, Any], width: int = 64, depth: int = 2,
                branches: int = 8, dropout: float = 0.0, symmetric: bool | None = None,
                mean: Tensor | np.ndarray | None = None, scale: Tensor | np.ndarray | None = None,
                ensemble_size: int | None = None) -> UtilityScorer:
    if isinstance(layout, dict):
        layout = FeatureLayout(**layout)
    if ensemble_size is not None and kind in {"ensemble", "independent_ensemble"}:
        branches = ensemble_size
    model = UtilityScorer(kind, layout, width, depth, branches, dropout, symmetric)
    if (mean is None) != (scale is None):
        raise ValueError("Specify both normalization mean and scale")
    if mean is not None:
        model.set_normalization(mean, scale)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def mlp_parameter_count(input_dim: int, width: int, depth: int, branches: int = 1) -> int:
    return branches * ((depth - 1) * width * width + (input_dim + depth + 1) * width + 1)


def matching_ensemble_width(input_dim: int, target_parameters: int, depth: int = 2,
                            branches: int = 4, min_width: int = 4, max_width: int = 2048) -> int:
    """Choose the integer independent-ensemble width closest to a parameter budget."""
    if target_parameters < 1 or branches < 1 or depth < 1:
        raise ValueError("Parameter target, branch count and depth must be positive")
    return min(range(min_width, max_width + 1), key=lambda w: abs(mlp_parameter_count(input_dim, w, depth, branches) - target_parameters))


@torch.no_grad()
def branch_diagnostics(model: UtilityScorer, x: Tensor) -> dict[str, float | int]:
    was_training = model.training
    model.eval()
    predictions = model.forward_members(x)
    model.train(was_training)
    return {"branches": model.branches, "parameters": count_parameters(model),
            "mean_member_std": float(predictions.std(dim=1, unbiased=False).mean()),
            "max_member_range": float((predictions.max(dim=1).values - predictions.min(dim=1).values).max())}
