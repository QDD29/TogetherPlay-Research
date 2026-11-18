"""Exact first-affine-layer factorization for joined recommendation candidates.

Reusable entity projections are computed before assembling a candidate's first
preactivation. Context and interaction features remain candidate-specific. ReLU
and every subsequent layer run only after ALL input blocks have been summed.
The approach is motivated by factorized inference over joins (InferF); this
module is a specialized implementation, not the InferF/Velox system.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor

from .models import FeatureLayout, UtilityScorer


@dataclass
class EntityTables:
    users: Tensor | np.ndarray
    games: Tensor | np.ndarray
    actions: Tensor | np.ndarray | None = None


@dataclass
class CandidateBatch:
    u: Tensor | np.ndarray
    v: Tensor | np.ndarray
    g: Tensor | np.ndarray
    a: Tensor | np.ndarray
    context: Tensor | np.ndarray

    def __len__(self) -> int:
        return len(self.u)

    def subset(self, indices: slice | Tensor | np.ndarray) -> "CandidateBatch":
        return CandidateBatch(*(getattr(self, k)[indices] for k in ("u", "v", "g", "a", "context")))


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _nbytes(t: Tensor) -> int:
    return t.numel() * t.element_size()


def materialize_features(tables: EntityTables, candidates: CandidateBatch, layout: FeatureLayout) -> Tensor:
    """Ordinary joined feature expansion, with NO hidden-state access."""
    if tables.actions is None:
        raise ValueError("Materialization requires an explicit action feature table")
    return torch.cat([tables.users[candidates.u], tables.users[candidates.v],
                      tables.games[candidates.g], tables.actions[candidates.a], candidates.context], dim=1)


class FactorizedPredictor:
    """Frozen inference cache plus ordinary and factorized comparable paths.

    Example::

        predictor = FactorizedPredictor(model.eval(), users, games)
        batch = CandidateBatch(u, v, game, action, context)
        ordinary = predictor.predict_ordinary(batch, batch_size=2048)
        cache_stats = predictor.build_cache()
        factorized = predictor.predict(batch, batch_size=2048)

    ``build_cache`` is optional: the first factorized prediction builds it and
    therefore includes the cold-cache cost. Both paths construct features or
    projections inside their measured calls. The caller must report whether
    entity-table construction, candidate generation and allocation are included
    in an end-to-end measurement; this class by itself only measures scoring.
    """

    def __init__(self, model: UtilityScorer, users: Tensor | np.ndarray | EntityTables,
                 games: Tensor | np.ndarray | None = None, actions: Tensor | np.ndarray | None = None,
                 mean: Tensor | np.ndarray | None = None, scale: Tensor | np.ndarray | None = None):
        if model.training:
            raise ValueError("Call model.eval() before creating an inference cache")
        self.model, self.layout = model, model.layout
        self.device, self.dtype = model.input_mean.device, model.input_mean.dtype
        if isinstance(users, EntityTables):
            if games is not None or actions is not None:
                raise ValueError("Pass EntityTables alone or users/games/actions separately")
            tables = users
        else:
            if games is None:
                raise ValueError("games table is required")
            tables = EntityTables(users, games, actions)
        self.tables = EntityTables(self._own_float(tables.users), self._own_float(tables.games),
                                  torch.eye(self.layout.action_dim, device=self.device, dtype=self.dtype)
                                  if tables.actions is None else self._own_float(tables.actions))
        for name, table, dim in [("users", self.tables.users, self.layout.user_dim),
                                 ("games", self.tables.games, self.layout.game_dim),
                                 ("actions", self.tables.actions, self.layout.action_dim)]:
            if table.ndim != 2 or table.shape[1] != dim or table.shape[0] < 1 or not torch.isfinite(table).all():
                raise ValueError(f"Invalid {name} table")
        if (mean is None) != (scale is None):
            raise ValueError("Specify both mean and scale, or neither")
        if mean is not None:
            m = torch.as_tensor(mean, device=self.device, dtype=self.dtype)
            s = torch.as_tensor(scale, device=self.device, dtype=self.dtype)
            if not torch.equal(m, model.input_mean) or not torch.equal(s, model.input_scale):
                raise ValueError("Explicit normalization must equal the model's saved normalization")
        self._cache: dict[str, Tensor] = {}
        self._signature: tuple[Any, ...] | None = None
        self.cache_build_seconds: float | None = None

    def _own_float(self, x: Tensor | np.ndarray) -> Tensor:
        # Owning copies prevent changes through a NumPy alias from silently
        # invalidating the meaning of cached entity projections.
        return torch.as_tensor(x, device=self.device, dtype=self.dtype).detach().clone().contiguous()

    def _state_signature(self) -> tuple[Any, ...]:
        tensors = list(self.model.parameters()) + list(self.model.buffers()) + [self.tables.users, self.tables.games, self.tables.actions]
        return tuple((id(t), int(t._version), tuple(t.shape), str(t.device), str(t.dtype)) for t in tensors)

    def _check_eval(self) -> None:
        if self.model.training:
            raise RuntimeError("Factorized scoring requires eval mode; dropout must be disabled")
        if self.model.input_mean.device != self.device or self.model.input_mean.dtype != self.dtype:
            raise RuntimeError("The model device or dtype changed; construct a new predictor")

    def clear_cache(self) -> None:
        self._cache.clear()
        self._signature = None
        self.cache_build_seconds = None

    def prepare_candidates(self, candidates: CandidateBatch | Mapping[str, Any]) -> CandidateBatch:
        if isinstance(candidates, Mapping):
            candidates = CandidateBatch(**candidates)
        indices = [torch.as_tensor(getattr(candidates, k), dtype=torch.long, device=self.device) for k in ("u", "v", "g", "a")]
        context = torch.as_tensor(candidates.context, dtype=self.dtype, device=self.device)
        n = len(indices[0])
        if any(t.ndim != 1 or len(t) != n for t in indices):
            raise ValueError("Candidate index arrays must be equal-length vectors")
        if context.shape != (n, self.layout.context_dim) or not torch.isfinite(context).all():
            raise ValueError("Candidate context has an invalid shape or nonfinite values")
        limits = (len(self.tables.users), len(self.tables.users), len(self.tables.games), len(self.tables.actions))
        for name, t, bound in zip(("u", "v", "g", "a"), indices, limits):
            if n and ((t < 0).any() or (t >= bound).any()):
                raise ValueError(f"Illegal {name} index")
        return CandidateBatch(*indices, context)

    @torch.inference_mode()
    def build_cache(self) -> dict[str, float | int]:
        self._check_eval()
        _synchronize(self.device)
        started = perf_counter()
        weight, bias = self.model.core.first_affine()
        blocks = self.layout.slices
        def project(table: Tensor, block: slice) -> Tensor:
            # Standardize BEFORE multiplying, just as the ordinary path does.
            # Folding -mean/scale into a large cancelling affine bias is
            # algebraically correct but numerically unsafe for nearly constant
            # fields. Per-table normalization retains the factorization benefit.
            normalized = (table - self.model.input_mean[block]) / self.model.input_scale[block]
            return torch.einsum("nd,khd->nkh", normalized, weight[:, :, block])
        self._cache = {
            "u": project(self.tables.users, blocks["u"]),
            "v": project(self.tables.users, blocks["v"]),
            "game": project(self.tables.games, blocks["game"]),
            "action": project(self.tables.actions, blocks["action"]),
            "context_weight": weight[:, :, blocks["context"]].contiguous(),
            "bias": bias.contiguous(),
        }
        if self.model.symmetric:
            action_index = torch.as_tensor(self.layout.action_swap, device=self.device, dtype=torch.long)
            self._cache["action_swapped"] = project(self.tables.actions.index_select(1, action_index), blocks["action"])
        # Swapped user projections are aliases of the opposite role cache; the
        # game cache is identical. No duplicated user or game cache is needed.
        _synchronize(self.device)
        self.cache_build_seconds = perf_counter() - started
        self._signature = self._state_signature()
        return self.cache_info()

    def cache_info(self) -> dict[str, float | int]:
        return {"cache_build_seconds": float(self.cache_build_seconds or 0.0),
                "projected_cache_bytes": sum(_nbytes(t) for t in self._cache.values()),
                "entity_table_bytes": sum(_nbytes(t) for t in (self.tables.users, self.tables.games, self.tables.actions)),
                "branches": self.model.branches, "hidden_width": self.model.width,
                "users": len(self.tables.users), "games": len(self.tables.games)}

    def _preactivation(self, batch: CandidateBatch, swapped: bool = False) -> Tensor:
        cache = self._cache
        if swapped:
            z = cache["u"][batch.v] + cache["v"][batch.u]
            a = cache["action_swapped"][batch.a]
            context = batch.context[:, self.layout.context_swap] * batch.context.new_tensor(self.layout.context_sign)
        else:
            z = cache["u"][batch.u] + cache["v"][batch.v]
            a = cache["action"][batch.a]
            context = batch.context
        z = z + cache["game"][batch.g] + a
        if self.layout.context_dim:
            block = self.layout.slices["context"]
            context = (context - self.model.input_mean[block]) / self.model.input_scale[block]
            z = z + torch.einsum("nd,khd->nkh", context, cache["context_weight"])
        return z + cache["bias"]

    @torch.inference_mode()
    def predict_members(self, candidates: CandidateBatch | Mapping[str, Any], batch_size: int = 2048) -> Tensor:
        self._check_eval()
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        batch = self.prepare_candidates(candidates)
        if not self._cache:
            self.build_cache()
        elif self._state_signature() != self._signature:
            raise RuntimeError("Inference cache is stale after model/table changes; call build_cache()")
        result = []
        for start in range(0, len(batch), batch_size):
            part = batch.subset(slice(start, start + batch_size))
            y = self.model.after_first(self._preactivation(part))
            if self.model.symmetric:
                y = 0.5 * (y + self.model.after_first(self._preactivation(part, swapped=True)))
            result.append(y)
        return torch.cat(result, dim=0) if result else torch.empty((0, self.model.branches), device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def predict(self, candidates: CandidateBatch | Mapping[str, Any], batch_size: int = 2048) -> Tensor:
        return self.predict_members(candidates, batch_size).mean(dim=1)

    @torch.inference_mode()
    def predict_ordinary(self, candidates: CandidateBatch | Mapping[str, Any], batch_size: int = 2048,
                         return_members: bool = False) -> Tensor:
        self._check_eval()
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        batch = self.prepare_candidates(candidates)
        result = []
        for start in range(0, len(batch), batch_size):
            part = batch.subset(slice(start, start + batch_size))
            x = materialize_features(self.tables, part, self.layout)
            result.append(self.model.forward_members(x))
        y = torch.cat(result, dim=0) if result else torch.empty((0, self.model.branches), device=self.device, dtype=self.dtype)
        return y if return_members else y.mean(dim=1)
