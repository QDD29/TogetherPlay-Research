"""Small role-interaction challengers inspired by current recommendation work.

These are project-specific hypotheses, not implementations of HSTU, HLLM,
TabPFN, or other complete published systems. Predictions average the two raw
player orientations. Exact swap invariance holds in evaluation mode.
"""

import math

import numpy as np
import torch
from torch import nn

from togetherplay.models import branch_mse_loss


class PairCrossCore(nn.Module):
    """Expose symmetric player relations and their interaction with the game."""

    def __init__(self, layout):
        super().__init__()
        self.blocks = layout.slices
        width = 12
        self.player = nn.Linear(layout.user_dim, width)
        self.game = nn.Linear(layout.game_dim, width)
        self.action_context = nn.Linear(layout.action_dim + layout.context_dim, width)
        self.network = nn.Sequential(
            nn.Linear(width * 7, 80), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(80, 48), nn.ReLU(), nn.Dropout(0.05), nn.Linear(48, 1),
        )

    def forward(self, normalized):
        first = torch.relu(self.player(normalized[:, self.blocks["u"]]))
        second = torch.relu(self.player(normalized[:, self.blocks["v"]]))
        game = torch.relu(self.game(normalized[:, self.blocks["game"]]))
        action_context = torch.cat(
            [normalized[:, self.blocks["action"]], normalized[:, self.blocks["context"]]], dim=-1
        )
        context = torch.relu(self.action_context(action_context))
        player_sum = first + second
        player_product = first * second
        combined = torch.cat(
            [player_sum, (first - second).abs(), player_product, game, context,
             player_sum * game, player_product * game], dim=-1
        )
        return self.network(combined)


class TokenAttentionCore(nn.Module):
    """One explicit self-attention block over five typed feature groups."""

    def __init__(self, layout):
        super().__init__()
        self.blocks = layout.slices
        self.width = 24
        self.heads = 3
        self.player = nn.Linear(layout.user_dim, self.width)
        self.game = nn.Linear(layout.game_dim, self.width)
        self.action = nn.Linear(layout.action_dim, self.width)
        self.context = nn.Linear(layout.context_dim, self.width)
        self.token_types = nn.Parameter(torch.zeros(5, self.width))
        self.norm_attention = nn.LayerNorm(self.width)
        self.qkv = nn.Linear(self.width, 3 * self.width)
        self.attention_output = nn.Linear(self.width, self.width)
        self.norm_feedforward = nn.LayerNorm(self.width)
        self.feedforward = nn.Sequential(
            nn.Linear(self.width, self.width * 2), nn.GELU(), nn.Dropout(0.05),
            nn.Linear(self.width * 2, self.width),
        )
        self.dropout = nn.Dropout(0.05)
        self.readout = nn.Sequential(
            nn.Linear(self.width * 5, 48), nn.ReLU(), nn.Dropout(0.05), nn.Linear(48, 1)
        )

    def forward(self, normalized):
        tokens = torch.stack(
            [self.player(normalized[:, self.blocks["u"]]),
             self.player(normalized[:, self.blocks["v"]]),
             self.game(normalized[:, self.blocks["game"]]),
             self.action(normalized[:, self.blocks["action"]]),
             self.context(normalized[:, self.blocks["context"]])], dim=1
        ) + self.token_types
        qkv = self.qkv(self.norm_attention(tokens))
        qkv = qkv.reshape(len(tokens), 5, 3, self.heads, self.width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        probabilities = torch.softmax(
            (query @ key.transpose(-2, -1)) / math.sqrt(self.width // self.heads), dim=-1
        )
        attended = (probabilities @ value).transpose(1, 2).reshape(len(tokens), 5, self.width)
        tokens = tokens + self.dropout(self.attention_output(attended))
        tokens = tokens + self.dropout(self.feedforward(self.norm_feedforward(tokens)))
        return self.readout(tokens.flatten(1))


class SymmetricChallenger(nn.Module):
    """Normalize each raw orientation and mask train-identified constant inputs."""

    def __init__(self, core, layout, mean, scale, mask):
        super().__init__()
        self.core = core
        self.layout = layout
        mean = torch.as_tensor(np.asarray(mean), dtype=torch.float32)
        scale = torch.as_tensor(np.asarray(scale), dtype=torch.float32)
        if mean.shape != (layout.input_dim,) or scale.shape != mean.shape:
            raise ValueError("Normalization shape must match the feature layout")
        if not bool(torch.isfinite(mean).all() and torch.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError("Normalization values must be finite and scales positive")
        mask = np.asarray(mask, dtype=np.int64)
        if mask.ndim != 1 or len(mask) != len(np.unique(mask)):
            raise ValueError("Constant mask must contain distinct feature indices")
        if len(mask) and (mask.min() < 0 or mask.max() >= layout.input_dim):
            raise ValueError("Constant mask contains an invalid feature index")
        permutation, signs = layout.permutation()
        keep = torch.ones(layout.input_dim, dtype=torch.float32)
        keep[torch.as_tensor(mask)] = 0
        if not torch.equal(keep, keep[permutation]):
            raise ValueError("Constant mask must be closed under player exchange")
        self.register_buffer("input_mean", mean.clone())
        self.register_buffer("input_scale", scale.clone())
        self.register_buffer("constant_keep", keep)
        self.register_buffer("swap_indices", torch.tensor(permutation, dtype=torch.long))
        self.register_buffer("swap_signs", torch.tensor(signs, dtype=torch.float32))

    def swap(self, raw):
        return raw.index_select(-1, self.swap_indices) * self.swap_signs

    def normalize(self, raw):
        return ((raw - self.input_mean) / self.input_scale) * self.constant_keep

    def forward_members(self, raw):
        return 0.5 * (self.core(self.normalize(raw)) + self.core(self.normalize(self.swap(raw))))

    def forward(self, raw):
        return self.forward_members(raw).mean(dim=1)

    def loss(self, raw, targets, weight=None):
        return branch_mse_loss(self.forward_members(raw), targets, weight)


def build_challenger(name, layout, mean, scale, mask):
    constructors = {"pair_cross": PairCrossCore, "token_attention": TokenAttentionCore}
    if name not in constructors:
        raise ValueError(f"Unknown challenger {name!r}")
    return SymmetricChallenger(constructors[name](layout), layout, mean, scale, mask)
