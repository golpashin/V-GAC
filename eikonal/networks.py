from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn as nn

from config import Config
from problem import project_to_interval


########## Networks and gradient control ##########

def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


# ReLU MLP with a linear output.
class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        layers: List[nn.Module] = []
        last = in_dim
        for h in hidden_dims:
            lin = nn.Linear(last, int(h))
            layers.append(lin)
            layers.append(nn.ReLU())
            last = int(h)
        lin_out = nn.Linear(last, out_dim)
        layers.append(lin_out)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Affine endpoint correction enforces V(0) = V(1) = 0.
# Return N(x) - (1-x)N(0) - xN(1).
class Critic(nn.Module):
    def __init__(self, hidden_dims: Sequence[int]):
        super().__init__()
        self.net = MLP(1, 1, hidden_dims)
        final = self.net.net[-1]
        nn.init.constant_(final.bias, 0.2)

    def _raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(2.0 * x - 1.0).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[-1] != 1:
            raise ValueError(f"Expected x with shape (N,1), got {tuple(x.shape)}")
        raw = self._raw(x)
        endpoints = torch.tensor([[0.0], [1.0]], dtype=x.dtype, device=x.device)
        endpoint_values = self._raw(endpoints)
        xx = x.squeeze(-1)
        return raw - (1.0 - xx) * endpoint_values[0] - xx * endpoint_values[1]


# Normalize log-curvature features and initialize the contact map at x.
class ProximalNet(nn.Module):
    def __init__(self, hidden_dims: Sequence[int], cfg: Config):
        super().__init__()
        self.alpha_min = float(cfg.alpha_min_start)
        self.alpha_max = float(cfg.alpha_max_start)
        self.net = MLP(3, 1, hidden_dims)
        final = self.net.net[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def _normalized_log_curvature(self, M: torch.Tensor) -> torch.Tensor:
        lo = math.log(self.alpha_min)
        hi = math.log(self.alpha_max)
        return 2.0 * (torch.log(M) - lo) / (hi - lo) - 1.0

    def forward(self, x: torch.Tensor, M: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        inp = torch.cat((2.0 * x - 1.0, self._normalized_log_curvature(M), b), dim=-1)
        delta = self.net(inp)
        return project_to_interval(x + delta)
