from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn


########## Networks ##########

# ReLU MLP with a linear output.
class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dims: Sequence[int], *, dtype: torch.dtype = torch.float32):
        super().__init__()
        dims = [in_dim, *[int(h) for h in hidden_dims], out_dim]
        layers: List[nn.Module] = []
        for idx, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
            linear = nn.Linear(d_in, d_out, bias=True, dtype=dtype)
            layers.append(linear)
            if idx < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Affine endpoint correction enforces V(0) = V(1) = 0.
# The scalar output bias cancels from N(x) - (1-x)N(0) - xN(1).
class Critic(nn.Module):
    def __init__(self, hidden_dims: Sequence[int], *, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.net = MLP(1, 1, hidden_dims, dtype=dtype)
        nn.init.constant_(self.net.net[-1].bias, 0.2)

    def _raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(2.0 * x - 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw_x = self._raw(x)
        a = torch.as_tensor(0.0, dtype=x.dtype, device=x.device)
        b = torch.as_tensor(1.0, dtype=x.dtype, device=x.device)
        x_a = torch.ones((1, 1), dtype=x.dtype, device=x.device) * a
        x_b = torch.ones((1, 1), dtype=x.dtype, device=x.device) * b
        raw_a = self._raw(x_a)
        raw_b = self._raw(x_b)
        t = (x - a) / (b - a)
        return raw_x - (1.0 - t) * raw_a - t * raw_b
