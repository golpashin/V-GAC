from __future__ import annotations

import torch


########## Eikonal problem and domain ##########

# Project onto the closed interval [0,1].
def project_to_interval(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(0.0, 1.0)


# Kruzkov-transformed Eikonal equation: kappa * v + |v'| - kappa = 0.
# The critic represents V; v = 1 - exp(-kappa * V).
class Eikonal1D:
    def __init__(self, kappa: float):
        if kappa <= 0.0:
            raise ValueError("kappa must be positive")
        self.kappa = float(kappa)

    # Reference solution used only for diagnostics.
    @staticmethod
    def exact_value(x: torch.Tensor) -> torch.Tensor:
        xx = x.squeeze(-1)
        return torch.minimum(xx, 1.0 - xx)

    def transform(self, value: torch.Tensor) -> torch.Tensor:
        return 1.0 - torch.exp(-self.kappa * value)

    def operator(self, v: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return self.kappa * v + p.abs().squeeze(-1) - self.kappa


# Sample uniform anchors on the unit interval.
def sample_uniform_states(num: int, device: torch.device, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.rand(num, 1, device=device, dtype=dtype)


# Identify contacts within the endpoint tolerance.
def boundary_contact_mask(z: torch.Tensor, tol: float = 2.0e-6) -> torch.Tensor:
    return ((z <= 0.0 + tol) | (z >= 1.0 - tol)).squeeze(-1)
