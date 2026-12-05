from __future__ import annotations

import torch


########## Eikonal problem and domain ##########

# The critic represents V; apply the transformation in the residual.
# Residual: kappa * exp(clamp(-kappa * V, -50, 50)) * (abs(V') - 1).
class Eikonal1D:
    def __init__(self, kappa: float):
        if kappa <= 0.0:
            raise ValueError("kappa must be positive")
        self.kappa = float(kappa)

    # Reference solution used only for diagnostics.
    @staticmethod
    def exact_value(x: torch.Tensor) -> torch.Tensor:
        return torch.minimum(x - 0.0, 1.0 - x)

    def operator(self, value: torch.Tensor, derivative: torch.Tensor) -> torch.Tensor:
        original = torch.abs(derivative) - 1.0
        scale = self.kappa * torch.exp(torch.clamp(-self.kappa * value, min=-50.0, max=50.0))
        return scale * original


def sample_uniform_states(num: int, device: torch.device, *, dtype: torch.dtype, generator: torch.Generator) -> torch.Tensor:
    # Sample the unit interval with an independent RNG stream.
    u = torch.rand((int(num), 1), device=device, dtype=dtype, generator=generator)
    return 0.0 + (1.0 - 0.0) * u
