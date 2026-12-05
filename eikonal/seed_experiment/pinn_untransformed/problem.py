from __future__ import annotations

import torch


########## Eikonal problem and domain ##########

# Original residual |V'| - 1 on (0,1), with zero endpoint values.
class Eikonal1D:
    # Reference solution used only for diagnostics.
    @staticmethod
    def exact_value(x: torch.Tensor) -> torch.Tensor:
        return torch.minimum(x - 0.0, 1.0 - x)

    @staticmethod
    def operator(derivative: torch.Tensor) -> torch.Tensor:
        return torch.abs(derivative) - 1.0


def sample_uniform_states(num: int, device: torch.device, *, dtype: torch.dtype, generator: torch.Generator) -> torch.Tensor:
    # Sample the unit interval with an independent RNG stream.
    u = torch.rand((int(num), 1), device=device, dtype=dtype, generator=generator)
    return 0.0 + (1.0 - 0.0) * u
