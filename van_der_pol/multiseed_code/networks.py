import math
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm as _spectral_norm
from torch.nn.utils.parametrizations import weight_norm as _weight_norm

from config import Config


########## Networks and gradient control ##########

def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        layers: List[nn.Module] = []
        last = in_dim
        for h in hidden_dims:
            lin = nn.Linear(last, h)
            lin = _weight_norm(lin)
            layers.append(lin)
            layers.append(nn.Tanh())
            last = h
        lin_out = nn.Linear(last, out_dim)
        lin_out = _weight_norm(lin_out)
        layers.append(lin_out)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Spectrally normalized MLP used by the critic.
class SpectralMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dims: Sequence[int], n_power_iterations: int = 1, eps: float = 1e-12):
        super().__init__()
        layers: List[nn.Module] = []
        last = in_dim
        for h in hidden_dims:
            lin = nn.Linear(last, h)
            lin = _spectral_norm(lin, n_power_iterations=n_power_iterations, eps=eps)
            layers.append(lin)
            layers.append(nn.Tanh())
            last = h
        lin_out = nn.Linear(last, out_dim)
        lin_out = _spectral_norm(lin_out, n_power_iterations=n_power_iterations, eps=eps)
        layers.append(lin_out)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Squashed Gaussian actor for PPO.
# Rollouts sample actions; PDE losses use action_limit * tanh(mu(x)).
class SquashedGaussianPolicy(nn.Module):
    def __init__(self, cfg: Config, hidden_dims: Sequence[int]):
        super().__init__()
        self.backbone = MLP(cfg.state_dim, cfg.action_dim, hidden_dims)
        if not cfg.log_std_min < cfg.log_std_init < cfg.log_std_max:
            raise ValueError("log_std_init must lie strictly inside the variance bounds")
        self.log_std = nn.Parameter(torch.full((cfg.action_dim,), float(cfg.log_std_init)))

        self.action_limit = float(cfg.action_limit)
        self.log_std_min = float(cfg.log_std_min)
        self.log_std_max = float(cfg.log_std_max)
        self.noise_scale = 1.0

        self.mu_clip = float(cfg.policy_mu_clip)

    def set_noise_scale(self, scale: float) -> None:
        scale = float(scale)
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError("Actor noise scale must be finite and nonnegative")
        self.noise_scale = scale

    def effective_std(self) -> torch.Tensor:
        return self.noise_scale * self.log_std.clamp(self.log_std_min, self.log_std_max).exp()

    def _require_stochastic_policy(self) -> None:
        if self.noise_scale == 0.0:
            raise RuntimeError("Gaussian log probabilities and entropy require positive actor noise")

    def _get_params(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu = self.backbone(x)

        # Keep policy parameters finite.
        mu = torch.nan_to_num(mu, nan=0.0, posinf=self.mu_clip, neginf=-self.mu_clip)
        if self.mu_clip > 0:
            mu = torch.clamp(mu, -self.mu_clip, self.mu_clip)

        log_std = self.log_std
        log_std = torch.nan_to_num(log_std, nan=0.0, posinf=self.log_std_max, neginf=self.log_std_min)
        log_std = log_std.clamp(self.log_std_min, self.log_std_max)

        std = self.noise_scale * log_std.exp().expand_as(mu)
        return mu, std

    def deterministic_action(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self._get_params(x)
        return self.action_limit * torch.tanh(mu)

    def _squash_log_det(self, u: torch.Tensor) -> torch.Tensor:
        # log(L * sech(u)^2), evaluated without subtracting rounded tanh values.
        return (math.log(self.action_limit) + 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(dim=-1)

    @torch.no_grad()
    def sample_action_and_logp(self, x: torch.Tensor, generators: List[torch.Generator] | None = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._require_stochastic_policy()
        mu, std = self._get_params(x)
        distn = torch.distributions.Normal(mu, std)
        u = distn.sample() if generators is None else torch.stack([torch.normal(m, s, generator=g) for m, s, g in zip(mu, std, generators)])
        a = self.action_limit * torch.tanh(u)

        logp_u = distn.log_prob(u).sum(dim=-1)
        logp_a = logp_u - self._squash_log_det(u)
        return a, logp_a, u

    def log_prob(self, x: torch.Tensor, latent_action: torch.Tensor) -> torch.Tensor:
        self._require_stochastic_policy()
        mu, std = self._get_params(x)
        distn = torch.distributions.Normal(mu, std)

        # PPO retains the sampled latent action when controls saturate.
        u = latent_action

        logp_u = distn.log_prob(u).sum(dim=-1)
        return logp_u - self._squash_log_det(u)

    # Estimate the squashed-policy entropy for PPO and diagnostics.
    def entropy(self, x: torch.Tensor) -> torch.Tensor:
        self._require_stochastic_policy()
        mu, std = self._get_params(x)
        distn = torch.distributions.Normal(mu, std)
        base_ent = distn.entropy().sum(dim=-1)

        # Reparameterized sample for the tanh entropy correction.
        u = distn.rsample()
        ent = base_ent + self._squash_log_det(u)
        return ent.mean()


class Critic(nn.Module):
    def __init__(self, cfg: Config, hidden_dims: Sequence[int]):
        super().__init__()
        if cfg.critic_spectral_norm:
            self.net = SpectralMLP(cfg.state_dim, 1, hidden_dims, n_power_iterations=int(cfg.critic_spectral_n_power_iterations), eps=float(cfg.critic_spectral_eps))
        else:
            self.net = MLP(cfg.state_dim, 1, hidden_dims)

        self.output_scale = float(cfg.critic_spectral_norm_scale) if cfg.critic_spectral_norm else 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.net(x).squeeze(-1)
        if self.output_scale != 1.0:
            s = self.output_scale * s
        # Keep the transformed value between zero and one.
        return 1.0 - torch.exp(-F.softplus(s))


class ProximalNet(nn.Module):
    def __init__(self, state_dim: int, hidden_dims: Sequence[int], cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = state_dim
        in_dim = d + d * d + 1
        self.net = MLP(in_dim, d, hidden_dims)

    def forward(self, x: torch.Tensor, M: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        N, d = x.shape
        if self.cfg.normalize_prox_state:
            x = x / self.cfg.prox_state_scale
        if self.cfg.normalize_prox_matrix:
            M = M / self.cfg.prox_matrix_scale
        inp = torch.cat([x, M.reshape(N, d * d), b], dim=-1)
        raw = self.net(inp)
        R = float(self.cfg.domain_radius)
        # Parameterize contacts inside the computational box.
        return R * torch.tanh(raw / R)
