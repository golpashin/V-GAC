import math
from typing import Tuple

import numpy as np
import torch

from config import Config


########## Euler problem and domain ##########

# Project onto the closed annulus r_inner <= ||x|| <= r_outer.
# At the origin, use the first coordinate direction.
def project_to_annulus(x: torch.Tensor, r_inner: float, r_outer: float, eps: float = 1e-8) -> torch.Tensor:
    if r_inner < 0.0:
        raise ValueError(f"r_inner must be nonnegative, got {r_inner}")
    if r_outer <= 0.0:
        raise ValueError(f"r_outer must be positive, got {r_outer}")
    if r_inner > r_outer:
        raise ValueError(f"Require r_inner <= r_outer, got {r_inner} > {r_outer}")

    norms = torch.linalg.norm(x, dim=-1, keepdim=True)
    safe_norms = norms.clamp_min(eps)
    dirs = x / safe_norms

    # Use e1 when the radial direction is undefined.
    e1 = torch.zeros_like(x)
    e1[..., 0] = 1.0
    dirs = torch.where(norms > eps, dirs, e1)

    proj_inner = dirs * float(r_inner)
    proj_outer = dirs * float(r_outer)

    y = x
    y = torch.where(norms < float(r_inner), proj_inner, y)
    y = torch.where(norms > float(r_outer), proj_outer, y)
    return y


def sanitize_onpolicy_states(onpol_states: torch.Tensor, cfg: Config, device: torch.device) -> torch.Tensor:
    x = onpol_states.detach().clone()

    finite_row = torch.isfinite(x).all(dim=1)
    if not finite_row.all():
        n_bad = int((~finite_row).sum().item())
        x_bad = sample_uniform_states(n_bad, cfg, device)
        x[~finite_row] = x_bad

    x = project_to_annulus(x, float(cfg.target_radius), float(cfg.domain_radius))

    return x


# CPU rollout environment
class EulerRigidBodyEnvCPU:
    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

        self.I = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        self.Q_diag = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self.R_diag = np.array([0.1, 0.1, 0.1], dtype=np.float32)

        self.sigma = cfg.sde_noise_scale * np.ones(3, dtype=np.float32)
        self.domain_radius = float(cfg.domain_radius)
        self.target_radius = float(cfg.target_radius)

        self.state = None
        self.ep_len = 0

        # Terminal outcomes used by the environment metrics
        self.last_done_code = 0 # 0=not done, 1=hit_target, 2=exit_domain, 3=time_up
        self.last_episode_terminal_norm = 0.0

    def reset(self) -> np.ndarray:
        self.ep_len = 0

        R_dom = float(self.domain_radius)

        rmin = float(self.cfg.init_radius_min)
        rmax = float(self.cfg.init_radius_max)

        rmin = max(rmin, float(self.target_radius))
        rmax = min(rmax, R_dom)
        if rmax <= rmin:
            raise ValueError(f"Invalid init radius range: [{rmin}, {rmax}] with target_radius={self.target_radius}, domain_radius={R_dom}")

        d = int(self.cfg.state_dim)

        # Uniform-in-volume in shell [rmin, rmax]:
        # r = (rmin^d + u*(rmax^d - rmin^d))^(1/d)
        while True:
            v = self.rng.standard_normal(size=(d,)).astype(np.float32)
            v /= (np.linalg.norm(v) + 1e-12)

            u = float(self.rng.random())
            r = (rmin**d + u * (rmax**d - rmin**d)) ** (1.0 / d)

            x = (r * v).astype(np.float32)
            rr = float(np.linalg.norm(x))
            if self.target_radius < rr < R_dom:
                self.state = x
                return x.copy()

    def in_target(self, x: np.ndarray) -> bool:
        return float(np.linalg.norm(x)) <= self.target_radius

    def in_domain(self, x: np.ndarray) -> bool:
        return float(np.linalg.norm(x)) <= self.domain_radius

    def drift(self, omega: np.ndarray, tau: np.ndarray) -> np.ndarray:
        I1, I2, I3 = self.I[0], self.I[1], self.I[2]
        w1, w2, w3 = omega[0], omega[1], omega[2]
        t1, t2, t3 = tau[0], tau[1], tau[2]

        f1 = ((I2 - I3) / I1) * w2 * w3 + t1 / I1
        f2 = ((I3 - I1) / I2) * w3 * w1 + t2 / I2
        f3 = ((I1 - I2) / I3) * w1 * w2 + t3 / I3
        return np.array([f1, f2, f3], dtype=np.float32)

    def running_cost(self, omega: np.ndarray, tau: np.ndarray) -> float:
        x_cost = float(np.sum(self.Q_diag * (omega ** 2)))
        u_cost = float(np.sum(self.R_diag * (tau ** 2)))
        return x_cost + u_cost

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, float]:
        cfg = self.cfg
        dt = float(cfg.dt)
        omega = self.state
        tau = action.astype(np.float32)

        noise = self.rng.standard_normal(size=(3,)).astype(np.float32)
        drift = self.drift(omega, tau)
        omega_next = omega + drift * dt + self.sigma * math.sqrt(dt) * noise

        cost = self.running_cost(omega, tau) * dt

        self.state = omega_next.astype(np.float32)
        self.ep_len += 1

        hit_target = self.in_target(self.state)
        out_domain = (not self.in_domain(self.state))
        time_up = (self.ep_len >= cfg.max_episode_steps)
        done = bool(hit_target or out_domain or time_up)

        done_code = 0
        if hit_target:
            done_code = 1
        elif out_domain:
            done_code = 2
        elif time_up:
            done_code = 3

        terminal_penalty = 0.0

        if out_domain and (cfg.terminal_exit_penalty_coef > 0.0):
            overshoot = float(np.linalg.norm(self.state) - self.domain_radius)
            overshoot = max(0.0, overshoot)
            terminal_penalty += float(cfg.terminal_exit_penalty_coef) * (1.0 + overshoot ** 2)

        reward = -(cost + terminal_penalty)

        if done:
            self.last_done_code = int(done_code)
            self.last_episode_terminal_norm = float(np.linalg.norm(self.state))
            self.reset()
        else:
            self.last_done_code = 0

        return self.state.copy(), float(reward), done, cost


# GPU model for the PDE losses
class EulerRigidBodyModelGPU:
    def __init__(self, cfg: Config, device: torch.device):
        self.I = torch.tensor([1.0, 2.0, 3.0], device=device)
        self.Q_diag = torch.tensor([1.0, 1.0, 1.0], device=device)
        self.R_diag = torch.tensor([0.1, 0.1, 0.1], device=device)
        self.sigma = cfg.sde_noise_scale * torch.ones(3, device=device)
        self.sigma_sq = self.sigma ** 2

    def drift(self, omega: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        I1, I2, I3 = self.I[0], self.I[1], self.I[2]
        w1, w2, w3 = omega[..., 0], omega[..., 1], omega[..., 2]
        t1, t2, t3 = tau[..., 0], tau[..., 1], tau[..., 2]
        f1 = ((I2 - I3) / I1) * w2 * w3 + t1 / I1
        f2 = ((I3 - I1) / I2) * w3 * w1 + t2 / I2
        f3 = ((I1 - I2) / I3) * w1 * w2 + t3 / I3
        return torch.stack([f1, f2, f3], dim=-1)

    def running_cost(self, omega: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        x_cost = torch.sum(self.Q_diag * (omega ** 2), dim=-1)
        u_cost = torch.sum(self.R_diag * (tau ** 2), dim=-1)
        return x_cost + u_cost

    def tr_aA_half(self, A: torch.Tensor) -> torch.Tensor:
        diagA = torch.diagonal(A, dim1=-2, dim2=-1)
        return 0.5 * torch.sum(self.sigma_sq * diagA, dim=-1)


def sample_uniform_states(num: int, cfg: Config, device: torch.device) -> torch.Tensor:
    d = cfg.state_dim
    dirs = torch.randn(num, d, device=device)
    dirs = dirs / (dirs.norm(dim=1, keepdim=True) + 1e-8)
    u = torch.rand(num, 1, device=device)

    # Uniform-in-volume on the annulus
    #   { x : target_radius <= ||x|| <= domain_radius }.
    r_inner = float(cfg.target_radius)
    r_outer = float(cfg.domain_radius)
    r = (r_inner ** d + u * (r_outer ** d - r_inner ** d)).pow(1.0 / d)
    return r * dirs


# Mark contacts on either boundary of the annulus.
# The tolerance accounts for roundoff in the projection.
def boundary_contact_mask(z: torch.Tensor, cfg: Config) -> torch.Tensor:
    norms = torch.linalg.norm(z, dim=-1)
    r_inner = float(cfg.target_radius)
    r_outer = float(cfg.domain_radius)
    tol = 10.0 * torch.finfo(z.dtype).eps * max(1.0, r_outer)
    on_inner = torch.abs(norms - r_inner) <= tol
    on_outer = torch.abs(norms - r_outer) <= tol
    return on_inner | on_outer


# Minimize the Euler control objective over the action box.
# The unconstrained minimizer is -(p / I) / (2 * R).
@torch.no_grad()
def optimal_control_closed_form_rigidbody(cfg: Config, model: EulerRigidBodyModelGPU, p: torch.Tensor) -> torch.Tensor:
    # action_dim == state_dim in this rigid-body setup
    I = model.I.view(1, -1)
    R = model.R_diag.view(1, -1)
    u_star = -(p / I) / (2.0 * R)
    L = float(cfg.action_limit)
    return torch.clamp(u_star, -L, L)
