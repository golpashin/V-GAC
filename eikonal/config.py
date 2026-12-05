from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch


########## Configuration and parameters ##########

@dataclass
class Config:
    # Network sizes
    # ReLU layers with no layer normalization.
    critic_hidden: Tuple[int, ...] = (16,)
    prox_hidden: Tuple[int, ...] = (16, 16)

    # Eikonal transformation
    kappa: float = 1.0

    # Learning rates
    lr_critic: float = 3.0e-4
    lr_prox: float = 2.0e-4

    # Minibatch size
    # Global batch of uniform anchors, split equally across ranks.
    minibatch_size: int = 256

    # Fixed curvature bank
    alpha_min_start: float = 2.0
    alpha_max_start: float = 80.0
    # Projected-gradient step size; None uses 1 / (1 + alpha_max_start).
    eta: float | None = None
    num_M_mats: int = 64

    # Loss weights
    lambda_visc: float = 0.05

    # Proximal loss weights
    lambda_env: float = 0.10
    lambda_adv: float = 0.013
    lambda_prox_opt: float = 1.0
    prox_adv_steps: int = 3

    # Gradient clipping and regularization
    max_grad_norm: float = 10.0
    weight_decay: float = 1.0e-6

    # Learning-rate schedules
    # Advance both cosine schedules once per outer iteration.
    cosine_min_ratio: float = 0.03

    # Training and runtime
    total_iterations: int = 10000
    seed: int = 7
    device: str = "cpu"
    torch_num_threads: int = 1

    # Logging frequency
    log_every_updates: int = 100

    # Evaluation diagnostics
    eval_points: int = 2001
    derivative_plot_window: float = 0.02

    # Saving
    save_dir: str = "checkpoints"
    save_every: int = 100
    save_name: str = "latest.pt"
    auto_resume: bool = True

    # TensorBoard
    log_base: str = "runs"
    resume_log_dir: str = ""


# Training schedules
def make_lr_scheduler(optimizer: torch.optim.Optimizer, cfg: Config) -> torch.optim.lr_scheduler.LambdaLR:
    def factor(update: int) -> float:
        phase = min(max(update / cfg.total_iterations, 0.0), 1.0)
        return cfg.cosine_min_ratio + 0.5 * (1.0 - cfg.cosine_min_ratio) * (1.0 + math.cos(math.pi * phase))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def validate_config(cfg: Config) -> None:
    for name in ("total_iterations", "minibatch_size", "num_M_mats", "prox_adv_steps", "torch_num_threads", "log_every_updates", "save_every"):
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if cfg.eval_points < 2:
        raise ValueError("eval_points must be at least 2")
    if not (0.0 < cfg.alpha_min_start < cfg.alpha_max_start):
        raise ValueError("Require 0 < alpha_min_start < alpha_max_start for log-curvature normalization")
    if cfg.kappa <= 0.0:
        raise ValueError("kappa must be positive")
    if cfg.eta is not None and (not math.isfinite(cfg.eta) or cfg.eta <= 0.0):
        raise ValueError("eta must be positive and finite, or None for automatic selection")
    if not (0.0 <= cfg.cosine_min_ratio < 1.0):
        raise ValueError("cosine_min_ratio must lie in [0,1)")
    if cfg.lambda_visc <= 0.0:
        raise ValueError("Require lambda_visc > 0")
    if not (0.0 < cfg.derivative_plot_window <= 1.0):
        raise ValueError("derivative_plot_window must lie in (0,1]")
    if Path(cfg.save_name).name != cfg.save_name or not cfg.save_name.endswith(".pt"):
        raise ValueError("save_name must be a .pt filename inside save_dir")
    if not cfg.save_dir or not cfg.log_base:
        raise ValueError("save_dir and log_base must be nonempty")
