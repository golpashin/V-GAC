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

    # Eikonal transformation
    kappa: float = 1.0

    # Learning rates
    lr_critic: float = 3.0e-4

    # Minibatch size
    # Fresh uniform interior anchors.
    minibatch_size: int = 256

    # Gradient clipping and regularization
    max_grad_norm: float = 10.0
    weight_decay: float = 1.0e-6

    # Critic learning-rate schedule
    # Advance the cosine schedule once per critic update.
    cosine_min_ratio: float = 0.03

    # Training and runtime
    total_iterations: int = 10000
    seed: int = 0
    device: str = "cpu"
    torch_num_threads: int = 1
    dtype: str = "float32"

    # Logging frequency
    log_every_updates: int = 100

    # Evaluation diagnostics
    eval_points: int = 4001
    residual_eval_points: int = 65536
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
    for name in ("total_iterations", "minibatch_size", "torch_num_threads", "log_every_updates", "save_every", "residual_eval_points"):
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(cfg.eval_points, bool) or not isinstance(cfg.eval_points, int) or cfg.eval_points < 2:
        raise ValueError("eval_points must be an integer of at least 2")
    if not cfg.critic_hidden or any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in cfg.critic_hidden):
        raise ValueError("critic_hidden must contain positive integer widths")
    for name in ("kappa", "lr_critic", "max_grad_norm"):
        value = getattr(cfg, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if not math.isfinite(cfg.weight_decay) or cfg.weight_decay < 0.0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if not 0.0 <= cfg.cosine_min_ratio <= 1.0:
        raise ValueError("cosine_min_ratio must lie in [0,1]")
    if not 0.0 < cfg.derivative_plot_window <= 1.0:
        raise ValueError("derivative_plot_window must lie in (0,1]")
    if cfg.dtype not in {"float32", "float64"}:
        raise ValueError("dtype must be float32 or float64")
    if Path(cfg.save_name).name != cfg.save_name or not cfg.save_name.endswith(".pt"):
        raise ValueError("save_name must be a .pt filename inside save_dir")
    if not cfg.save_dir or not cfg.log_base:
        raise ValueError("save_dir and log_base must be nonempty")
