import math
from dataclasses import dataclass
from typing import Tuple

import torch


########## Configuration and parameters ##########

@dataclass
class Config:
    # Network sizes
    actor_hidden: Tuple[int, ...] = (64, 64)
    critic_hidden: Tuple[int, ...] = (128, 128, 128)
    prox_hidden: Tuple[int, ...] = (128, 128)

    # Critic spectral normalization and output gain
    # Apply the gain before the bounded value transform.
    critic_spectral_norm: bool = False
    critic_spectral_norm_scale: float = 1.0
    critic_spectral_n_power_iterations: int = 1 # PyTorch default
    critic_spectral_eps: float = 1e-12 # PyTorch default

    # State and action dimensions
    state_dim: int = 2
    action_dim: int = 1

    # Problem parameters
    dt: float = 0.05
    dt2: float = 0.001
    use_c_rollout: bool = True
    beta: float = 0.1
    domain_radius: float = 2.0
    target_radius: float = 0.05

    # Episode initialization inside the box and outside the target.
    init_radius_min: float = 0.005
    init_radius_max: float = 2.8

    # Episode length
    max_episode_steps: int = 200

    # Outer-exit penalty
    terminal_exit_penalty_coef: float = 1.0

    # PPO and GAE
    gae_lambda: float = 0.95
    normalize_advantages: bool = True
    ppo_clip_eps: float = 0.10
    entropy_coef: float = 5e-4
    min_entropy_coef: float = 0.0
    decay_entropy_coef: bool = True # False keeps entropy_coef fixed.
    entropy_decay_end_iteration: int = 5000
    value_coef: float = 1.0

    # Learning rates
    lr_actor: float = 2.0e-5
    lr_critic: float = 7.394364019822017e-05
    min_lr_critic: float = 7.394364019822017e-05
    lr_prox: float = 3.499453564344755e-05

    # PPO epochs and global minibatch size
    ppo_epochs: int = 4
    minibatch_size: int = 512

    # Curvature bank and optional widening schedule
    widen_alpha_range: bool = False
    alpha_min_start: float = 1
    alpha_max_start: float = 1200
    alpha_min_final: float = 1
    alpha_max_final: float = 1200
    alpha_schedule_fraction: float = 0.5
    num_M_mats: int = 64
    curvature_bank_groups: int = 8 # Independent curvature banks per seed minibatch

    # Proximal input normalization
    normalize_prox_state: bool = True
    prox_state_scale: float = 2.0
    normalize_prox_matrix: bool = True
    prox_matrix_scale: float = 1200.0

    # Loss weights
    lambda_visc: float = 0.02532910704202253
    lambda_jet: float = 0.007
    lambda_bdy: float = 0.05

    # Proximal loss weights
    lambda_env: float = 0.08223198512974929
    lambda_adv: float = 0.0004605518085260443
    lambda_prox_opt: float = 0.008253808208168094
    prox_adv_steps: int = 12

    # Anchor mixture x ~ (1-rho) nu_onpol + rho nu_cover
    rho_cover: float = 0.50

    # Gradient clipping and regularization
    max_grad_norm: float = 10.0
    weight_decay: float = 0.0

    # Critic learning-rate schedule
    percentage_iterations: float = 0.95
    decay_critic_lr: bool = False

    # Action and policy variance bounds
    action_limit: float = 1.0
    log_std_init: float = -1.01
    log_std_min: float = -8.0
    log_std_max: float = -1.0

    # Actor noise schedule
    decay_actor_noise: bool = False
    actor_noise_scale_start: float = 1.0
    actor_noise_scale_end: float = 0.0001

    # Training and rollout parallelism
    total_iterations: int = 175000
    seed: int = 0 # Set by the launcher for each run
    seeds: Tuple[int, ...] = (0, 1, 2, 3)
    gpus_per_seed: int = 2

    # Total rollout workers across ranks
    num_rollout_workers: int = 16 # Logical environment streams per seed
    steps_per_worker: int = 128
    rollout_processes_per_seed: int = 4

    # Logging frequency
    log_every_updates: int = 10
    print_every_iterations: int = 1

    # Saving
    save_dir: str = "checkpoints"
    save_every: int = 1000
    save_name: str = "latest.pt"
    auto_resume: bool = True

    # TensorBoard
    log_base: str = "runs"
    resume_log_dir: str = ""

    # Policy output stabilization
    policy_mu_clip: float = 7.5


# Training schedules
# Reach the endpoint even when the schedule spans the full run.
def schedule_progress(it: int, total_iterations: int, fraction: float) -> float:
    if total_iterations == 1:
        return 0.0
    horizon = max(1, min(int(fraction * total_iterations), total_iterations - 1))
    return min(max(float(it), 0.0) / horizon, 1.0)


def critic_learning_rate(cfg: Config, it: int) -> float:
    if not cfg.decay_critic_lr:
        return float(cfg.lr_critic)
    t = schedule_progress(it, cfg.total_iterations, cfg.percentage_iterations)
    if t == 0.0:
        return float(cfg.lr_critic)
    if t == 1.0:
        return float(cfg.min_lr_critic)
    return math.exp((1.0 - t) * math.log(cfg.lr_critic) + t * math.log(cfg.min_lr_critic))


def alpha_range_schedule(cfg: Config, it: int) -> Tuple[float, float]:
    if not cfg.widen_alpha_range:
        return float(cfg.alpha_min_start), float(cfg.alpha_max_start)
    t = schedule_progress(it, cfg.total_iterations, cfg.alpha_schedule_fraction)
    if t == 0.0:
        return float(cfg.alpha_min_start), float(cfg.alpha_max_start)
    if t == 1.0:
        return float(cfg.alpha_min_final), float(cfg.alpha_max_final)
    return (math.exp((1.0 - t) * math.log(cfg.alpha_min_start) + t * math.log(cfg.alpha_min_final)), math.exp((1.0 - t) * math.log(cfg.alpha_max_start) + t * math.log(cfg.alpha_max_final)))


# Keep the noise multiplier fixed during a rollout and its PPO updates.
def actor_noise_scale_schedule(cfg: Config, it: int) -> float:
    if not cfg.decay_actor_noise:
        return 1.0
    if cfg.total_iterations == 1 or it >= cfg.total_iterations - 1:
        return float(cfg.actor_noise_scale_end)
    if it <= 0:
        return float(cfg.actor_noise_scale_start)
    progress = float(it) / float(cfg.total_iterations - 1)
    return (1.0 - progress) * cfg.actor_noise_scale_start + progress * cfg.actor_noise_scale_end


# Reach the minimum at the configured one-based training iteration.
def entropy_coefficient_schedule(cfg: Config, it: int) -> float:
    if not cfg.decay_entropy_coef:
        return cfg.entropy_coef
    if cfg.entropy_decay_end_iteration == 1 or it >= cfg.entropy_decay_end_iteration - 1:
        return cfg.min_entropy_coef
    if it <= 0:
        return cfg.entropy_coef
    progress = float(it) / float(cfg.entropy_decay_end_iteration - 1)
    return (1.0 - progress) * cfg.entropy_coef + progress * cfg.min_entropy_coef


def validate_config(cfg: Config) -> None:
    for name in ("total_iterations", "num_M_mats", "prox_adv_steps", "save_every", "num_rollout_workers", "steps_per_worker", "ppo_epochs", "minibatch_size"):
        if getattr(cfg, name) < 1:
            raise ValueError(f"{name} must be positive")
    if cfg.state_dim != 2 or cfg.action_dim != 1:
        raise ValueError("Van der Pol requires state_dim=2 and action_dim=1")
    for name in ("lr_actor", "lr_critic", "lr_prox", "critic_spectral_norm_scale"):
        value = getattr(cfg, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    for name in ("entropy_coef", "min_entropy_coef"):
        value = getattr(cfg, name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be nonnegative and finite")
    if cfg.decay_entropy_coef:
        if cfg.entropy_decay_end_iteration < 1:
            raise ValueError("entropy_decay_end_iteration must be positive")
        if cfg.min_entropy_coef > cfg.entropy_coef:
            raise ValueError("Entropy decay requires min_entropy_coef <= entropy_coef")
    if not all(math.isfinite(value) for value in (cfg.log_std_min, cfg.log_std_init, cfg.log_std_max)):
        raise ValueError("Actor log-STD bounds and initialization must be finite")
    if not cfg.log_std_min < cfg.log_std_init < cfg.log_std_max:
        raise ValueError("log_std_init must lie strictly inside the actor log-STD bounds")
    if not math.isfinite(cfg.action_limit) or cfg.action_limit <= 0:
        raise ValueError("action_limit must be positive and finite")
    noise_start = noise_end = 1.0
    if cfg.decay_actor_noise:
        noise_start, noise_end = cfg.actor_noise_scale_start, cfg.actor_noise_scale_end
        if not (math.isfinite(noise_start) and math.isfinite(noise_end) and 0 < noise_end <= noise_start):
            raise ValueError("Actor noise scales must satisfy 0 < end <= start and be finite")
    limits = torch.finfo(torch.float32)
    if cfg.log_std_min + math.log(noise_end) < 0.5 * math.log(limits.tiny):
        raise ValueError("The effective actor STD floor is too small for float32 Gaussian variance")
    if cfg.log_std_max + math.log(noise_start) > 0.5 * math.log(limits.max):
        raise ValueError("The effective actor STD ceiling is too large for float32 Gaussian variance")
    ranges = [(cfg.alpha_min_start, cfg.alpha_max_start)]
    if cfg.widen_alpha_range:
        ranges.append((cfg.alpha_min_final, cfg.alpha_max_final))
        if not 0 < cfg.alpha_schedule_fraction <= 1:
            raise ValueError("alpha_schedule_fraction must be in (0, 1]")
    for lower, upper in ranges:
        if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower <= upper):
            raise ValueError("Curvature bounds must be finite and satisfy 0 < min <= max")
    for enabled, name in ((cfg.normalize_prox_state, "prox_state_scale"), (cfg.normalize_prox_matrix, "prox_matrix_scale")):
        if enabled:
            value = getattr(cfg, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
    if cfg.normalize_prox_state and cfg.prox_state_scale < cfg.domain_radius:
        raise ValueError("prox_state_scale must be at least domain_radius")
    if cfg.normalize_prox_matrix and cfg.prox_matrix_scale < max(upper for _, upper in ranges):
        raise ValueError("prox_matrix_scale must cover the full curvature range")
    if cfg.decay_critic_lr:
        if not (math.isfinite(cfg.min_lr_critic) and 0 < cfg.min_lr_critic <= cfg.lr_critic):
            raise ValueError("min_lr_critic must satisfy 0 < min_lr_critic <= lr_critic")
        if not 0 < cfg.percentage_iterations <= 1:
            raise ValueError("percentage_iterations must be in (0, 1]")
