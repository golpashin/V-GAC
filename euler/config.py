import math
from dataclasses import dataclass
from typing import Tuple

import torch


########## Configuration and parameters ##########

@dataclass
class Config:
    # Network sizes
    actor_hidden: Tuple[int, ...] = (64, 64)
    critic_hidden: Tuple[int, ...] = (128, 128)
    prox_hidden: Tuple[int, ...] = (64, 64)

    # Critic spectral normalization and output gain
    critic_spectral_norm: bool = True
    critic_spectral_norm_scale: float = 8.0
    critic_spectral_n_power_iterations: int = 1 # PyTorch default
    critic_spectral_eps: float = 1e-12 # PyTorch default

    # State and action dimensions
    state_dim: int = 3
    action_dim: int = 3

    # Problem parameters
    dt: float = 0.001
    beta: float = 0.8
    domain_radius: float = 5.0
    target_radius: float = 0.005
    sde_noise_scale: float = 0.05 # Isotropic diffusion standard deviation

    # Sample episode starts uniformly in volume within this shell
    init_radius_min: float = 0.005 # must be >= target_radius
    init_radius_max: float = 5.0 # must be <= domain_radius

    # Episode length
    max_episode_steps: int = 1e6

    # Terminal exit penalty and the critic's outer Dirichlet value
    terminal_exit_penalty_coef: float = 12.0

    # PPO and GAE
    gae_lambda: float = 0.8938639550983276
    ppo_clip_eps: float = 0.0493530645602358
    entropy_coef: float = 2.8606518983065253e-06
    min_entropy_coef: float = 0.0
    decay_entropy_coef: bool = True # False keeps entropy_coef fixed.
    entropy_decay_end_iteration: int = 1500
    value_coef: float = 0.5

    # Learning rates
    lr_actor: float = 2.1807729432354025e-06
    lr_critic: float = 6.0115976753526025e-05
    min_lr_critic: float = 6.0115976753526025e-05
    lr_prox: float = 4.443061399340236e-05

    # PPO epochs and global minibatch size
    ppo_epochs: int = 6
    minibatch_size: int = 64 # Global minibatch, split across ranks

    # Curvature bank and optional widening schedule
    widen_alpha_range: bool = False
    alpha_min_start: float = 32.0
    alpha_max_start: float = 1e2
    alpha_min_final: float = 32.0
    alpha_max_final: float = 1e2
    alpha_schedule_fraction: float = 0.5

    # Projected-gradient step size
    eta: float = 0.1 / (1.0 + (max(alpha_max_start, alpha_max_final) if widen_alpha_range else alpha_max_start))
    num_M_mats: int = 8

    # Proximal input normalization
    normalize_prox_state: bool = True
    prox_state_scale: float = 5.0
    normalize_prox_matrix: bool = True
    prox_matrix_scale: float = 100.0

    # Loss weights
    lambda_visc: float = 0.06186422822264873
    lambda_jet: float = 0.004791741168139463
    lambda_bdy: float = 6.300311761048852

    # Proximal loss weights
    lambda_env: float = 0.17945670205161432
    lambda_adv: float = 6.607383554623348e-07
    lambda_prox_opt: float = 0.021833312280634863
    prox_adv_steps: int = 12

    # Anchor mixture x ~ (1-rho) nu_onpol + rho nu_cover
    rho_cover: float = 0.5455644886981088

    # Gradient clipping and regularization
    max_grad_norm: float = 10.0
    weight_decay: float = 1e-4

    # Critic learning-rate schedule
    percentage_iterations: float = 0.95
    decay_critic_lr: bool = False

    # Action and policy variance bounds
    action_limit: float = 15.0
    log_std_init: float = -2.5
    log_std_min: float = -5.0
    log_std_max: float = -1.5

    # Actor noise schedule
    decay_actor_noise: bool = False
    actor_noise_scale_start: float = 1.0
    actor_noise_scale_end: float = 0.0001

    # Training and rollout parallelism
    total_iterations: int = 2500
    seed: int = 0
    gamma: float = 0.0 # set at runtime

    # Total rollout workers across ranks
    num_rollout_workers: int = 16
    steps_per_worker: int = 128

    # Logging frequency
    log_every_updates: int = 10

    # Saving
    save_dir: str = "checkpoints"
    save_every: int = 100
    save_name: str = "latest.pt"
    auto_resume: bool = True

    # TensorBoard
    log_base: str = "runs"
    resume_log_dir: str = ""

    # Policy output stabilization
    policy_mu_clip: float = 20.0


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
    for name in ("total_iterations", "num_M_mats", "prox_adv_steps", "save_every"):
        if getattr(cfg, name) < 1:
            raise ValueError(f"{name} must be positive")
    for name in ("lr_actor", "lr_critic", "lr_prox", "eta", "critic_spectral_norm_scale"):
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
