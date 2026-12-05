from __future__ import annotations

import os
from dataclasses import asdict, replace
from pathlib import Path

import torch

from config import Config


########## Runtime and checkpoints ##########

def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported devices are cpu, cuda, cuda:N, and auto")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def seed_everything(seed: int, num_threads: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(num_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)


# TensorBoard scalar order
SCALAR_TAGS = {
    "viscosity": "loss_components/raw/critic_visc",
    "prox_adversary_raw": "loss_components/raw/prox_adv_term",
    "env_raw": "loss_components/raw/prox_env",
    "prox_opt_raw": "loss_components/raw/prox_opt",
    "mean_gsuper_max": "diagnostics/pde/viscosity/mean_gsuper_max",
    "mean_gsub_max": "diagnostics/pde/viscosity/mean_gsub_max",
    "mean_gsuper_mean_over_M": "diagnostics/pde/viscosity/mean_gsuper_mean_over_M",
    "mean_gsub_mean_over_M": "diagnostics/pde/viscosity/mean_gsub_mean_over_M",
    "lr_critic": "learning_rate/critic",
    "lr_prox": "learning_rate/prox",
    "linf": "errors/linf",
    "l2_rms": "errors/l2_rms",
    "mean_abs": "errors/mean_abs",
}


# Training RNG state
def capture_training_rng(device: torch.device) -> dict:
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_training_rng(saved: dict, device: torch.device) -> None:
    torch.set_rng_state(saved["cpu"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda"].cpu(), device)


# Keep a resumed checkpoint tied to its TensorBoard directory.
def choose_tensorboard_log_dir(cfg: Config, checkpoint: dict | None = None, explicit_log_dir: str | None = None) -> str:
    path = explicit_log_dir
    if not path and checkpoint is not None:
        path = cfg.resume_log_dir or checkpoint["log_dir"]
    return str(Path(path or cfg.log_base).expanduser().resolve())


# Use latest.pt, or the highest numbered snapshot if it is missing.
def resolve_resume_checkpoint(cfg: Config, explicit_path: str | None = None) -> str | None:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")
        return str(path)
    if not cfg.auto_resume:
        return None
    save_dir = Path(cfg.save_dir).expanduser().resolve()
    latest = save_dir / cfg.save_name
    if latest.is_file():
        return str(latest)
    snapshots = []
    if save_dir.is_dir():
        for path in save_dir.glob("ckpt_iter_*.pt"):
            number = path.stem[len("ckpt_iter_"):]
            if path.is_file() and number.isdigit():
                snapshots.append((int(number), str(path)))
    return max(snapshots)[1] if snapshots else None


# Keep the original schedule horizon when extending a run.
def restart_schedule_config(cfg: Config, checkpoint: dict | None = None) -> Config:
    horizon = cfg.total_iterations if checkpoint is None else checkpoint["schedule_total_iterations"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Checkpoint has an invalid schedule_total_iterations")
    return replace(cfg, total_iterations=horizon)


def load_restart_checkpoint(path: str, cfg: Config) -> dict:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint must contain a state dictionary")
    required = {
        "iteration", "global_step", "config", "critic_state_dict", "prox_state_dict",
        "opt_critic_state_dict", "opt_prox_state_dict", "critic_scheduler_state_dict",
        "prox_scheduler_state_dict", "schedule_total_iterations", "log_dir",
        "history", "last_training_terms", "evaluation", "final_metrics", "device", "rng",
    }
    missing = required - saved.keys()
    if missing:
        raise ValueError("Checkpoint lacks complete restart state: " + ", ".join(sorted(missing)))
    saved_cfg = saved["config"]
    requested = asdict(cfg)
    if not isinstance(saved_cfg, dict) or set(saved_cfg) != set(requested):
        raise ValueError("Checkpoint configuration does not match this trainer")
    device = resolve_device(cfg.device)
    if saved["device"] != str(device):
        raise ValueError("Restart requires the same resolved device as the checkpoint")
    if not isinstance(saved["rng"], dict) or set(saved["rng"]) != {"cpu", "cuda"}:
        raise ValueError("Checkpoint lacks the required PyTorch RNG states")
    if (saved["rng"]["cuda"] is not None) != (device.type == "cuda"):
        raise ValueError("Checkpoint RNG device does not match the training device")
    ignored = {
        "total_iterations", "save_dir", "save_every", "save_name", "auto_resume",
        "log_base", "resume_log_dir", "log_every_updates", "eval_points",
        "derivative_plot_window",
    }
    for name, value in saved_cfg.items():
        if name not in ignored and getattr(cfg, name) != value:
            raise ValueError(f"Restart configuration differs for {name}; restore the saved setting or start fresh")
    iteration = saved["iteration"]
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError("Checkpoint has an invalid completed iteration")
    if saved["global_step"] != iteration:
        raise ValueError("Eikonal global_step must equal its completed outer iteration")
    restart_schedule_config(cfg, saved)
    return saved


def save_checkpoint(payload: dict, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
