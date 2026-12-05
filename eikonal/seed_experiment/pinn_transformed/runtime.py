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


def resolve_dtype(name: str) -> torch.dtype:
    return torch.float64 if name == "float64" else torch.float32


def seed_everything(seed: int, num_threads: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, int(num_threads)))
    try:
        torch.set_num_interop_threads(max(1, int(num_threads)))
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True, warn_only=True)


# TensorBoard scalar order
SCALAR_TAGS = {
    "pde": "loss_components/raw/critic_pde",
    "trained_residual_mae_ae": "diagnostics/pde/strong_form/trained_residual_mean_abs",
    "trained_residual_l2_rms_ae": "diagnostics/pde/strong_form/trained_residual_rms",
    "trained_residual_linf_ae": "diagnostics/pde/strong_form/trained_residual_linf",
    "original_residual_l2_rms_ae": "diagnostics/pde/strong_form/original_residual_rms",
    "mean_abs_slope_batch": "diagnostics/pde/strong_form/mean_abs_slope_batch",
    "grad_norm": "diagnostics/optimization/critic_grad_norm",
    "lr_critic": "learning_rate/critic",
    "lr_critic_used": "learning_rate/critic_used",
    "linf": "errors/linf",
    "l2_rms": "errors/l2_rms",
    "mean_abs": "errors/mean_abs",
}


# Training RNG state
def capture_training_rng(device: torch.device, generator: torch.Generator) -> dict:
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "anchors": generator.get_state(),
    }


def restore_training_rng(saved: dict, device: torch.device, generator: torch.Generator) -> None:
    torch.set_rng_state(saved["cpu"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda"].cpu(), device)
    generator.set_state(saved["anchors"].cpu())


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
        raise ValueError("Checkpoint must contain the saved training state")
    required = {
        "iteration", "global_step", "config", "critic_state_dict", "opt_critic_state_dict",
        "critic_scheduler_state_dict", "schedule_total_iterations", "log_dir",
        "history", "last_training_terms", "evaluation", "final_metrics", "device", "rng",
    }
    missing = required - saved.keys()
    if missing:
        raise ValueError("Checkpoint lacks complete restart state: " + ", ".join(sorted(missing)))
    saved_cfg = saved["config"]
    requested = asdict(cfg)
    if set(saved_cfg) != set(requested):
        raise ValueError("Checkpoint configuration does not match this trainer")
    device = resolve_device(cfg.device)
    if saved["device"] != str(device):
        raise ValueError("Restart requires the same resolved device as the checkpoint")
    if set(saved["rng"]) != {"cpu", "cuda", "anchors"}:
        raise ValueError("Checkpoint lacks the PyTorch and anchor RNG states")
    if (saved["rng"]["cuda"] is not None) != (device.type == "cuda"):
        raise ValueError("Checkpoint RNG device does not match the training device")
    ignored = {
        "total_iterations", "save_dir", "save_every", "save_name", "auto_resume",
        "log_base", "resume_log_dir", "log_every_updates", "eval_points",
        "residual_eval_points", "derivative_plot_window",
    }
    for name, value in saved_cfg.items():
        if name not in ignored and getattr(cfg, name) != value:
            raise ValueError(f"Restart configuration differs for {name}; restore the saved setting or start fresh")
    iteration = saved["iteration"]
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError("Checkpoint has an invalid completed iteration")
    if saved["global_step"] != iteration:
        raise ValueError("PINN global_step must equal its completed critic iteration")
    restart_schedule_config(cfg, saved)
    if saved["critic_scheduler_state_dict"].get("last_epoch") != iteration:
        raise ValueError("Checkpoint scheduler position disagrees with its completed iteration")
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
