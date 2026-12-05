from __future__ import annotations

import os
import socket
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn

from config import Config


########## Distributed runtime and checkpoints ##########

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


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


def ddp_setup(rank: int, world_size: int, master_port: int | None, cfg: Config) -> torch.device:
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        device = torch.device("cuda", rank if world_size > 1 else (device.index or 0))
        torch.cuda.set_device(device)
    if world_size > 1:
        if device.type != "cuda":
            raise ValueError("Distributed training requires CUDA devices")
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        dist.init_process_group(backend="nccl", init_method="env://", rank=rank, world_size=world_size)
    return device


def ddp_cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def broadcast_module(module: nn.Module, world_size: int) -> None:
    if world_size > 1:
        for tensor in module.state_dict().values():
            dist.broadcast(tensor, src=0)


# Average each parameter gradient across ranks before clipping.
def average_gradients(module: nn.Module, world_size: int) -> None:
    if world_size > 1:
        for p in module.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(world_size)


# Average a stack of scalar diagnostics across ranks.
def reduce_mean_stack(x: torch.Tensor) -> torch.Tensor:
    y = x.detach().clone()
    if dist.is_initialized():
        dist.all_reduce(y, op=dist.ReduceOp.SUM)
        y.div_(dist.get_world_size())
    return y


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
    if saved["cuda"] is not None:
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


def load_restart_checkpoint(path: str, cfg: Config, world_size: int) -> dict:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "iteration", "global_step", "config", "world_size", "rank_states",
        "critic_state_dict", "prox_state_dict",
        "opt_critic_state_dict", "opt_prox_state_dict", "critic_scheduler_state_dict",
        "prox_scheduler_state_dict", "schedule_total_iterations", "log_dir",
        "history", "last_training_terms", "evaluation", "final_metrics", "device",
    }
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint must contain a training-state dictionary")
    missing = required - saved.keys()
    if missing:
        raise ValueError("Checkpoint lacks complete restart state: " + ", ".join(sorted(missing)))
    saved_cfg = saved["config"]
    requested = asdict(cfg)
    if saved_cfg.keys() != requested.keys():
        raise ValueError("Checkpoint configuration does not match this trainer")
    saved_eta = saved_cfg["eta"] if saved_cfg["eta"] is not None else 1.0 / (1.0 + saved_cfg["alpha_max_start"])
    requested_eta = cfg.eta if cfg.eta is not None else 1.0 / (1.0 + cfg.alpha_max_start)
    if saved_eta != requested_eta:
        raise ValueError("Restart configuration differs for eta; restore the saved setting")
    if saved["world_size"] != world_size or len(saved["rank_states"]) != world_size:
        raise ValueError("Restart requires the saved number of training processes")
    device = resolve_device(cfg.device)
    saved_device = torch.device(saved["device"])
    if saved_device.type != device.type:
        raise ValueError("Restart requires the same CPU/CUDA device type as the checkpoint")
    if world_size == 1 and (saved_device.index or 0) != (device.index or 0):
        raise ValueError("Restart requires the same CUDA device index as the checkpoint")
    for rank, state in enumerate(saved["rank_states"]):
        if state.get("rank") != rank or "rng" not in state:
            raise ValueError("Checkpoint rank states are missing or out of order")
        if not {"cpu", "cuda"}.issubset(state["rng"]):
            raise ValueError("Checkpoint is missing PyTorch RNG state")
        if (state["rng"]["cuda"] is not None) != (device.type == "cuda"):
            raise ValueError("Checkpoint RNG device does not match the requested training device")
    ignored = {
        "total_iterations", "save_dir", "save_every", "save_name", "auto_resume",
        "log_base", "resume_log_dir", "log_every_updates", "eval_points",
        "derivative_plot_window", "device", "eta",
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
