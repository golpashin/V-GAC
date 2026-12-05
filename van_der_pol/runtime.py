import os
import math
import socket
from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.distributed as dist

from config import Config, actor_noise_scale_schedule
from problem import VanDerPolEnvCPU
from networks import SquashedGaussianPolicy


########## Distributed runtime and checkpoints ##########

def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return int(s.getsockname()[1])


def ddp_setup(rank: int, world_size: int, master_port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)


def ddp_cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


# Split rollout workers evenly across ranks and leave any remainder unused.
def compute_equal_worker_allocation(total_workers: int, world_size: int) -> Tuple[int, int]:
    total_used = (total_workers // world_size) * world_size
    per_rank = total_used // world_size
    return per_rank, total_used


# Average a stack of scalar diagnostics across ranks.
def reduce_mean_stack(x: torch.Tensor) -> torch.Tensor:
    y = x.detach()
    dist.all_reduce(y, op=dist.ReduceOp.SUM)
    y /= float(dist.get_world_size())
    return y


# Synchronize actor gradients with one NCCL all-reduce.
class FusedGradAverager:
    def __init__(self, params: List[torch.nn.Parameter], world_size: int, device: torch.device):
        self.params = [p for p in params if p.requires_grad]
        self.numels = [p.numel() for p in self.params]
        self.total = int(sum(self.numels))
        self.world_size = float(world_size)
        self.buf = torch.empty(self.total, device=device, dtype=torch.float32)

    @torch.no_grad()
    def allreduce_mean_(self) -> None:
        off = 0
        for p, n in zip(self.params, self.numels):
            if p.grad is None:
                self.buf[off:off + n].zero_()
            else:
                g = p.grad
                if g.dtype != torch.float32:
                    self.buf[off:off + n].copy_(g.float().view(-1))
                else:
                    self.buf[off:off + n].copy_(g.view(-1))
            off += n

        dist.all_reduce(self.buf, op=dist.ReduceOp.SUM)
        self.buf.div_(self.world_size)

        off = 0
        for p, n in zip(self.params, self.numels):
            if p.grad is not None:
                view = self.buf[off:off + n].view_as(p.grad)
                if p.grad.dtype != torch.float32:
                    p.grad.copy_(view.to(dtype=p.grad.dtype))
                else:
                    p.grad.copy_(view)
            off += n


# Rollout worker state
def capture_worker_state(env: VanDerPolEnvCPU) -> dict:
    return {
        "state": env.state.tolist(),
        "episode_length": env.ep_len,
        "environment_rng": env.rng.bit_generator.state,
        "torch_rng": torch.get_rng_state().tolist(),
    }


def restore_worker_state(env: VanDerPolEnvCPU, saved: dict) -> np.ndarray:
    env.state = np.asarray(saved["state"], dtype=np.float32)
    env.ep_len = int(saved["episode_length"])
    env.rng.bit_generator.state = saved["environment_rng"]
    torch.set_rng_state(torch.tensor(saved["torch_rng"], dtype=torch.uint8))
    return env.state.copy()


def rollout_worker_loop(conn, cfg: Config, global_worker_id: int):
    torch.set_num_threads(1)

    torch.manual_seed(cfg.seed + 1000 * global_worker_id)

    actor = SquashedGaussianPolicy(cfg, hidden_dims=cfg.actor_hidden).cpu()
    actor.eval()

    env = VanDerPolEnvCPU(cfg, seed=cfg.seed + 2000 * global_worker_id)
    state = env.reset()

    while True:
        msg = conn.recv()
        cmd = msg["cmd"]
        if cmd == "close":
            break
        if cmd == "get_state":
            conn.send(capture_worker_state(env))
            continue
        if cmd == "set_state":
            state = restore_worker_state(env, msg["state"])
            conn.send(None)
            continue
        if cmd != "rollout":
            raise RuntimeError(f"Unknown cmd: {cmd}")

        actor_sd_cpu: Dict[str, torch.Tensor] = msg["actor_state_dict"]
        steps: int = msg["steps"]

        actor.load_state_dict(actor_sd_cpu)
        actor.set_noise_scale(msg["actor_noise_scale"])
        actor._require_stochastic_policy()
        actor.eval()

        states = np.zeros((steps, cfg.state_dim), dtype=np.float32)
        latent_actions = np.zeros((steps, cfg.action_dim), dtype=np.float32)
        logps = np.zeros((steps,), dtype=np.float32)
        rewards = np.zeros((steps,), dtype=np.float32)
        dones = np.zeros((steps,), dtype=np.bool_)
        done_codes = np.zeros((steps,), dtype=np.int32)
        next_states = np.zeros((steps, cfg.state_dim), dtype=np.float32)
        dts = np.zeros((steps,), dtype=np.float32)

        # Episode statistics for this rollout window
        episode_done_codes = []
        episode_terminal_norms = []

        # Integrated running cost over all steps in this rollout window
        window_int_cost_sum = 0.0

        for t in range(steps):
            states[t] = state
            s_t = torch.from_numpy(state).float().unsqueeze(0)
            a_t, logp_t, latent_t = actor.sample_action_and_logp(s_t)
            a_np = a_t.squeeze(0).cpu().numpy().astype(np.float32)
            logp = float(logp_t.item())

            next_state, reward, done, done_code, terminal_state = env.step(a_np)
            dts[t] = env.last_step_dt
            window_int_cost_sum += float(env.last_step_running_cost)

            latent_actions[t] = latent_t.squeeze(0).cpu().numpy()
            logps[t] = logp
            rewards[t] = reward
            dones[t] = done
            done_codes[t] = done_code
            next_states[t] = terminal_state

            if done:
                episode_done_codes.append(int(env.last_done_code))
                episode_terminal_norms.append(float(env.last_episode_terminal_norm))

            state = next_state

        conn.send({
            "states": states,
            "latent_actions": latent_actions,
            "logps": logps,
            "rewards": rewards,
            "dones": dones,
            "done_codes": done_codes,
            "next_states": next_states,
            "dts": dts,
            "last_state": state.copy(),
            "episode_done_codes": np.asarray(episode_done_codes, dtype=np.int32),
            "episode_terminal_norms": np.asarray(episode_terminal_norms, dtype=np.float32),
            "window_int_cost_sum": float(window_int_cost_sum),
        })


def start_rollout_workers(cfg: Config, global_worker_ids: List[int]):
    ctx = mp.get_context("spawn")
    conns = []
    procs = []
    for gid in global_worker_ids:
        parent_conn, child_conn = ctx.Pipe()
        p = ctx.Process(target=rollout_worker_loop, args=(child_conn, cfg, gid))
        p.daemon = True
        p.start()
        conns.append(parent_conn)
        procs.append(p)
    return conns, procs


def stop_rollout_workers(conns, procs):
    for c in conns:
        try:
            c.send({"cmd": "close"})
        except Exception:
            pass
    for p in procs:
        p.join(timeout=5)


# Training RNG state
def capture_training_rng(device: torch.device) -> dict:
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_training_rng(saved: dict, device: torch.device) -> None:
    torch.set_rng_state(saved["cpu"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda"].cpu(), device)


# Keep a resumed checkpoint tied to its TensorBoard directory.
def choose_tensorboard_log_dir(cfg: Config, checkpoint: dict | None = None, explicit_log_dir: str | None = None) -> str:
    path = explicit_log_dir
    if not path and checkpoint is not None:
        path = cfg.resume_log_dir or checkpoint["log_dir"]
    return os.path.abspath(os.path.expanduser(path or cfg.log_base))


# Use latest.pt, or the highest numbered snapshot if it is missing.
def resolve_resume_checkpoint(cfg: Config, explicit_path: str | None = None) -> str | None:
    if explicit_path:
        return os.path.abspath(os.path.expanduser(explicit_path))
    if not cfg.auto_resume:
        return None
    save_dir = os.path.abspath(os.path.expanduser(cfg.save_dir))
    latest = os.path.join(save_dir, cfg.save_name)
    if os.path.isfile(latest):
        return latest
    if not os.path.isdir(save_dir):
        return None
    snapshots = []
    with os.scandir(save_dir) as entries:
        for entry in entries:
            if entry.is_file() and entry.name.startswith("ckpt_iter_") and entry.name.endswith(".pt"):
                iteration = entry.name[len("ckpt_iter_"):-len(".pt")]
                if iteration.isdigit():
                    snapshots.append((int(iteration), entry.path))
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
        "iteration", "global_step", "env_steps_total", "update_counter", "config",
        "world_size", "rank_states", "actor_state_dict", "critic_state_dict",
        "prox_state_dict", "opt_actor_state_dict", "opt_critic_state_dict", "opt_prox_state_dict",
        "episode_counts", "actor_noise_scale", "schedule_total_iterations", "log_dir",
    }
    missing = required - saved.keys()
    if missing:
        raise ValueError("Checkpoint lacks complete restart state: " + ", ".join(sorted(missing)))
    saved_cfg = saved["config"]
    if not isinstance(saved_cfg, dict) or saved_cfg.keys() != cfg.__dict__.keys():
        raise ValueError("Checkpoint configuration does not match this trainer")
    saved_output_scale = float(saved_cfg["critic_spectral_norm_scale"]) if saved_cfg["critic_spectral_norm"] else 1.0
    requested_output_scale = float(cfg.critic_spectral_norm_scale) if cfg.critic_spectral_norm else 1.0
    if not math.isfinite(saved_output_scale) or saved_output_scale <= 0:
        raise ValueError("Checkpoint has an invalid critic spectral-normalization scale")
    if saved_output_scale != requested_output_scale:
        raise ValueError("Restart configuration differs for critic_spectral_norm_scale; restore the saved setting")
    if saved["world_size"] != world_size or len(saved["rank_states"]) != world_size:
        raise ValueError("Restart requires the same number of GPUs as the saved run")
    ignored = {
        "total_iterations", "save_dir", "save_every", "save_name", "auto_resume",
        "log_base", "resume_log_dir", "log_every_updates", "print_every_iterations", "critic_spectral_norm_scale",
    }
    if not cfg.critic_spectral_norm:
        ignored.update(("critic_spectral_n_power_iterations", "critic_spectral_eps"))
    if not cfg.decay_entropy_coef:
        ignored.update(("min_entropy_coef", "entropy_decay_end_iteration"))
    if not cfg.decay_actor_noise:
        ignored.update(("actor_noise_scale_start", "actor_noise_scale_end"))
    if not cfg.decay_critic_lr:
        ignored.update(("min_lr_critic", "percentage_iterations"))
    if not cfg.widen_alpha_range:
        ignored.update(("alpha_min_final", "alpha_max_final", "alpha_schedule_fraction"))
    for name, value in saved_cfg.items():
        if name not in ignored and getattr(cfg, name) != value:
            raise ValueError(f"Restart configuration differs for {name}; restore the saved setting or start fresh")
    if isinstance(saved["iteration"], bool) or not isinstance(saved["iteration"], int) or saved["iteration"] < 0:
        raise ValueError("Checkpoint has an invalid completed iteration")
    schedule_cfg = restart_schedule_config(cfg, saved)
    saved_scale = float(saved["actor_noise_scale"])
    expected_scale = actor_noise_scale_schedule(schedule_cfg, max(saved["iteration"] - 1, 0))
    if cfg.decay_actor_noise and saved["iteration"] == saved_cfg["total_iterations"]:
        # Completed runs save a deterministic actor; the next rollout restores its scheduled scale.
        expected_scale = 0.0
    if not math.isfinite(saved_scale) or not math.isclose(saved_scale, expected_scale, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError("Checkpoint actor-noise scale does not match its saved training iteration")
    workers_per_rank, _ = compute_equal_worker_allocation(cfg.num_rollout_workers, world_size)
    if any(len(state["workers"]) != workers_per_rank for state in saved["rank_states"]):
        raise ValueError("Restart requires the saved rollout-worker allocation")
    return saved


def save_checkpoint(payload: dict, path: str) -> None:
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)
