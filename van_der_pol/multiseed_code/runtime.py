import os
import math
from dataclasses import replace
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from config import Config, actor_noise_scale_schedule
from problem import VanDerPolEnvCPU, rollout_environment_class
from networks import SquashedGaussianPolicy


########## Distributed runtime and checkpoints ##########

# All ranks create the seed groups in the same order.
def ddp_setup(global_rank: int, total_gpus: int, gpus_per_seed: int, init_method: str):
    dist.init_process_group(backend="nccl", init_method=init_method, rank=global_rank, world_size=total_gpus)
    if total_gpus == gpus_per_seed:
        return dist.group.WORLD, None

    seed_group = None
    for first_rank in range(0, total_gpus, gpus_per_seed):
        ranks = list(range(first_rank, first_rank + gpus_per_seed))
        group = dist.new_group(ranks)
        if global_rank in ranks:
            seed_group = group

    # Only seed leaders use this group, for TensorBoard scalar means.
    leaders = dist.new_group(list(range(0, total_gpus, gpus_per_seed)))
    return seed_group, leaders


def ddp_cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


# Split rollout workers evenly across ranks and leave any remainder unused.
def compute_equal_worker_allocation(total_workers: int, world_size: int) -> Tuple[int, int]:
    total_used = (total_workers // world_size) * world_size
    per_rank = total_used // world_size
    return per_rank, total_used


# Average a stack of scalar diagnostics across ranks.
def reduce_mean_stack(x: torch.Tensor, group) -> torch.Tensor:
    y = x.detach()
    dist.all_reduce(y, op=dist.ReduceOp.SUM, group=group)
    y /= float(dist.get_world_size(group))
    return y


# Synchronize actor gradients with one NCCL all-reduce.
class FusedGradAverager:
    def __init__(self, params: List[torch.nn.Parameter], world_size: int, device: torch.device, group):
        self.params = [p for p in params if p.requires_grad]
        self.numels = [p.numel() for p in self.params]
        self.total = int(sum(self.numels))
        self.world_size = float(world_size)
        self.group = group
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

        dist.all_reduce(self.buf, op=dist.ReduceOp.SUM, group=self.group)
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
def capture_worker_state(env: VanDerPolEnvCPU, generator: torch.Generator) -> dict:
    return {
        "state": env.state.tolist(),
        "episode_length": env.ep_len,
        "environment_rng": env.rng.bit_generator.state,
        "torch_rng": generator.get_state().tolist(),
    }


def restore_worker_state(env: VanDerPolEnvCPU, generator: torch.Generator, saved: dict) -> None:
    env.state = np.asarray(saved["state"], dtype=np.float32)
    env.ep_len = int(saved["episode_length"])
    env.rng.bit_generator.state = saved["environment_rng"]
    generator.set_state(torch.tensor(saved["torch_rng"], dtype=torch.uint8))


# Each CPU process evaluates one actor on several independent environments.
def rollout_worker_loop(conn, cfg: Config, global_worker_ids: List[int]):
    torch.set_num_threads(1)
    env_type = rollout_environment_class() if cfg.use_c_rollout else VanDerPolEnvCPU
    envs = []
    generators = []
    for gid in global_worker_ids:
        torch.manual_seed(cfg.seed + 1000 * gid)
        actor = SquashedGaussianPolicy(cfg, hidden_dims=cfg.actor_hidden).cpu()
        # Keep each environment's action generator at its post-initialization state.
        generators.append(torch.Generator().set_state(torch.get_rng_state()))
        env = env_type(cfg, seed=cfg.seed + 2000 * gid)
        env.reset()
        envs.append(env)
    actor.eval()
    count = len(envs)

    while True:
        msg = conn.recv()
        cmd = msg["cmd"]
        if cmd == "close":
            break
        if cmd == "get_state":
            conn.send([capture_worker_state(env, gen) for env, gen in zip(envs, generators)])
            continue
        if cmd == "set_state":
            if len(msg["states"]) != count:
                raise ValueError("Restart requires one state per rollout environment")
            for env, gen, saved in zip(envs, generators, msg["states"]):
                restore_worker_state(env, gen, saved)
            conn.send(None)
            continue
        if cmd != "rollout":
            raise RuntimeError(f"Unknown cmd: {cmd}")

        steps: int = msg["steps"]
        actor.load_state_dict({k: torch.as_tensor(v) for k, v in msg["actor_state_dict"].items()})
        actor.set_noise_scale(msg["actor_noise_scale"])
        actor._require_stochastic_policy()

        states = np.empty((count, steps, cfg.state_dim), dtype=np.float32)
        latent_actions = np.empty((count, steps, cfg.action_dim), dtype=np.float32)
        logps = np.empty((count, steps), dtype=np.float32)
        rewards = np.empty((count, steps), dtype=np.float32)
        dones = np.empty((count, steps), dtype=np.bool_)
        done_codes = np.empty((count, steps), dtype=np.int32)
        next_states = np.empty_like(states)
        dts = np.empty((count, steps), dtype=np.float32)

        # Episode statistics for this rollout window
        episode_done_codes = [[] for _ in envs]
        episode_terminal_norms = [[] for _ in envs]

        # Integrated running cost over all steps in this rollout window
        window_int_cost_sum = np.zeros(count, dtype=np.float64)

        for t in range(steps):
            state = np.stack([env.state for env in envs])
            states[:, t] = state
            a_t, logp_t, latent_t = actor.sample_action_and_logp(torch.from_numpy(state), generators)
            latent_actions[:, t] = latent_t.numpy()
            logps[:, t] = logp_t.numpy()
            for i, (env, action) in enumerate(zip(envs, a_t.numpy())):
                _, reward, done, done_code, terminal_state = env.step(action)
                dts[i, t] = env.last_step_dt
                window_int_cost_sum[i] += env.last_step_running_cost
                rewards[i, t] = reward
                dones[i, t] = done
                done_codes[i, t] = done_code
                next_states[i, t] = terminal_state
                if done:
                    episode_done_codes[i].append(int(env.last_done_code))
                    episode_terminal_norms[i].append(float(env.last_episode_terminal_norm))

        conn.send([{
            "states": states[i],
            "latent_actions": latent_actions[i],
            "logps": logps[i],
            "rewards": rewards[i],
            "dones": dones[i],
            "done_codes": done_codes[i],
            "next_states": next_states[i],
            "dts": dts[i],
            "last_state": env.state.copy(),
            "episode_done_codes": np.asarray(episode_done_codes[i], dtype=np.int32),
            "episode_terminal_norms": np.asarray(episode_terminal_norms[i], dtype=np.float32),
            "window_int_cost_sum": float(window_int_cost_sum[i]),
        } for i, env in enumerate(envs)])


def start_rollout_workers(cfg: Config, global_worker_ids: List[int], processes_per_rank: int | None = None):
    ctx = mp.get_context("spawn")
    count = len(global_worker_ids) if processes_per_rank is None else processes_per_rank
    if count < 1 or len(global_worker_ids) < count or len(global_worker_ids) % count:
        raise ValueError("The local rollout environments must divide evenly among the CPU processes")
    group_size = len(global_worker_ids) // count
    conns = []
    procs = []
    try:
        for start in range(0, len(global_worker_ids), group_size):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(target=rollout_worker_loop, args=(child_conn, cfg, global_worker_ids[start:start + group_size]))
            p.daemon = True
            p.start()
            child_conn.close()
            conns.append(parent_conn)
            procs.append(p)
    except BaseException:
        stop_rollout_workers(conns, procs)
        raise
    return conns, procs


def stop_rollout_workers(conns, procs):
    for c in conns:
        try:
            c.send({"cmd": "close"})
        except (BrokenPipeError, EOFError, OSError):
            pass
        c.close()
    for p in procs:
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()
            p.join()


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


# Resolve a named snapshot for every seed, or the newest complete iteration shared by all seeds.
def select_restarts(configs, resume, gpus_per_seed):
    if resume:
        paths = []
        for cfg in configs:
            path = Path(resume.replace("{seed}", str(cfg.seed))).expanduser()
            if path.is_dir():
                path = path / f"seed_{cfg.seed}" / cfg.save_name
            elif path.parent == Path(".") and (len(configs) > 1 or not path.is_file()):
                path = Path(cfg.save_dir) / path
            elif len(configs) > 1 and "{seed}" not in resume:
                raise ValueError("For multiple seeds, use a snapshot filename, an experiment directory, or a path containing {seed}")
            paths.append(str(path.resolve()))
        return paths

    snapshots = []
    for cfg in configs:
        directory = Path(cfg.save_dir)
        files = {int(p.stem[10:]): str(p) for p in directory.glob("ckpt_iter_*.pt") if p.stem[10:].isdigit()}
        latest = directory / cfg.save_name
        if latest.is_file():
            latest_iteration = load_restart_checkpoint(str(latest), cfg, gpus_per_seed)["iteration"]
            files[latest_iteration] = str(latest)
        snapshots.append(files)
    if not configs[0].auto_resume:
        if any(snapshots):
            raise ValueError("Existing seed checkpoints found with auto_resume disabled. Choose a new save_dir and log_base for a fresh run.")
        return [None] * len(configs)
    common = set.intersection(*(set(files) for files in snapshots))
    if common:
        iteration = max(common)
        return [files[iteration] for files in snapshots]
    if any(snapshots):
        print("[MAIN] No checkpoint was completed by every seed. Restarting all seeds from iteration 1.", flush=True)
    return [None] * len(configs)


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
    # Older single-seed V5 saved one curvature bank per GPU.
    if isinstance(saved_cfg, dict) and "seeds" not in saved_cfg:
        saved_cfg = dict(saved_cfg, seeds=cfg.seeds, gpus_per_seed=saved["world_size"], rollout_processes_per_seed=cfg.rollout_processes_per_seed, curvature_bank_groups=saved["world_size"])
    # Earlier checkpoints did not record a rollout backend preference.
    if isinstance(saved_cfg, dict) and "use_c_rollout" not in saved_cfg:
        saved_cfg = dict(saved_cfg, use_c_rollout=cfg.use_c_rollout)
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
        "seeds", "rollout_processes_per_seed", "use_c_rollout", "total_iterations", "save_dir", "save_every", "save_name", "auto_resume",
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


########## TensorBoard seed means ##########

class SeedMeanWriter:
    def __init__(self, log_dir: str, mean_dir: str | None, leaders_group, seed_count: int, device: torch.device, *, env_step: int | None = None, update_step: int | None = None):
        self.log_dir = Path(log_dir)
        self.mean_dir = Path(mean_dir) if mean_dir is not None and dist.get_rank() == 0 else None
        self.group = leaders_group
        self.seed_count = seed_count
        self.device = device
        self.local = None
        self.mean = None
        self.steps = (env_step or 0, update_step or 0)

        # Each event segment starts immediately after a recoverable checkpoint.
        # A single TensorBoard run can then keep its environment and PPO step axes.
        for directory in (self.log_dir, self.mean_dir):
            if directory is None:
                continue
            directory.mkdir(parents=True, exist_ok=True)
            for path in directory.glob("events.out.tfevents.*"):
                _, marker, counters = path.name.rpartition(".vdp-")
                if not marker:
                    raise ValueError(f"Found an unrelated TensorBoard event file in {directory}. Choose a new log directory.")
                start = tuple(int(s) for s in counters.split("-"))
                if start >= self.steps:
                    # Preserve superseded segments outside TensorBoard's event-file pattern.
                    os.replace(path, path.with_name(path.name.replace("tfevents", "superseded")))

    def write(self, values: dict, step: int) -> None:
        if self.local is None:
            suffix = f".vdp-{self.steps[0]:016d}-{self.steps[1]:016d}"
            self.local = SummaryWriter(log_dir=str(self.log_dir), filename_suffix=suffix)
            if self.mean_dir is not None:
                self.mean = SummaryWriter(log_dir=str(self.mean_dir), filename_suffix=suffix)

        # Average complete seed scalars after the within-seed reductions.
        for tag, value in values.items():
            self.local.add_scalar(tag, value, step)
        mean_values = values
        if self.seed_count > 1:
            tags = sorted(values)
            packet = torch.tensor([values[tag] for tag in tags], device=self.device, dtype=torch.float64)
            dist.reduce(packet, dst=0, op=dist.ReduceOp.SUM, group=self.group)
            if self.mean is not None:
                mean_values = dict(zip(tags, (packet / self.seed_count).tolist()))
        if self.mean is not None:
            for tag in values:
                self.mean.add_scalar(tag, mean_values[tag], step)

    def checkpoint(self, env_step: int, update_step: int) -> None:
        self.close()
        self.steps = (env_step, update_step)

    def flush(self) -> None:
        for writer in (self.local, self.mean):
            if writer is not None:
                writer.flush()

    def close(self) -> None:
        for writer in (self.local, self.mean):
            if writer is not None:
                writer.close()
        self.local = None
        self.mean = None
