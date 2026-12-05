# Training used 8 GPUs for 4 seeds, with 2 GPUs and 4 CPU rollout processes per seed.
# Each seed used 16 environment streams.
"""
Van der Pol V-GAC training with four independent seeds by default.

Run as: python main.py --gpus 8
Edit config.py to change training parameters or the seed list and GPUs per seed.

--gpus N sets the total GPU count across all seeds; the default uses the configured allocation.
--resume NAME loads a checkpoint from every seed directory (e.g. latest.pt or ckpt_iter_020000.pt).
Each seed directory must contain NAME. The checkpoints must agree on the completed
iteration, environment steps, PPO samples processed, and PPO updates.
--log-dir runs sets the root directory for the per-seed and mean TensorBoard logs.

Checkpoints and TensorBoard events go to checkpoints/ and runs/ in the current
working directory. Training resumes from the latest checkpoint common to all seeds.
Increase total_iterations in config.py to continue a completed run.
View the seed mean with: tensorboard --logdir runs/seeds_0_1_2_3/means_0_1_2_3
"""
import argparse
import os
import tempfile
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NCCL_DEBUG", "WARN")

import torch
import torch.multiprocessing as mp

from config import Config, validate_config
from problem import prepare_rollout_kernel
from runtime import select_restarts, load_restart_checkpoint
from train import train_worker


# Split each seed's rollout streams and curvature banks evenly across its GPUs.
def parallel_layout(cfg: Config, total_gpus: int) -> int:
    if not cfg.seeds or any(type(s) is not int or s < 0 for s in cfg.seeds) or len(set(cfg.seeds)) != len(cfg.seeds):
        raise ValueError("Choose a nonempty list of distinct nonnegative integer seeds in config.py")
    if type(total_gpus) is not int or total_gpus < 1 or total_gpus % len(cfg.seeds):
        raise ValueError("The total GPU count must divide evenly among the training seeds")
    gpus_per_seed = total_gpus // len(cfg.seeds)
    groups, streams, processes = cfg.curvature_bank_groups, cfg.num_rollout_workers, cfg.rollout_processes_per_seed
    if type(processes) is not int or processes < 1 or processes % gpus_per_seed or streams % processes:
        raise ValueError("Split the rollout processes evenly among each seed's GPUs and the logical streams evenly among its processes")
    if type(groups) is not int or groups < 1 or groups % gpus_per_seed or streams % groups or cfg.minibatch_size % groups:
        raise ValueError("Split the curvature banks evenly among each seed's GPUs and the logical streams and minibatch evenly among its banks")
    if streams * cfg.steps_per_worker < cfg.minibatch_size:
        raise ValueError("The per-seed rollout must contain at least one full PPO minibatch")
    return gpus_per_seed


# Command-line entry point
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, default=None, help="Total GPUs on this node (default: seed count times gpus_per_seed)")
    parser.add_argument("--resume", type=str, default=None, help="Override automatic common checkpoint selection")
    parser.add_argument("--log-dir", type=str, default=None, help="TensorBoard root for the experiment")
    args = parser.parse_args()

    cfg = Config()
    validate_config(cfg)

    total_gpus = args.gpus if args.gpus is not None else len(cfg.seeds) * cfg.gpus_per_seed
    gpus_per_seed = parallel_layout(cfg, total_gpus)
    if not torch.cuda.is_available() or total_gpus > torch.cuda.device_count():
        raise RuntimeError(f"Training requests {total_gpus} GPUs; this process sees {torch.cuda.device_count()}. Launch once inside the GPU allocation.")

    seed_ids = "_".join(str(s) for s in cfg.seeds)
    experiment = f"seeds_{seed_ids}"
    checkpoint_root = Path(cfg.save_dir).expanduser().resolve() / experiment
    log_root = Path(args.log_dir or cfg.resume_log_dir or cfg.log_base).expanduser().resolve() / experiment
    configs = [replace(cfg, seed=s, gpus_per_seed=gpus_per_seed, save_dir=str(checkpoint_root / f"seed_{s}")) for s in cfg.seeds]
    log_dirs = [str(log_root / f"seed_{s}") for s in cfg.seeds]
    mean_dir = str(log_root / f"means_{seed_ids}")

    import fcntl
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    with (checkpoint_root / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another trainer is already using {checkpoint_root}") from exc
        paths = select_restarts(configs, args.resume, gpus_per_seed)
        restarts = [load_restart_checkpoint(p, c, gpus_per_seed) if p else None for p, c in zip(paths, configs)]
        counters = {(r["iteration"], r["env_steps_total"], r["global_step"], r["update_counter"]) if r else (0, 0, 0, 0) for r in restarts}
        if len(counters) != 1:
            raise ValueError("All seeds must resume at the same iteration, rollout count and PPO update to average matching steps")
        first_iteration = counters.pop()[0]
        if args.resume:
            for c in configs:
                if any(p.stem[10:].isdigit() and int(p.stem[10:]) > first_iteration for p in Path(c.save_dir).glob("ckpt_iter_*.pt")):
                    raise ValueError("To branch from an older snapshot, use a new save_dir and log_base and pass its source path with {seed}")
        if all(restarts) and not (args.log_dir or cfg.resume_log_dir):
            # Keep the old log location after an ordinary resume in the same output tree.
            if all(Path(r["config"]["save_dir"]).resolve() == Path(c.save_dir) for r, c in zip(restarts, configs)):
                log_dirs = [r["log_dir"] for r in restarts]
                if len(configs) > 1:
                    mean_dir = str(Path(log_dirs[0]).parent / f"means_{seed_ids}")
        print(f"[MAIN] seeds={cfg.seeds}, GPUs per seed={gpus_per_seed}, rollout processes per seed={cfg.rollout_processes_per_seed}, logical streams per seed={cfg.num_rollout_workers}", flush=True)
        print(f"[MAIN] iterations={cfg.total_iterations}, lr_actor={cfg.lr_actor:g}, lambda_jet={cfg.lambda_jet:g}, lr_prox={cfg.lr_prox:g}, lambda_prox_opt={cfg.lambda_prox_opt:g}, K={cfg.num_M_mats}, log_std_init={cfg.log_std_init:g}", flush=True)
        if cfg.decay_actor_noise:
            print(f"[MAIN] actor noise scale: {cfg.actor_noise_scale_start:g} -> {cfg.actor_noise_scale_end:g} during training, then 0 after training", flush=True)
        print(f"[MAIN] checkpoints: {checkpoint_root}", flush=True)
        print(f"[MAIN] TensorBoard mean: {mean_dir}", flush=True)
        if first_iteration >= cfg.total_iterations:
            print(f"[MAIN] All seeds already completed {first_iteration} iterations.", flush=True)
            return
        horizons = [f"seed {c.seed}={r['schedule_total_iterations']}" for c, r in zip(configs, restarts) if r is not None and r["schedule_total_iterations"] != cfg.total_iterations]
        if horizons:
            print(f"[MAIN] Keeping the original schedule horizons in iterations: {', '.join(horizons)}", flush=True)
        del restarts

        print(f"[MAIN] Training iterations {first_iteration + 1} through {cfg.total_iterations} for each seed.", flush=True)
        prepare_rollout_kernel(cfg.use_c_rollout)
        with tempfile.TemporaryDirectory(prefix="vdp_ddp_") as rendezvous:
            init_method = (Path(rendezvous).resolve() / "store").as_uri()
            mp.spawn(train_worker, args=(total_gpus, configs, init_method, log_dirs, paths, mean_dir), nprocs=total_gpus, join=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
