# Training used 4 GPUs.
"""
Actor-free V-GAC for the one-dimensional Eikonal.

Run on CPU: python main.py --gpus 0
Run on four GPUs: python main.py --gpus 4
Edit config.py to change training parameters (the figure uses seed 7 and four GPUs).

--gpus N selects CPU (0) or N CUDA processes; the default uses config.py.
--resume checkpoints/latest.pt selects a checkpoint explicitly.
--log-dir runs selects the TensorBoard event directory.

Checkpoints and TensorBoard events go to checkpoints/ and runs/ in the current
working directory. Training resumes automatically when a checkpoint is present.
Increase total_iterations in config.py to continue a completed run.
View the logs with: tensorboard --logdir runs
"""
from __future__ import annotations

import argparse
import os
from dataclasses import replace

# Set this before importing PyTorch, including in spawned processes.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.multiprocessing as mp

from config import Config
from runtime import resolve_device, find_free_port, choose_tensorboard_log_dir, resolve_resume_checkpoint, load_restart_checkpoint
from train import train_worker


# Command-line entry point
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=None, help="0 = CPU; N > 0 launches N CUDA processes")
    parser.add_argument("--resume", type=str, default=None, help="Override automatic checkpoint selection")
    parser.add_argument("--log-dir", type=str, default=None, help="TensorBoard event folder to use; overrides the checkpoint's saved log directory")
    args = parser.parse_args()

    cfg = Config()
    if args.gpus is not None:
        if args.gpus < 0:
            parser.error("--gpus must be nonnegative")
        cfg = replace(cfg, device="cpu" if args.gpus == 0 else "cuda")
    device = resolve_device(cfg.device)
    world_size = max(args.gpus or 1, 1)
    if device.type == "cuda" and world_size > torch.cuda.device_count():
        parser.error("Requested more GPUs than are visible")
    if cfg.minibatch_size % world_size != 0:
        parser.error("Global minibatch_size must be divisible by the number of processes")
    master_port = find_free_port() if world_size > 1 else None
    resume_path = resolve_resume_checkpoint(cfg, args.resume)
    restart = load_restart_checkpoint(resume_path, cfg, world_size) if resume_path else None
    log_dir = choose_tensorboard_log_dir(cfg, restart, args.log_dir)
    if restart is not None and restart["iteration"] >= cfg.total_iterations:
        print(f"[MAIN] Checkpoint already completed {restart['iteration']} iterations.", flush=True)
        print(f"[SAVE] {resume_path}", flush=True)
        print(f"[MAIN] TensorBoard log dir: {log_dir}", flush=True)
        return
    del restart
    if world_size == 1:
        train_worker(0, world_size, cfg, master_port, log_dir, resume_path)
    else:
        mp.spawn(train_worker, args=(world_size, cfg, master_port, log_dir, resume_path), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
