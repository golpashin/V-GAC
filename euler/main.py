# Training used 8 GPUs, with 16 CPU rollout workers.
"""
Euler rigid-body V-GAC training.

Run as: python main.py --gpus 8
Edit config.py to change training parameters.

--gpus N selects the number of visible GPUs; the default uses all visible GPUs.
--resume checkpoints/latest.pt selects a checkpoint explicitly.
--log-dir runs selects the TensorBoard event directory.

Checkpoints and TensorBoard events go to checkpoints/ and runs/ in the current
working directory. Training resumes automatically when a checkpoint is present.
Increase total_iterations in config.py to continue a completed run.
View the logs with: tensorboard --logdir runs
"""
import argparse
import os

# Set this before importing PyTorch, including in spawned processes.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.multiprocessing as mp

torch.use_deterministic_algorithms(True, warn_only=True)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NCCL_DEBUG", "WARN")

from config import Config, validate_config
from runtime import find_free_port, choose_tensorboard_log_dir, resolve_resume_checkpoint, restart_schedule_config, load_restart_checkpoint
from train import train_worker


# Command-line entry point
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, default=None, help="Number of GPUs to use on this node (default: all visible)")
    parser.add_argument("--resume", type=str, default=None, help="Override automatic checkpoint selection")
    parser.add_argument("--log-dir", type=str, default=None, help="TensorBoard event folder to use; overrides the checkpoint's saved log directory")
    args = parser.parse_args()

    cfg = Config()
    validate_config(cfg)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script.")

    avail = torch.cuda.device_count()
    world_size = int(args.gpus if args.gpus is not None else avail)
    if world_size < 1 or world_size > avail:
        raise ValueError(f"--gpus must be in [1, {avail}], got {world_size}")
    resume_path = resolve_resume_checkpoint(cfg, args.resume)
    restart = load_restart_checkpoint(resume_path, cfg, world_size) if resume_path else None

    log_dir = choose_tensorboard_log_dir(cfg, restart, args.log_dir)
    if restart is not None and restart["iteration"] >= cfg.total_iterations:
        print(f"[MAIN] Checkpoint {resume_path} already completed {restart['iteration']} iterations; requested total_iterations={cfg.total_iterations}. No training needed.")
        print(f"[MAIN] TensorBoard log dir: {log_dir}")
        return
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(cfg.save_dir, exist_ok=True)
    master_port = find_free_port()
    print(f"[MAIN] visible GPUs={avail}, using world_size={world_size}, master_port={master_port}")
    print(f"[MAIN] TensorBoard log dir: {log_dir}")
    if restart is not None:
        print(f"[MAIN] Resuming iteration {restart['iteration'] + 1} from {resume_path}")
        schedule_horizon = restart_schedule_config(cfg, restart).total_iterations
        if schedule_horizon != cfg.total_iterations:
            print(f"[MAIN] Keeping the original schedule horizon of {schedule_horizon} iterations.")
    del restart
    print(f"[MAIN] iterations={cfg.total_iterations}, seed={cfg.seed}, lr_actor={cfg.lr_actor:g}, lambda_jet={cfg.lambda_jet:g}, lr_prox={cfg.lr_prox:g}, lambda_prox_opt={cfg.lambda_prox_opt:g}, K={cfg.num_M_mats}, log_std_init={cfg.log_std_init:g}")
    if cfg.decay_actor_noise:
        print(f"[MAIN] actor noise scale: {cfg.actor_noise_scale_start:g} -> {cfg.actor_noise_scale_end:g} during training, then 0 after training")

    mp.spawn(train_worker, args=(world_size, cfg, master_port, log_dir, resume_path), nprocs=world_size, join=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
