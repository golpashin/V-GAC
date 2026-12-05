# Training used 1 GPU.
"""
Kruzkov transformed strong-form PINN for the one-dimensional Eikonal equation.

Run on CPU: python main.py --gpus 0
Run on one GPU: python main.py --gpus 1
Edit config.py to change training parameters. Each realization trains one seed.

--gpus N selects CPU (0) or one CUDA GPU (1); the default uses config.py.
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

# Set this before importing PyTorch through the training modules.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from config import Config
from train import train_worker


# Command-line entry point
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, choices=(0, 1), default=None, help="0 = CPU; 1 = one CUDA GPU. PINN training is single-process.")
    parser.add_argument("--resume", type=str, default=None, help="Override automatic checkpoint selection")
    parser.add_argument("--log-dir", type=str, default=None, help="TensorBoard event folder to use; overrides the checkpoint's saved log directory")
    args = parser.parse_args()

    cfg = Config()
    if args.gpus is not None:
        cfg = replace(cfg, device="cuda" if args.gpus else "cpu")
    train_worker(cfg, resume_path=args.resume, log_dir=args.log_dir)


if __name__ == "__main__":
    main()
