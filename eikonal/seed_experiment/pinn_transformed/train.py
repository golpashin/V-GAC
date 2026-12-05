from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from config import Config, make_lr_scheduler, validate_config
from problem import Eikonal1D, sample_uniform_states
from networks import Critic
from method import pde_loss, evaluation_snapshot
from runtime import resolve_device, resolve_dtype, seed_everything, SCALAR_TAGS, capture_training_rng, restore_training_rng, choose_tensorboard_log_dir, resolve_resume_checkpoint, restart_schedule_config, load_restart_checkpoint, save_checkpoint


########## Training loop ##########

def train_worker(cfg: Config, log_dir: str | None = None, resume_path: str | None = None) -> None:
    validate_config(cfg)
    resume_path = resolve_resume_checkpoint(cfg, resume_path)
    restart = load_restart_checkpoint(resume_path, cfg) if resume_path else None
    log_dir = choose_tensorboard_log_dir(cfg, restart, log_dir)
    start_iteration = restart["iteration"] if restart is not None else 0
    if start_iteration >= cfg.total_iterations:
        print(f"[MAIN] Checkpoint already completed {start_iteration} iterations; requested total_iterations={cfg.total_iterations}. No training needed.", flush=True)
        print(f"[MAIN] Checkpoint: {resume_path}", flush=True)
        print(f"[MAIN] TensorBoard log dir: {log_dir}", flush=True)
        return

    seed_everything(cfg.seed, cfg.torch_num_threads)
    device = resolve_device(cfg.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    dtype = resolve_dtype(cfg.dtype)
    model = Eikonal1D(cfg.kappa)
    critic = Critic(cfg.critic_hidden, dtype=dtype).to(device)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=cfg.lr_critic, weight_decay=cfg.weight_decay)
    schedule_cfg = restart_schedule_config(cfg, restart)
    schedule_horizon = schedule_cfg.total_iterations
    critic_scheduler = make_lr_scheduler(opt_critic, schedule_cfg)
    # Keep anchor sampling separate from network initialization.
    generator = torch.Generator(device=device.type)
    generator.manual_seed(cfg.seed + 10000)
    if restart is not None:
        critic.load_state_dict(restart["critic_state_dict"], strict=True)
        opt_critic.load_state_dict(restart["opt_critic_state_dict"])
        critic_scheduler.load_state_dict(restart["critic_scheduler_state_dict"])

    history = list(restart["history"]) if restart else []
    last_terms = {}
    # Output directories.
    save_dir = Path(cfg.save_dir).expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    print(f"[MAIN] device={device}, iterations={cfg.total_iterations}, seed={cfg.seed}", flush=True)
    if restart:
        print(f"[MAIN] Resuming iteration {start_iteration + 1} from {resume_path}", flush=True)
        if schedule_horizon != cfg.total_iterations:
            print(f"[MAIN] Keeping the original schedule horizon of {schedule_horizon} iterations.", flush=True)

    # Preserve the training RNG state while opening the event writer.
    training_rng = restart["rng"] if restart else capture_training_rng(device, generator)
    try:
        writer = SummaryWriter(log_dir=log_dir, purge_step=start_iteration + 1 if restart else None, max_queue=1, flush_secs=1)
        writer.flush()
    finally:
        restore_training_rng(training_rng, device, generator)
    completed_iteration = start_iteration

    # Save evaluation arrays and complete restart state without advancing the RNG.
    def save_snapshot(iteration: int, evaluated=None) -> None:
        rng = capture_training_rng(device, generator)
        try:
            if evaluated is None:
                evaluated = evaluation_snapshot(critic, model, device, cfg)
            profile, error_metrics = evaluated
            payload = {
                "device": str(device),
                "iteration": iteration,
                "global_step": iteration,
                "critic_state_dict": critic.state_dict(),
                "opt_critic_state_dict": opt_critic.state_dict(),
                "critic_scheduler_state_dict": critic_scheduler.state_dict(),
                "config": asdict(cfg),
                "schedule_total_iterations": schedule_horizon,
                "rng": rng,
                "log_dir": log_dir,
                "history": history,
                "last_training_terms": last_terms,
                "evaluation": profile,
                "final_metrics": error_metrics,
            }
            writer.flush()
            save_checkpoint(payload, save_dir / cfg.save_name)
            save_checkpoint(payload, save_dir / f"ckpt_iter_{iteration:06d}.pt")
        finally:
            restore_training_rng(rng, device, generator)

    try:
        if restart is None:
            save_snapshot(0)
        for it in range(start_iteration, cfg.total_iterations):
            global_step = it + 1
            should_log = global_step == 1 or global_step % cfg.log_every_updates == 0 or global_step == cfg.total_iterations
            should_save = global_step % cfg.save_every == 0 or global_step == cfg.total_iterations
            critic.train()
            anchors = sample_uniform_states(cfg.minibatch_size, device, dtype=dtype, generator=generator).requires_grad_(True)
            L_pde, pde_stats = pde_loss(model, critic, anchors)
            opt_critic.zero_grad(set_to_none=True)
            L_pde.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            learning_rate_used = opt_critic.param_groups[0]["lr"]
            opt_critic.step()
            critic_scheduler.step()
            completed_iteration = global_step
            if should_log or should_save:
                last_terms = {
                    "pde": float(L_pde.detach().item()),
                    "mean_abs_slope_batch": float(torch.mean(torch.abs(pde_stats["derivative"].detach())).item()),
                    "grad_norm": float(torch.as_tensor(grad_norm).detach().item()),
                    "lr_critic": float(opt_critic.param_groups[0]["lr"]),
                    "lr_critic_used": float(learning_rate_used),
                }
            evaluated = None
            if should_log:
                rng = capture_training_rng(device, generator)
                try:
                    evaluated = evaluation_snapshot(critic, model, device, cfg)
                    _, error_metrics = evaluated
                    row = {"step": float(global_step), **last_terms, **error_metrics}
                    history.append(row)
                    for key, tag in SCALAR_TAGS.items():
                        writer.add_scalar(tag, row[key], global_step)
                    writer.flush()
                    print(f"Iter {global_step}/{cfg.total_iterations} | Linf={error_metrics['linf']:.3e} L2={error_metrics['l2_rms']:.3e} | PDE={last_terms['pde']:.3e}", flush=True)
                finally:
                    restore_training_rng(rng, device, generator)
            if should_save:
                save_snapshot(global_step, evaluated)
    finally:
        rng = capture_training_rng(device, generator)
        try:
            writer.close()
        finally:
            restore_training_rng(rng, device, generator)

    print(f"[SAVE] {save_dir / cfg.save_name}", flush=True)
    print(f"[SAVE] {save_dir / f'ckpt_iter_{completed_iteration:06d}.pt'}", flush=True)
    print(f"[MAIN] TensorBoard log dir: {log_dir}", flush=True)
