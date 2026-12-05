from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from config import Config, make_lr_scheduler, validate_config
from problem import Eikonal1D, sample_uniform_states
from networks import set_requires_grad, Critic, ProximalNet
from method import sample_spd_bank, viscosity_loss, proximal_loss, evaluation_snapshot
from runtime import resolve_device, seed_everything, SCALAR_TAGS, capture_training_rng, restore_training_rng, choose_tensorboard_log_dir, resolve_resume_checkpoint, restart_schedule_config, load_restart_checkpoint, save_checkpoint


########## Training loop ##########

# Alternate proximal and critic updates on each sampled batch.
def train_worker(cfg: Config, log_dir: str | None = None, resume_path: str | None = None) -> None:
    validate_config(cfg)
    resume_path = resolve_resume_checkpoint(cfg, resume_path)
    restart = load_restart_checkpoint(resume_path, cfg) if resume_path else None
    log_dir = choose_tensorboard_log_dir(cfg, restart, log_dir)
    start_iteration = restart["iteration"] if restart is not None else 0
    if start_iteration >= cfg.total_iterations:
        print(f"[MAIN] Checkpoint already completed {start_iteration} iterations; requested total_iterations={cfg.total_iterations}. No training needed.", flush=True)
        print(f"[MAIN] TensorBoard log dir: {log_dir}", flush=True)
        return

    seed_everything(cfg.seed, cfg.torch_num_threads)
    device = resolve_device(cfg.device)
    model = Eikonal1D(cfg.kappa)
    critic = Critic(cfg.critic_hidden).to(device)
    prox = ProximalNet(cfg.prox_hidden, cfg).to(device)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=cfg.lr_critic, weight_decay=cfg.weight_decay)
    opt_prox = torch.optim.AdamW(prox.parameters(), lr=cfg.lr_prox, weight_decay=cfg.weight_decay)
    schedule_cfg = restart_schedule_config(cfg, restart)
    schedule_horizon = schedule_cfg.total_iterations
    critic_scheduler = make_lr_scheduler(opt_critic, schedule_cfg)
    prox_scheduler = make_lr_scheduler(opt_prox, schedule_cfg)
    if restart is not None:
        critic.load_state_dict(restart["critic_state_dict"], strict=True)
        prox.load_state_dict(restart["prox_state_dict"], strict=True)
        opt_critic.load_state_dict(restart["opt_critic_state_dict"])
        opt_prox.load_state_dict(restart["opt_prox_state_dict"])
        critic_scheduler.load_state_dict(restart["critic_scheduler_state_dict"])
        prox_scheduler.load_state_dict(restart["prox_scheduler_state_dict"])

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
    training_rng = restart["rng"] if restart else capture_training_rng(device)
    writer = SummaryWriter(log_dir=log_dir, purge_step=start_iteration + 1 if restart else None, max_queue=1, flush_secs=1)
    writer.flush()
    restore_training_rng(training_rng, device)
    completed_iteration = start_iteration

    # Save evaluation arrays and complete restart state without advancing the RNG.
    def save_snapshot(iteration: int, evaluated=None) -> None:
        rng = capture_training_rng(device)
        try:
            if evaluated is None:
                evaluated = evaluation_snapshot(critic, model, device, cfg)
            profile, error_metrics = evaluated
            payload = {
                "device": str(device),
                "iteration": iteration,
                "global_step": iteration,
                "critic_state_dict": critic.state_dict(),
                "prox_state_dict": prox.state_dict(),
                "opt_critic_state_dict": opt_critic.state_dict(),
                "opt_prox_state_dict": opt_prox.state_dict(),
                "critic_scheduler_state_dict": critic_scheduler.state_dict(),
                "prox_scheduler_state_dict": prox_scheduler.state_dict(),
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
            ckpt_path = save_dir / cfg.save_name
            stamped = save_dir / f"ckpt_iter_{iteration:06d}.pt"
            save_checkpoint(payload, ckpt_path)
            save_checkpoint(payload, stamped)
        finally:
            restore_training_rng(rng, device)

    try:
        # Create a usable checkpoint immediately, before the first training update.
        if restart is None:
            save_snapshot(0)
        for it in range(start_iteration, cfg.total_iterations):
            global_step = it + 1 # Eikonal TensorBoard axis: completed outer updates.
            anchors = sample_uniform_states(cfg.minibatch_size, device)
            M_bank = sample_spd_bank(cfg.num_M_mats, cfg.alpha_min_start, cfg.alpha_max_start, device, dtype=anchors.dtype)

            # Proximal updates on the same anchors and curvature bank.
            set_requires_grad(critic, False)
            set_requires_grad(prox, True)
            for _ in range(cfg.prox_adv_steps):
                L_prox, prox_stats = proximal_loss(cfg, model, critic, prox, anchors, M_bank)
                opt_prox.zero_grad(set_to_none=True)
                L_prox.backward()
                torch.nn.utils.clip_grad_norm_(prox.parameters(), cfg.max_grad_norm)
                opt_prox.step()

            # Critic update with detached contacts.
            set_requires_grad(critic, True)
            set_requires_grad(prox, False)
            L_visc, visc_stats = viscosity_loss(model, critic, prox, anchors, M_bank)
            critic_loss = cfg.lambda_visc * L_visc
            opt_critic.zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            opt_critic.step()
            critic_scheduler.step()
            prox_scheduler.step()
            set_requires_grad(prox, True)
            completed_iteration = global_step

            should_log = (global_step == 1 or global_step % cfg.log_every_updates == 0 or global_step == cfg.total_iterations)
            should_save = global_step % cfg.save_every == 0 or global_step == cfg.total_iterations
            if should_log or should_save:
                last_terms = {
                    "viscosity": float(L_visc.detach().item()),
                    "lr_critic": float(opt_critic.param_groups[0]["lr"]),
                    "lr_prox": float(opt_prox.param_groups[0]["lr"]),
                    "prox_adversary_raw": float(prox_stats["prox/adv_term_raw"].detach().item()),
                    "env_raw": float(prox_stats["prox/L_env_raw"].detach().item()),
                    "prox_opt_raw": float(prox_stats["prox/L_prox_opt_raw"].detach().item()),
                    "mean_gsuper_max": float(visc_stats["visc/mean_gsuper_max"].item()),
                    "mean_gsub_max": float(visc_stats["visc/mean_gsub_max"].item()),
                    "mean_gsuper_mean_over_M": float(visc_stats["visc/mean_gsuper_mean"].item()),
                    "mean_gsub_mean_over_M": float(visc_stats["visc/mean_gsub_mean"].item()),
                }
            evaluated = None
            if should_log:
                evaluated = evaluation_snapshot(critic, model, device, cfg)
                _, error_metrics = evaluated
                row = {"step": float(global_step), **last_terms, **error_metrics}
                history.append(row)
                for key, tag in SCALAR_TAGS.items():
                    writer.add_scalar(tag, row[key], global_step)
                writer.flush()
                print(f"Iter {global_step}/{cfg.total_iterations} | Linf={error_metrics['linf']:.3e} L2={error_metrics['l2_rms']:.3e} | Visc={last_terms['viscosity']:.3e} ProxOpt={last_terms['prox_opt_raw']:.3e}", flush=True)
            # All saves, including the final one, happen inside the training loop.
            if should_save:
                save_snapshot(global_step, evaluated)
    finally:
        writer.close()

    print(f"[SAVE] {save_dir / cfg.save_name}", flush=True)
    print(f"[SAVE] {save_dir / f'ckpt_iter_{completed_iteration:06d}.pt'}", flush=True)
    print(f"[MAIN] TensorBoard log dir: {log_dir}", flush=True)
