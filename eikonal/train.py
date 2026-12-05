from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from config import Config, make_lr_scheduler, validate_config
from problem import Eikonal1D, sample_uniform_states
from networks import set_requires_grad, Critic, ProximalNet
from method import sample_spd_bank, viscosity_loss, proximal_loss, evaluation_snapshot
from runtime import seed_everything, ddp_setup, ddp_cleanup, broadcast_module, average_gradients, reduce_mean_stack, SCALAR_TAGS, capture_training_rng, restore_training_rng, restart_schedule_config, load_restart_checkpoint, save_checkpoint


########## Training loop ##########

# Alternate proximal and critic updates on each sampled batch.
def train_worker(rank: int, world_size: int, cfg: Config, master_port: int | None, log_dir: str, resume_path: str | None) -> None:
    validate_config(cfg)
    if cfg.minibatch_size % world_size != 0:
        raise ValueError("minibatch_size is global and must be divisible by world_size")
    device = ddp_setup(rank, world_size, master_port, cfg)
    writer = None
    try:
        restart = load_restart_checkpoint(resume_path, cfg, world_size) if resume_path else None
        start_iteration = restart["iteration"] if restart else 0
        seed_everything(cfg.seed, cfg.torch_num_threads)
        model = Eikonal1D(cfg.kappa)
        critic = Critic(cfg.critic_hidden).to(device)
        prox = ProximalNet(cfg.prox_hidden, cfg).to(device)
        broadcast_module(critic, world_size)
        broadcast_module(prox, world_size)

        # Initialize identical networks, then use a separate sampling stream per rank.
        if world_size > 1:
            seed_everything(cfg.seed + rank, cfg.torch_num_threads)

        opt_critic = torch.optim.AdamW(critic.parameters(), lr=cfg.lr_critic, weight_decay=cfg.weight_decay)
        opt_prox = torch.optim.AdamW(prox.parameters(), lr=cfg.lr_prox, weight_decay=cfg.weight_decay)
        schedule_cfg = restart_schedule_config(cfg, restart)
        critic_scheduler = make_lr_scheduler(opt_critic, schedule_cfg)
        prox_scheduler = make_lr_scheduler(opt_prox, schedule_cfg)
        if restart is not None:
            critic.load_state_dict(restart["critic_state_dict"], strict=True)
            prox.load_state_dict(restart["prox_state_dict"], strict=True)
            opt_critic.load_state_dict(restart["opt_critic_state_dict"])
            opt_prox.load_state_dict(restart["opt_prox_state_dict"])
            critic_scheduler.load_state_dict(restart["critic_scheduler_state_dict"])
            prox_scheduler.load_state_dict(restart["prox_scheduler_state_dict"])

        history = list(restart["history"]) if restart and rank == 0 else []
        last_terms = {}
        save_dir = Path(cfg.save_dir).expanduser().resolve()
        local_mb = cfg.minibatch_size // world_size
        training_rng = (restart["rank_states"][rank]["rng"] if restart else capture_training_rng(device))
        if rank == 0:
            save_dir.mkdir(parents=True, exist_ok=True)
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            writer = SummaryWriter(log_dir=log_dir, purge_step=start_iteration + 1 if restart else None, max_queue=1, flush_secs=1)
            writer.flush()
            print(f"[MAIN] device={device}, world_size={world_size}, iterations={cfg.total_iterations}, seed={cfg.seed}, global_batch={cfg.minibatch_size}, local_batch={local_mb}", flush=True)
            if restart:
                print(f"[MAIN] Resuming iteration {start_iteration + 1}", flush=True)
                if schedule_cfg.total_iterations != cfg.total_iterations:
                    print(f"[MAIN] Keeping the original schedule horizon of {schedule_cfg.total_iterations} iterations.", flush=True)
        # Logging and restart setup must not advance any training stream.
        restore_training_rng(training_rng, device)
        completed_iteration = start_iteration

        def save_snapshot(iteration: int, evaluated=None) -> None:
            # All ranks enter together; only rank zero writes the shared files.
            rng = capture_training_rng(device)
            try:
                rank_state = {"rank": rank, "rng": rng}
                rank_states = [None] * world_size
                if world_size > 1:
                    dist.all_gather_object(rank_states, rank_state)
                else:
                    rank_states[0] = rank_state
                if rank == 0:
                    if evaluated is None:
                        evaluated = evaluation_snapshot(critic, model, device, cfg)
                    profile, error_metrics = evaluated
                    payload = {
                        "device": str(device),
                        "world_size": world_size,
                        "iteration": iteration,
                        "global_step": iteration,
                        "critic_state_dict": critic.state_dict(),
                        "prox_state_dict": prox.state_dict(),
                        "opt_critic_state_dict": opt_critic.state_dict(),
                        "opt_prox_state_dict": opt_prox.state_dict(),
                        "critic_scheduler_state_dict": critic_scheduler.state_dict(),
                        "prox_scheduler_state_dict": prox_scheduler.state_dict(),
                        "config": asdict(cfg),
                        "schedule_total_iterations": schedule_cfg.total_iterations,
                        "rank_states": rank_states,
                        "log_dir": log_dir,
                        "history": history,
                        "last_training_terms": last_terms,
                        "evaluation": profile,
                        "final_metrics": error_metrics,
                    }
                    writer.flush()
                    save_checkpoint(payload, save_dir / cfg.save_name)
                    save_checkpoint(payload, save_dir / f"ckpt_iter_{iteration:06d}.pt")
                if world_size > 1:
                    dist.barrier()
            finally:
                restore_training_rng(rng, device)

        if restart is None:
            save_snapshot(0)
        for it in range(start_iteration, cfg.total_iterations):
            global_step = it + 1
            # Draw anchors and then curvatures on every rank. Banks on nonzero
            # ranks are overwritten by broadcast, but their draws advance RNG.
            anchors = sample_uniform_states(local_mb, device)
            M_bank = sample_spd_bank(cfg.num_M_mats, cfg.alpha_min_start, cfg.alpha_max_start, device, dtype=anchors.dtype)
            if world_size > 1:
                dist.broadcast(M_bank, src=0)

            set_requires_grad(critic, False)
            set_requires_grad(prox, True)
            for _ in range(cfg.prox_adv_steps):
                L_prox, prox_stats = proximal_loss(cfg, model, critic, prox, anchors, M_bank)
                opt_prox.zero_grad(set_to_none=True)
                L_prox.backward()
                average_gradients(prox, world_size)
                torch.nn.utils.clip_grad_norm_(prox.parameters(), cfg.max_grad_norm)
                opt_prox.step()

            set_requires_grad(critic, True)
            set_requires_grad(prox, False)
            L_visc, visc_stats = viscosity_loss(model, critic, prox, anchors, M_bank)
            critic_loss = cfg.lambda_visc * L_visc
            opt_critic.zero_grad(set_to_none=True)
            critic_loss.backward()
            average_gradients(critic, world_size)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            opt_critic.step()
            critic_scheduler.step()
            prox_scheduler.step()
            set_requires_grad(prox, True)
            completed_iteration = global_step

            should_log = (global_step == 1 or global_step % cfg.log_every_updates == 0 or global_step == cfg.total_iterations)
            should_save = (global_step % cfg.save_every == 0 or global_step == cfg.total_iterations)
            evaluated = None
            if should_log or should_save:
                local_terms = {
                    "viscosity": L_visc.detach(),
                    "prox_adversary_raw": prox_stats["prox/adv_term_raw"].detach(),
                    "env_raw": prox_stats["prox/L_env_raw"].detach(),
                    "prox_opt_raw": prox_stats["prox/L_prox_opt_raw"].detach(),
                    "mean_gsuper_max": visc_stats["visc/mean_gsuper_max"],
                    "mean_gsub_max": visc_stats["visc/mean_gsub_max"],
                    "mean_gsuper_mean_over_M": visc_stats["visc/mean_gsuper_mean"],
                    "mean_gsub_mean_over_M": visc_stats["visc/mean_gsub_mean"],
                }
                # Equal local batches: this is the global mean for each statistic.
                last_terms = {key: float(reduce_mean_stack(value).item()) for key, value in local_terms.items()}
                last_terms.update({
                    "lr_critic": float(opt_critic.param_groups[0]["lr"]),
                    "lr_prox": float(opt_prox.param_groups[0]["lr"]),
                })
            if should_log and rank == 0:
                evaluated = evaluation_snapshot(critic, model, device, cfg)
                _, error_metrics = evaluated
                row = {"step": float(global_step), **last_terms, **error_metrics}
                history.append(row)
                for key, tag in SCALAR_TAGS.items():
                    writer.add_scalar(tag, row[key], global_step)
                writer.flush()
                print(f"Iter {global_step}/{cfg.total_iterations} | Linf={error_metrics['linf']:.3e} L2={error_metrics['l2_rms']:.3e} | Visc={last_terms['viscosity']:.3e} ProxOpt={last_terms['prox_opt_raw']:.3e}", flush=True)
            if should_save:
                save_snapshot(global_step, evaluated)

        if world_size > 1:
            dist.barrier()
        if rank == 0:
            print(f"[SAVE] {save_dir / cfg.save_name}", flush=True)
            print(f"[SAVE] {save_dir / f'ckpt_iter_{completed_iteration:06d}.pt'}", flush=True)
            print(f"[MAIN] TensorBoard log dir: {log_dir}", flush=True)
    finally:
        if writer is not None:
            writer.close()
        ddp_cleanup()
