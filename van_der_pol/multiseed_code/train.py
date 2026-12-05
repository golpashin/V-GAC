import os
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from config import Config, critic_learning_rate, alpha_range_schedule, actor_noise_scale_schedule, entropy_coefficient_schedule
from problem import VanDerPolModelGPU
from networks import set_requires_grad, SquashedGaussianPolicy, Critic, ProximalNet
from method import sample_spd_bank, mix_anchors, interior_gap_statistics, interior_gap_means, boundary_penalty, exit_state_penalty, viscosity_loss, proximal_loss, jet_alignment_loss
from runtime import ddp_setup, ddp_cleanup, compute_equal_worker_allocation, reduce_mean_stack, FusedGradAverager, start_rollout_workers, stop_rollout_workers, capture_training_rng, restore_training_rng, restart_schedule_config, load_restart_checkpoint, save_checkpoint, SeedMeanWriter


########## Training loop ##########

# Normalize using sums and counts across this seed's ranks.
def distributed_normalize_advantages(adv: torch.Tensor, group, eps: float = 1e-8) -> torch.Tensor:
    local_sum = adv.sum()
    local_sq_sum = (adv * adv).sum()
    local_count = torch.tensor(float(adv.numel()), device=adv.device, dtype=adv.dtype)

    if dist.is_available() and dist.is_initialized():
        stats = torch.stack([local_sum, local_sq_sum, local_count])
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=group)
        total_sum, total_sq_sum, total_count = stats[0], stats[1], stats[2]
    else:
        total_sum, total_sq_sum, total_count = local_sum, local_sq_sum, local_count

    total_count = torch.clamp(total_count, min=1.0)
    mean = total_sum / total_count
    var = total_sq_sum / total_count - mean * mean
    var = torch.clamp(var, min=0.0)
    return (adv - mean) / torch.sqrt(var + eps)


# Cost returns and reward advantages with per-step discounts
def compute_gae_returns_and_advantages(cfg: Config, rewards: torch.Tensor, dones: torch.Tensor, values: torch.Tensor, last_values: torch.Tensor, gammas: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    E, T = rewards.shape
    lam = cfg.gae_lambda

    costs = -rewards
    advantages_cost = torch.zeros_like(costs)
    gae = torch.zeros(E, device=costs.device)

    next_value = last_values
    for t in reversed(range(T)):
        gamma_t = gammas[:, t]
        mask = 1.0 - dones[:, t]
        delta = costs[:, t] + gamma_t * next_value * mask - values[:, t]
        gae = delta + gamma_t * lam * mask * gae
        advantages_cost[:, t] = gae
        next_value = values[:, t]

    returns_cost = advantages_cost + values
    advantages_reward = -advantages_cost
    return returns_cost, advantages_reward


# Collect rollouts and alternate proximal, critic, and actor updates
def train_worker(global_rank: int, total_gpus: int, configs: list[Config], init_method: str, log_dirs: list[str], resume_paths: list[str | None], mean_dir: str):
    torch.set_num_threads(1)
    world_size = total_gpus // len(configs)
    seed_index, rank = divmod(global_rank, world_size)
    cfg = configs[seed_index]
    log_dir = os.path.abspath(os.path.expanduser(log_dirs[seed_index]))
    resume_path = resume_paths[seed_index]

    torch.cuda.set_device(global_rank)
    device = torch.device(f"cuda:{global_rank}")
    seed_group, leaders_group = ddp_setup(global_rank, total_gpus, world_size, init_method)
    bank_groups = cfg.curvature_bank_groups // world_size

    # Allow TF32 matrix operations.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    # Output directories.
    if rank == 0:
        os.makedirs(log_dir, exist_ok=True)
    os.makedirs(cfg.save_dir, exist_ok=True)

    # Use the same model initialization across this seed's ranks.
    torch.manual_seed(cfg.seed)

    model = VanDerPolModelGPU(cfg)

    # Average actor gradients with one fused allreduce.
    actor = SquashedGaussianPolicy(cfg, hidden_dims=cfg.actor_hidden).to(device)
    actor_grad_averager = FusedGradAverager(list(actor.parameters()), world_size, device, seed_group)

    # Synchronize the critic and proximal network through DDP.
    critic = Critic(cfg, cfg.critic_hidden).to(device)
    prox = ProximalNet(cfg.state_dim, cfg.prox_hidden, cfg).to(device)

    ddp_critic = DDP(critic, device_ids=[global_rank], output_device=global_rank, process_group=seed_group, find_unused_parameters=False, broadcast_buffers=True)
    ddp_prox = DDP(prox, device_ids=[global_rank], output_device=global_rank, process_group=seed_group, find_unused_parameters=False, broadcast_buffers=False)

    # Use a separate random stream on each rank after initialization.
    torch.manual_seed(cfg.seed + 12345 * rank)

    opt_actor = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor)
    opt_critic = torch.optim.Adam(ddp_critic.parameters(), lr=cfg.lr_critic, weight_decay=cfg.weight_decay)
    opt_prox = torch.optim.Adam(ddp_prox.parameters(), lr=cfg.lr_prox)

    restart = load_restart_checkpoint(resume_path, cfg, world_size) if resume_path else None
    schedule_cfg = restart_schedule_config(cfg, restart)
    if restart is not None:
        actor.load_state_dict(restart["actor_state_dict"], strict=True)
        actor.set_noise_scale(restart["actor_noise_scale"])
        ddp_critic.module.load_state_dict(restart["critic_state_dict"], strict=True)
        ddp_prox.module.load_state_dict(restart["prox_state_dict"], strict=True)
        opt_actor.load_state_dict(restart["opt_actor_state_dict"])
        opt_critic.load_state_dict(restart["opt_critic_state_dict"])
        opt_prox.load_state_dict(restart["opt_prox_state_dict"])

    # Distribute the fixed worker count across this seed's ranks
    workers_per_rank, total_used = compute_equal_worker_allocation(cfg.num_rollout_workers, world_size)
    if workers_per_rank <= 0:
        raise RuntimeError(f"num_rollout_workers={cfg.num_rollout_workers} too small for world_size={world_size}. Increase num_rollout_workers or reduce --gpus.")
    if rank == 0 and total_used != cfg.num_rollout_workers:
        print(f"[rank0] num_rollout_workers={cfg.num_rollout_workers} not divisible by {world_size}; using {total_used} total (= {workers_per_rank} per rank).", flush=True)

    start_gid = rank * workers_per_rank
    global_worker_ids = list(range(start_gid, start_gid + workers_per_rank))
    conns, procs = start_rollout_workers(cfg, global_worker_ids, cfg.rollout_processes_per_seed // world_size)

    start_iteration = restart["iteration"] if restart is not None else 0
    global_step = restart["global_step"] if restart is not None else 0
    env_steps_total = restart["env_steps_total"] if restart is not None else 0
    update_counter = restart["update_counter"] if restart is not None else 0
    episode_counts = restart["episode_counts"].copy() if restart is not None else {"total": 0, "exit_domain": 0, "hit_target": 0}
    if restart is not None:
        rank_state = restart["rank_states"][rank]
        per_process = workers_per_rank // len(conns)
        for i, conn in enumerate(conns):
            conn.send({"cmd": "set_state", "states": rank_state["workers"][i * per_process:(i + 1) * per_process]})
        for conn in conns:
            conn.recv()
        restore_training_rng(rank_state["rng"], device)

    writer = SeedMeanWriter(log_dir, mean_dir, leaders_group, len(configs), device, env_step=env_steps_total if restart else None, update_step=global_step if restart else None) if rank == 0 else None

    def save_snapshot(iteration: int):
        # Gather state across this seed's ranks. Its leader writes the complete checkpoint.
        if writer is not None:
            writer.checkpoint(env_steps_total, global_step)
        for conn in conns:
            conn.send({"cmd": "get_state"})
        local_state = {"rng": capture_training_rng(device), "workers": [state for conn in conns for state in conn.recv()]}
        rank_states = [None] * world_size
        dist.all_gather_object(rank_states, local_state, group=seed_group)
        if rank != 0:
            return
        payload = {
            "iteration": iteration,
            "global_step": global_step,
            "env_steps_total": env_steps_total,
            "episode_counts": episode_counts.copy(),
            "update_counter": update_counter,
            "world_size": world_size,
            "rank_states": rank_states,
            "actor_state_dict": actor.state_dict(),
            "actor_noise_scale": actor.noise_scale,
            "critic_state_dict": ddp_critic.module.state_dict(),
            "prox_state_dict": ddp_prox.module.state_dict(),
            "opt_actor_state_dict": opt_actor.state_dict(),
            "opt_critic_state_dict": opt_critic.state_dict(),
            "opt_prox_state_dict": opt_prox.state_dict(),
            "config": cfg.__dict__,
            "schedule_total_iterations": schedule_cfg.total_iterations,
            "log_dir": log_dir,
        }
        ckpt_path = os.path.join(cfg.save_dir, cfg.save_name)
        stamped = os.path.join(cfg.save_dir, f"ckpt_iter_{iteration:06d}.pt")
        save_checkpoint(payload, stamped)
        save_checkpoint(payload, ckpt_path)

    try:
        for it in range(start_iteration, cfg.total_iterations):
            actor.set_noise_scale(actor_noise_scale_schedule(schedule_cfg, it))
            current_entropy_coef = entropy_coefficient_schedule(schedule_cfg, it)
            current_lr = critic_learning_rate(schedule_cfg, it)
            for pg in opt_critic.param_groups:
                pg["lr"] = current_lr

            alpha_min, alpha_max = alpha_range_schedule(schedule_cfg, it)

            # Rollouts
            actor_sd_cpu = {k: v.detach().cpu().numpy() for k, v in actor.state_dict().items()}
            for c in conns:
                c.send({"cmd": "rollout", "actor_state_dict": actor_sd_cpu, "actor_noise_scale": actor.noise_scale, "steps": cfg.steps_per_worker})
            worker_rollouts = [r for c in conns for r in c.recv()]

            E_local = workers_per_rank
            T = cfg.steps_per_worker
            d = cfg.state_dim
            m = cfg.action_dim

            env_steps_total += E_local * T * world_size

            # Aggregate episode metrics across this seed's ranks.
            ep_total_local = 0
            ep_exit_local = 0
            ep_hit_target_local = 0
            int_cost_sum_local = 0.0
            term_norm_sum_local = 0.0
            term_norm_min_local = 1.0e9
            term_norm_max_local = -1.0e9

            for r in worker_rollouts:
                codes = r["episode_done_codes"]
                norms = r["episode_terminal_norms"]

                ep_total_local += int(codes.size)
                ep_exit_local += int((codes == 2).sum())
                ep_hit_target_local += int((codes == 1).sum())

                # Integrated cost over every step in the rollout window
                int_cost_sum_local += float(r["window_int_cost_sum"])

                term_norm_sum_local += float(norms.sum())
                if norms.size > 0:
                    term_norm_min_local = min(term_norm_min_local, float(norms.min()))
                    term_norm_max_local = max(term_norm_max_local, float(norms.max()))

            env_stats = torch.tensor([float(ep_total_local), float(ep_exit_local), float(ep_hit_target_local), float(int_cost_sum_local), float(term_norm_sum_local)], device=device, dtype=torch.float32)
            dist.all_reduce(env_stats, op=dist.ReduceOp.SUM, group=seed_group)
            ep_total_g, ep_exit_g, ep_hit_target_g, int_cost_sum_g, term_norm_sum_g = env_stats.tolist()

            # The window counts are already summed across this seed's ranks.
            episode_counts["total"] += int(ep_total_g)
            episode_counts["exit_domain"] += int(ep_exit_g)
            episode_counts["hit_target"] += int(ep_hit_target_g)

            t_min = torch.tensor([float(term_norm_min_local)], device=device, dtype=torch.float32)
            t_max = torch.tensor([float(term_norm_max_local)], device=device, dtype=torch.float32)
            dist.all_reduce(t_min, op=dist.ReduceOp.MIN, group=seed_group)
            dist.all_reduce(t_max, op=dist.ReduceOp.MAX, group=seed_group)
            term_norm_min_g = float(t_min.item())
            term_norm_max_g = float(t_max.item())

            # Log zero until the first completion, then retain cumulative ratios.
            frac_exit = 0.0
            frac_hit_target = 0.0
            avg_int_cost = 0.0
            avg_term_norm = 0.0

            if rank == 0:
                if episode_counts["total"] > 0:
                    frac_exit = episode_counts["exit_domain"] / episode_counts["total"]
                    frac_hit_target = episode_counts["hit_target"] / episode_counts["total"]
                if ep_total_g > 0.0:
                    avg_term_norm = float(term_norm_sum_g / ep_total_g)
                else:
                    term_norm_min_g = 0.0
                    term_norm_max_g = 0.0

                # Average integrated cost per logical environment stream in this window
                denom_windows = float(world_size * E_local)
                avg_int_cost = float(int_cost_sum_g / denom_windows)

                writer.write({
                    "env/fraction_exit_domain": frac_exit,
                    "env/fraction_hit_target": frac_hit_target,
                    "env/avg_integrated_cost": avg_int_cost,
                    "env/terminal_state_norm_mean": avg_term_norm,
                    "env/terminal_state_norm_min": term_norm_min_g,
                    "env/terminal_state_norm_max": term_norm_max_g,
                }, env_steps_total)

            # Build tensors
            states_np = np.stack([r["states"] for r in worker_rollouts], axis=0)
            latent_actions_np = np.stack([r["latent_actions"] for r in worker_rollouts], axis=0)
            logps_np = np.stack([r["logps"] for r in worker_rollouts], axis=0)
            rewards_np = np.stack([r["rewards"] for r in worker_rollouts], axis=0)
            dones_np = np.stack([r["dones"] for r in worker_rollouts], axis=0)
            done_codes_np = np.stack([r["done_codes"] for r in worker_rollouts], axis=0)
            next_states_np = np.stack([r["next_states"] for r in worker_rollouts], axis=0)
            dts_np = np.stack([r["dts"] for r in worker_rollouts], axis=0)
            last_states_np = np.stack([r["last_state"] for r in worker_rollouts], axis=0)

            states = torch.tensor(states_np, device=device, dtype=torch.float32)
            latent_actions = torch.tensor(latent_actions_np, device=device, dtype=torch.float32)
            logps_old = torch.tensor(logps_np, device=device, dtype=torch.float32)
            rewards = torch.tensor(rewards_np, device=device, dtype=torch.float32)
            dones = torch.tensor(dones_np.astype(np.float32), device=device, dtype=torch.float32)
            done_codes = torch.tensor(done_codes_np, device=device, dtype=torch.int32)
            next_states = torch.tensor(next_states_np, device=device, dtype=torch.float32)
            dts = torch.tensor(dts_np, device=device, dtype=torch.float32)
            gammas = torch.exp(-cfg.beta * dts)
            last_states = torch.tensor(last_states_np, device=device, dtype=torch.float32)

            # Values / GAE
            with torch.no_grad():
                flat_states_eval = states.reshape(E_local * T, d)
                values = ddp_critic(flat_states_eval).reshape(E_local, T)
                last_values = ddp_critic(last_states)
                flat_next_states_eval = next_states.reshape(E_local * T, d)
                next_values = ddp_critic(flat_next_states_eval).reshape(E_local, T)

            # Bootstrap time-limit truncations from their terminal states.
            time_up_mask = done_codes == 3
            if bool(time_up_mask.any().item()):
                rewards[time_up_mask] -= gammas[time_up_mask] * next_values[time_up_mask]

            returns_cost, advantages_reward = compute_gae_returns_and_advantages(cfg, rewards, dones, values, last_values, gammas)
            adv = advantages_reward
            if cfg.normalize_advantages:
                adv = distributed_normalize_advantages(adv, seed_group)

            N_local = E_local * T
            flat_states = states.reshape(N_local, d)
            flat_latent_actions = latent_actions.reshape(N_local, m)
            flat_logps_old = logps_old.reshape(N_local)
            flat_done_codes = done_codes.reshape(N_local)
            flat_next_states = next_states.reshape(N_local, d)
            flat_returns_cost = returns_cost.reshape(N_local)
            flat_adv = adv.reshape(N_local)

            # Split the global minibatch across this seed's ranks.
            effective_mb = (cfg.minibatch_size // world_size) * world_size
            local_mb = effective_mb // world_size
            if local_mb <= 0:
                raise RuntimeError(f"minibatch_size={cfg.minibatch_size} too small for world_size={world_size}")
            if rank == 0 and effective_mb != cfg.minibatch_size and it == 0:
                print(f"[rank0] minibatch_size {cfg.minibatch_size} not divisible by {world_size}; using {effective_mb} (local {local_mb})", flush=True)

            effective_N_local = (N_local // local_mb) * local_mb
            if effective_N_local <= 0:
                raise RuntimeError(f"Not enough local samples: N_local={N_local}, local_mb={local_mb}. Increase steps_per_worker or workers_per_rank.")

            # PPO training
            shard_size = N_local // bank_groups
            shard_used = effective_N_local // bank_groups
            shard_mb = local_mb // bank_groups
            for epoch in range(cfg.ppo_epochs):
                # Shuffle each bank's rollout samples separately so all banks contribute equally.
                idx = torch.stack([torch.randperm(shard_used, device=device) + k * shard_size for k in range(bank_groups)])

                for start in range(0, shard_used, shard_mb):
                    mb_idx = idx[:, start:start + shard_mb].reshape(-1)
                    should_log = (cfg.log_every_updates > 0) and ((update_counter + 1) % cfg.log_every_updates == 0)

                    b_states = flat_states[mb_idx]
                    b_latent_actions = flat_latent_actions[mb_idx]
                    b_logp_old = flat_logps_old[mb_idx]
                    b_done_codes = flat_done_codes[mb_idx]
                    b_next_states = flat_next_states[mb_idx]
                    b_returns_cost = flat_returns_cost[mb_idx]
                    b_adv = flat_adv[mb_idx]

                    M_bank = sample_spd_bank(cfg.num_M_mats, cfg.state_dim, alpha_min, alpha_max, device, groups=bank_groups)
                    anchors = mix_anchors(b_states, cfg, device, groups=bank_groups)

                    # Proximal update
                    set_requires_grad(ddp_critic, False)
                    set_requires_grad(actor, False)
                    set_requires_grad(ddp_prox, True)

                    for _ in range(cfg.prox_adv_steps):
                        L_prox, prox_stats = proximal_loss(cfg, model, actor, ddp_critic, ddp_prox, anchors, M_bank)

                        opt_prox.zero_grad(set_to_none=True)
                        L_prox.backward()

                        torch.nn.utils.clip_grad_norm_(ddp_prox.parameters(), cfg.max_grad_norm)
                        opt_prox.step()

                    set_requires_grad(ddp_critic, True)
                    set_requires_grad(actor, True)

                    # Critic update
                    set_requires_grad(ddp_prox, False)

                    v_pred = ddp_critic(b_states)
                    td_loss = F.mse_loss(v_pred, b_returns_cost)

                    L_visc, visc_stats = viscosity_loss(cfg, model, actor, ddp_critic, ddp_prox, anchors, M_bank, collect_stats=should_log)
                    L_bdy_target = boundary_penalty(cfg, ddp_critic, batch_size=b_states.size(0), device=device)
                    L_exit = exit_state_penalty(ddp_critic, b_next_states, b_done_codes, groups=bank_groups)
                    L_bdy = L_bdy_target + L_exit

                    critic_loss = cfg.value_coef * td_loss + cfg.lambda_visc * L_visc + cfg.lambda_bdy * L_bdy

                    opt_critic.zero_grad(set_to_none=True)
                    critic_loss.backward()

                    torch.nn.utils.clip_grad_norm_(ddp_critic.parameters(), cfg.max_grad_norm)
                    opt_critic.step()

                    set_requires_grad(ddp_prox, True)

                    # Actor update with fused gradient reduction
                    new_logp = actor.log_prob(b_states, b_latent_actions)
                    # Retain the entropy diagnostic even when its loss weight is zero.
                    with torch.set_grad_enabled(current_entropy_coef > 0.0):
                        entropy = actor.entropy(b_states)

                    log_ratio = new_logp - b_logp_old
                    ratio = torch.exp(log_ratio)

                    surr1 = ratio * b_adv
                    surr2 = torch.clamp(ratio, 1.0 - cfg.ppo_clip_eps, 1.0 + cfg.ppo_clip_eps) * b_adv
                    policy_loss = -torch.min(surr1, surr2).mean()

                    if should_log:
                        approx_kl = (b_logp_old - new_logp).mean()
                        clipfrac = ((ratio > (1.0 + cfg.ppo_clip_eps)) | (ratio < (1.0 - cfg.ppo_clip_eps))).float().mean()

                    L_jet = jet_alignment_loss(cfg, model, actor, ddp_prox, anchors, M_bank)
                    entropy_bonus = current_entropy_coef * entropy if current_entropy_coef > 0.0 else 0.0
                    actor_loss = policy_loss - entropy_bonus + cfg.lambda_jet * L_jet

                    opt_actor.zero_grad(set_to_none=True)
                    actor_loss.backward()

                    actor_grad_averager.allreduce_mean_()

                    torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                    opt_actor.step()

                    # Log only the selected metrics, using one packed reduction.
                    update_counter += 1
                    global_step += effective_mb
                    if should_log:
                        metrics = {
                            "loss_components/raw/critic_td": td_loss.detach(),
                            "loss_components/raw/critic_visc": L_visc.detach(),
                            "loss_components/raw/critic_bdy": L_bdy.detach(),
                            "loss_components/raw/actor_policy": policy_loss.detach(),
                            "loss_components/raw/actor_jet": L_jet.detach(),
                            "loss_components/raw/prox_adv_term": prox_stats["prox/adv_term_raw"],
                            "loss_components/raw/prox_env": prox_stats["prox/L_env_raw"],
                            "loss_components/raw/prox_opt": prox_stats["prox/L_prox_opt_raw"],
                            "stats/entropy": entropy.detach(),
                            "stats/approx_kl": approx_kl.detach(),
                            "stats/clipfrac": clipfrac.detach(),
                            "diagnostics/pde/viscosity/mean_gsuper_max": visc_stats["visc/mean_gsuper_max"],
                            "diagnostics/pde/viscosity/mean_gsub_max": visc_stats["visc/mean_gsub_max"],
                            "diagnostics/pde/viscosity/mean_gsuper_mean_over_M": visc_stats["visc/mean_gsuper_mean"],
                            "diagnostics/pde/viscosity/mean_gsub_mean_over_M": visc_stats["visc/mean_gsub_mean"],
                        }
                        gap_packet = interior_gap_statistics(cfg, model, actor, ddp_critic, ddp_prox, anchors, M_bank)
                        totals = {
                            "loss_totals/critic": critic_loss.detach(),
                            "loss_totals/prox": L_prox.detach(),
                            "loss_totals/actor": actor_loss.detach(),
                        }
                        n_metrics = len(metrics)
                        reduced = reduce_mean_stack(torch.cat((torch.stack(list(metrics.values())), gap_packet, torch.stack(list(totals.values())))), seed_group)

                        if rank == 0:
                            out = dict(zip(metrics, reduced[:n_metrics].tolist()))
                            out.update(interior_gap_means(reduced[n_metrics:n_metrics + gap_packet.numel()]))
                            out.update(zip(totals, reduced[n_metrics + gap_packet.numel():].tolist()))
                            writer.write(out, global_step)

            if cfg.decay_actor_noise and it + 1 == cfg.total_iterations:
                actor.set_noise_scale(0.0)

            if rank == 0 and (cfg.print_every_iterations > 0) and (it % cfg.print_every_iterations == 0):
                print(f"[seed {cfg.seed}] Iter {it+1}/{cfg.total_iterations} | env_steps={env_steps_total} | frac_exit={frac_exit:.3f} frac_hit_target={frac_hit_target:.3f} avg_int_cost={avg_int_cost:.4f} avg_term_norm={avg_term_norm:.6f}", flush=True)
                writer.flush()

            if (it + 1) % cfg.save_every == 0:
                save_snapshot(it + 1)

        if cfg.total_iterations % cfg.save_every != 0:
            save_snapshot(cfg.total_iterations)
        if rank == 0:
            print(f"[SAVE seed {cfg.seed}] {os.path.join(cfg.save_dir, cfg.save_name)}", flush=True)
            print(f"[SAVE seed {cfg.seed}] {os.path.join(cfg.save_dir, f'ckpt_iter_{cfg.total_iterations:06d}.pt')}", flush=True)
            print(f"[MAIN] TensorBoard log dir: {log_dir}", flush=True)

    finally:
        if writer is not None:
            writer.close()
        stop_rollout_workers(conns, procs)
        ddp_cleanup()
