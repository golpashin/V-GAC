import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from problem import clamp_to_box, sanitize_onpolicy_states, VanDerPolModelGPU, sample_uniform_states, boundary_contact_mask, optimal_control_closed_form_vanderpol
from networks import SquashedGaussianPolicy


########## V-GAC method ##########

def sample_spd_bank(K: int, d: int, alpha_min: float, alpha_max: float, device: torch.device, groups: int = 1) -> torch.Tensor:
    log_min = math.log10(alpha_min)
    log_max = math.log10(alpha_max)

    loga = torch.empty(groups * K, d, device=device).uniform_(log_min, log_max)
    alpha = 10.0 ** loga
    D = torch.diag_embed(alpha)

    A = torch.randn(groups * K, d, d, device=device)
    Q, R = torch.linalg.qr(A)
    diagR = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    Q = Q * diagR.unsqueeze(-2)

    M = Q.transpose(-2, -1) @ D @ Q
    return M if groups == 1 else M.reshape(groups, K, d, d)


def mix_anchors(onpol_states: torch.Tensor, cfg: Config, device: torch.device, groups: int = 1) -> torch.Tensor:
    x_on = sanitize_onpolicy_states(onpol_states, cfg, device)
    # Each curvature bank receives its own rollout and coverage anchors.
    B = x_on.shape[0] // groups
    n_cover = int(cfg.rho_cover * B)
    if n_cover <= 0:
        return x_on
    n_on = B - n_cover

    on = torch.stack([x[torch.randperm(B, device=device)[:n_on]] for x in x_on.reshape(groups, B, cfg.state_dim)])
    cover = sample_uniform_states(groups * n_cover, cfg, device).reshape(groups, n_cover, cfg.state_dim)
    return torch.cat([on, cover], dim=1).reshape(-1, cfg.state_dim)


# Build both contact families and their envelope jets.
def compute_contacts_and_jets(prox: nn.Module, xs: torch.Tensor, M_bank: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = xs.device
    B, d = xs.shape
    K = M_bank.shape[-3]
    N = B * K

    x_rep = xs[:, None, :].expand(B, K, d).reshape(N, d)
    banks = M_bank.reshape(-1, K, d, d)
    M_rep = banks[:, None].expand(-1, B // banks.size(0), K, d, d).reshape(N, d, d)

    b_minus = -torch.ones(N, 1, device=device)
    b_plus = torch.ones(N, 1, device=device)

    # Evaluate both contact families in one forward pass.
    x2 = torch.cat([x_rep, x_rep], dim=0)
    M2 = torch.cat([M_rep, M_rep], dim=0)
    b2 = torch.cat([b_minus, b_plus], dim=0)
    z2 = prox(x2, M2, b2)
    z_minus = z2[:N]
    z_plus = z2[N:]

    diff_minus = (x_rep - z_minus).unsqueeze(-1)
    diff_plus = (x_rep - z_plus).unsqueeze(-1)

    p_minus = torch.bmm(M_rep, diff_minus).squeeze(-1)
    p_plus = -torch.bmm(M_rep, diff_plus).squeeze(-1)

    return x_rep, z_minus, z_plus, p_minus, p_plus


# Policy-conditioned Hamiltonian
def policy_conditioned_hamiltonian(model: VanDerPolModelGPU, beta: float, V: torch.Tensor, p: torch.Tensor, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    ell = model.running_cost(z, u)
    f = model.drift(z, u)
    pf = torch.sum(p * f, dim=-1)
    return beta * V - (ell + pf)


# Evaluate ell(z,u) + p.f(z,u) for a given control.
def hjb_inner_term(model: VanDerPolModelGPU, z: torch.Tensor, u: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    ell = model.running_cost(z, u)
    f = model.drift(z, u)
    pf = torch.sum(p * f, dim=-1)
    return ell + pf


# Collect sums and counts for the four interior gap means.
# Worst-M is selected by the signed true-HJB residual over interior contacts.
# The last entry is the effective Gaussian standard deviation before tanh.
@torch.no_grad()
def interior_gap_statistics(cfg: Config, model: VanDerPolModelGPU, actor: SquashedGaussianPolicy, critic: nn.Module, prox: nn.Module, anchors: torch.Tensor, M_bank: torch.Tensor) -> torch.Tensor:
    B, K = anchors.shape[0], M_bank.shape[-3]
    _, z_minus, z_plus, p_minus, p_plus = compute_contacts_and_jets(prox, anchors, M_bank)
    V_both = critic(torch.cat([z_minus, z_plus], dim=0))
    N = z_minus.shape[0]
    packets = []
    for z, p, V, sign in ((z_minus, p_minus, V_both[:N], -1.0), (z_plus, p_plus, V_both[N:], 1.0)):
        u_pi = actor.deterministic_action(z)
        u_opt = optimal_control_closed_form_vanderpol(cfg, p)
        inner_pi = hjb_inner_term(model, z, u_pi, p)
        inner_opt = hjb_inner_term(model, z, u_opt, p)
        gaps = (inner_pi - inner_opt).reshape(B, K)
        valid = (~boundary_contact_mask(z, cfg)).reshape(B, K)
        scores = (sign * (cfg.beta * V - inner_opt)).reshape(B, K)
        idx = scores.masked_fill(~valid, -torch.inf).argmax(dim=1)
        has_interior = valid.any(dim=1)
        selected = gaps.gather(1, idx[:, None]).squeeze(1)
        packets.extend((gaps.masked_fill(~valid, 0.0).sum(), valid.float().sum(), selected.masked_fill(~has_interior, 0.0).sum(), has_interior.float().sum()))
    packets.append(actor.effective_std().mean())
    return torch.stack(packets)


# Form conditional means after reduction; empty groups give NaN.
def interior_gap_means(packet: torch.Tensor) -> Dict[str, float]:
    values = packet.tolist()
    out = {}
    for i, side in enumerate(("minus", "plus")):
        gap_sum, count, worst_sum, worst_count = values[4 * i:4 * i + 4]
        out[f"gap_interior/mean_gap_{side}"] = gap_sum / count if count > 0 else float("nan")
        out[f"gap_interior/mean_gap_{side}_worst"] = worst_sum / worst_count if worst_count > 0 else float("nan")
    out["policy/effective_std_mean"] = values[-1]
    return out


# Target-value penalty; the caller applies lambda_bdy.
def boundary_penalty(cfg: Config, critic: nn.Module, batch_size: int, device: torch.device) -> torch.Tensor:
    d = cfg.state_dim
    dirs = torch.randn(batch_size, d, device=device)
    dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-8)
    u = torch.rand(batch_size, 1, device=device)
    r = cfg.target_radius * u.pow(1.0 / d)
    x_tgt = r * dirs
    V_tgt = critic(x_tgt)
    return (V_tgt ** 2).mean()


# Penalize the transformed value at observed outer exits.
def exit_state_penalty(critic: nn.Module, next_states: torch.Tensor, done_codes: torch.Tensor, groups: int = 1) -> torch.Tensor:
    V_next = critic(next_states).reshape(groups, -1)
    mask = (done_codes == 2).to(dtype=V_next.dtype).reshape(groups, -1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return ((((V_next - 1.0) ** 2) * mask).sum(dim=1) / denom).mean()


# Squared positive worst-M residuals using deterministic actor feedback.
def viscosity_loss(cfg: Config, model: VanDerPolModelGPU, actor: SquashedGaussianPolicy, critic: nn.Module, prox: nn.Module, anchors: torch.Tensor, M_bank: torch.Tensor, *, collect_stats: bool = True) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    B = anchors.shape[0]
    K = M_bank.shape[-3]

    with torch.no_grad():
        _, z_minus, z_plus, p_minus, p_plus = compute_contacts_and_jets(prox, anchors, M_bank)

    V_both = critic(torch.cat([z_minus, z_plus], dim=0))
    N = z_minus.shape[0]
    V_minus = V_both[:N]
    V_plus = V_both[N:]

    with torch.no_grad():
        u_minus = actor.deterministic_action(z_minus)
        u_plus = actor.deterministic_action(z_plus)

    H_super = policy_conditioned_hamiltonian(model, cfg.beta, V_minus, p_minus, z_minus, u_minus)
    H_sub = policy_conditioned_hamiltonian(model, cfg.beta, V_plus, p_plus, z_plus, u_plus)

    boundary_minus = boundary_contact_mask(z_minus, cfg).reshape(B, K)
    boundary_plus = boundary_contact_mask(z_plus, cfg).reshape(B, K)

    # Zero excluded contacts before the worst-M reduction.
    g_super = (-H_super).reshape(B, K).masked_fill(boundary_minus, 0.0)
    g_sub = H_sub.reshape(B, K).masked_fill(boundary_plus, 0.0)

    g_super_max = g_super.max(dim=1).values
    g_sub_max = g_sub.max(dim=1).values

    loss = (F.relu(g_super_max) ** 2 + F.relu(g_sub_max) ** 2).mean()

    stats = {}
    if collect_stats:
        # Keep the full curvature-bank denominator.
        g_super_mean = g_super.mean(dim=1)
        g_sub_mean = g_sub.mean(dim=1)
        stats = {
            "visc/mean_gsuper_max": g_super_max.mean().detach(),
            "visc/mean_gsub_max": g_sub_max.mean().detach(),
            "visc/mean_gsuper_mean": g_super_mean.mean().detach(),
            "visc/mean_gsub_mean": g_sub_mean.mean().detach(),
        }
    return loss, stats


def envelope_energies_from_V(V_minus: torch.Tensor, V_plus: torch.Tensor, x_rep: torch.Tensor, z_minus: torch.Tensor, z_plus: torch.Tensor, p_minus: torch.Tensor, p_plus: torch.Tensor, B: int, K: int) -> Tuple[torch.Tensor, torch.Tensor]:
    diff_minus = (x_rep - z_minus)
    diff_plus = (x_rep - z_plus)

    quad_minus = torch.sum(diff_minus * p_minus, dim=-1)
    quad_plus = torch.sum(diff_plus * (-p_plus), dim=-1)

    E_inf = (V_minus + 0.5 * quad_minus).reshape(B, K)
    E_sup = (V_plus - 0.5 * quad_plus).reshape(B, K)
    return E_inf, E_sup


def L_env_worstcase_aligned(E_inf: torch.Tensor, E_sup: torch.Tensor, g_super: torch.Tensor, g_sub: torch.Tensor) -> torch.Tensor:
    B = g_super.shape[0]
    ar = torch.arange(B, device=g_super.device)
    k_super = g_super.argmax(dim=1)
    k_sub = g_sub.argmax(dim=1)
    E_inf_worst = E_inf[ar, k_super]
    E_sup_worst = E_sup[ar, k_sub]
    return (E_inf_worst - E_sup_worst).mean()


# Projected-gradient residual for the two envelope contacts.
# Inf side: grad_phi = grad_V - p_minus.
# Sup side: grad_minus_phi = p_plus - grad_V.
# Both use G_eta(z) = (z - project(z - eta * grad_phi)) / eta.
def prox_opt_loss_from_V(cfg: Config, V_minus: torch.Tensor, V_plus: torch.Tensor, z_minus: torch.Tensor, z_plus: torch.Tensor, p_minus: torch.Tensor, p_plus: torch.Tensor) -> torch.Tensor:
    grad_minus = torch.autograd.grad(outputs=V_minus.sum(), inputs=z_minus, create_graph=True)[0]
    grad_plus = torch.autograd.grad(outputs=V_plus.sum(), inputs=z_plus, create_graph=True)[0]

    grad_phi_minus = grad_minus - p_minus
    grad_phi_plus = p_plus - grad_plus

    if not bool(cfg.widen_alpha_range):
        alpha_for_eta = float(cfg.alpha_max_start)
    else:
        alpha_for_eta = float(cfg.alpha_max_final)
    eta = 1.0 / (1.0 + alpha_for_eta)

    y_minus = z_minus - eta * grad_phi_minus
    y_plus = z_plus - eta * grad_phi_plus

    R = float(cfg.domain_radius)
    proj_minus = clamp_to_box(y_minus, R)
    proj_plus = clamp_to_box(y_plus, R)

    G_minus = (z_minus - proj_minus) / eta
    G_plus = (z_plus - proj_plus) / eta
    return (torch.sum(G_minus ** 2, dim=-1) + torch.sum(G_plus ** 2, dim=-1)).mean()


# Proximal objective using deterministic actor feedback in the Hamiltonian.
def proximal_loss(cfg: Config, model: VanDerPolModelGPU, actor: SquashedGaussianPolicy, critic: nn.Module, prox: nn.Module, anchors: torch.Tensor, M_bank: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    B = anchors.shape[0]
    K = M_bank.shape[-3]

    x_rep, z_minus, z_plus, p_minus, p_plus = compute_contacts_and_jets(prox, anchors, M_bank)

    V_both = critic(torch.cat([z_minus, z_plus], dim=0))
    N = z_minus.shape[0]
    V_minus = V_both[:N]
    V_plus = V_both[N:]

    u_minus = actor.deterministic_action(z_minus)
    u_plus = actor.deterministic_action(z_plus)

    H_super = policy_conditioned_hamiltonian(model, cfg.beta, V_minus, p_minus, z_minus, u_minus)
    H_sub = policy_conditioned_hamiltonian(model, cfg.beta, V_plus, p_plus, z_plus, u_plus)

    boundary_minus = boundary_contact_mask(z_minus, cfg).reshape(B, K)
    boundary_plus = boundary_contact_mask(z_plus, cfg).reshape(B, K)

    # Zero excluded contacts before the worst-M reduction.
    g_super = (-H_super).reshape(B, K).masked_fill(boundary_minus, 0.0)
    g_sub = H_sub.reshape(B, K).masked_fill(boundary_plus, 0.0)

    g_super_max = g_super.max(dim=1).values
    g_sub_max = g_sub.max(dim=1).values

    adv_term = (g_super_max + g_sub_max).mean()
    L_adv = -(cfg.lambda_adv * adv_term)

    if cfg.lambda_env > 0.0:
        E_inf, E_sup = envelope_energies_from_V(V_minus, V_plus, x_rep, z_minus, z_plus, p_minus, p_plus, B=B, K=K)
        L_env = L_env_worstcase_aligned(E_inf, E_sup, g_super, g_sub)
    else:
        L_env = torch.zeros((), device=anchors.device)

    L_prox_opt = prox_opt_loss_from_V(cfg, V_minus, V_plus, z_minus, z_plus, p_minus, p_plus)

    loss = L_adv + cfg.lambda_env * L_env + cfg.lambda_prox_opt * L_prox_opt
    stats = {
        "prox/adv_term_raw": adv_term.detach(),
        "prox/L_env_raw": L_env.detach(),
        "prox/L_prox_opt_raw": L_prox_opt.detach(),
    }
    return loss, stats


# Align the actor with greedy control at inf- and sup-envelope contacts.
# The Hamiltonian uses the deterministic feedback action.
def jet_alignment_loss(cfg: Config, model: VanDerPolModelGPU, actor: SquashedGaussianPolicy, prox: nn.Module, anchors: torch.Tensor, M_bank: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        _, z_minus, z_plus, p_minus, p_plus = compute_contacts_and_jets(prox, anchors, M_bank)

    # Deterministic policy action at contacts
    u_minus = actor.deterministic_action(z_minus)
    u_plus = actor.deterministic_action(z_plus)

    boundary_minus = boundary_contact_mask(z_minus, cfg)
    boundary_plus = boundary_contact_mask(z_plus, cfg)

    inner_minus = hjb_inner_term(model, z_minus, u_minus, p_minus).masked_fill(boundary_minus, 0.0)
    inner_plus = hjb_inner_term(model, z_plus, u_plus, p_plus).masked_fill(boundary_plus, 0.0)

    # Add the mean contribution from each contact side.
    return (inner_minus.mean() + inner_plus.mean())
