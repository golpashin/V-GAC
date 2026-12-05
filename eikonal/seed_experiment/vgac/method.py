from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from problem import project_to_interval, Eikonal1D, boundary_contact_mask


########## V-GAC method ##########

# Sample positive scalar curvatures uniformly in log space.
def sample_spd_bank(K: int, alpha_min: float, alpha_max: float, device: torch.device, *, dtype: torch.dtype) -> torch.Tensor:
    loga = torch.empty(K, 1, device=device, dtype=dtype).uniform_(math.log(alpha_min), math.log(alpha_max))
    return loga.exp()


@dataclass
class ContactBatch:
    x_rep: torch.Tensor
    z_minus: torch.Tensor
    z_plus: torch.Tensor
    p_minus: torch.Tensor
    p_plus: torch.Tensor

    def detached(self) -> "ContactBatch":
        return ContactBatch(**{name: value.detach() for name, value in self.__dict__.items()})


# Build both contact families and their envelope jets.
def compute_contacts_and_jets(prox: nn.Module, xs: torch.Tensor, M_bank: torch.Tensor) -> ContactBatch:
    B = xs.shape[0]
    K = M_bank.shape[0]
    N = B * K

    x_rep = xs[:, None, :].expand(B, K, 1).reshape(N, 1)
    M_rep = M_bank[None, :, :].expand(B, K, 1).reshape(N, 1)
    b_minus = -torch.ones_like(x_rep)
    b_plus = torch.ones_like(x_rep)

    z_minus = prox(x_rep, M_rep, b_minus)
    z_plus = prox(x_rep, M_rep, b_plus)
    p_minus = M_rep * (x_rep - z_minus)
    p_plus = -M_rep * (x_rep - z_plus)
    return ContactBatch(x_rep=x_rep, z_minus=z_minus, z_plus=z_plus, p_minus=p_minus, p_plus=p_plus)


# Evaluate signed residuals and zero excluded endpoint contacts.
def evaluate_violations(model: Eikonal1D, critic: nn.Module, prox: nn.Module, anchors: torch.Tensor, M_bank: torch.Tensor, *, detach_contacts: bool) -> Dict[str, torch.Tensor | ContactBatch]:
    B = anchors.shape[0]
    K = M_bank.shape[0]
    contacts = compute_contacts_and_jets(prox, anchors, M_bank)
    if detach_contacts:
        contacts = contacts.detached()

    V_minus = critic(contacts.z_minus)
    V_plus = critic(contacts.z_plus)
    v_minus = model.transform(V_minus)
    v_plus = model.transform(V_plus)

    H_super = model.operator(v_minus, contacts.p_minus)
    H_sub = model.operator(v_plus, contacts.p_plus)
    g_super = (-H_super).reshape(B, K)
    g_sub = H_sub.reshape(B, K)

    boundary_minus = boundary_contact_mask(contacts.z_minus).reshape(B, K)
    boundary_plus = boundary_contact_mask(contacts.z_plus).reshape(B, K)
    g_super = g_super.masked_fill(boundary_minus, 0.0)
    g_sub = g_sub.masked_fill(boundary_plus, 0.0)

    return {
        "contacts": contacts,
        "v_minus": v_minus,
        "v_plus": v_plus,
        "g_super": g_super,
        "g_sub": g_sub,
    }


# Squared positive worst-M residuals and detached diagnostics.
def viscosity_loss(model: Eikonal1D, critic: nn.Module, prox: nn.Module, anchors: torch.Tensor, M_bank: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    data = evaluate_violations(model, critic, prox, anchors, M_bank, detach_contacts=True)
    g_super_max = data["g_super"].max(dim=1).values
    g_sub_max = data["g_sub"].max(dim=1).values
    loss = (F.relu(g_super_max).square() + F.relu(g_sub_max).square()).mean()
    stats = {
        "visc/mean_gsuper_max": g_super_max.detach().mean(),
        "visc/mean_gsub_max": g_sub_max.detach().mean(),
        "visc/mean_gsuper_mean": data["g_super"].detach().mean(dim=1).mean(),
        "visc/mean_gsub_mean": data["g_sub"].detach().mean(dim=1).mean(),
    }
    return loss, stats


# Evaluate envelope energies using transformed values v.
def envelope_energies_from_V(V_minus: torch.Tensor, V_plus: torch.Tensor, x_rep: torch.Tensor, z_minus: torch.Tensor, z_plus: torch.Tensor, p_minus: torch.Tensor, p_plus: torch.Tensor, B: int, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    diff_minus = x_rep - z_minus
    diff_plus = x_rep - z_plus
    quad_minus = (diff_minus * p_minus).squeeze(-1)
    quad_plus = (diff_plus * (-p_plus)).squeeze(-1)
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
# V_minus and V_plus are transformed values v here.
def prox_opt_loss_from_V(cfg: Config, V_minus: torch.Tensor, V_plus: torch.Tensor, z_minus: torch.Tensor, z_plus: torch.Tensor, p_minus: torch.Tensor, p_plus: torch.Tensor) -> torch.Tensor:
    grad_minus = torch.autograd.grad(V_minus.sum(), z_minus, create_graph=True)[0]
    grad_plus = torch.autograd.grad(V_plus.sum(), z_plus, create_graph=True)[0]
    eta = cfg.eta if cfg.eta is not None else 1.0 / (1.0 + cfg.alpha_max_start)
    grad_phi_minus = grad_minus - p_minus
    y_minus = z_minus - eta * grad_phi_minus
    grad_phi_plus = p_plus - grad_plus
    y_plus = z_plus - eta * grad_phi_plus
    proj_minus = project_to_interval(y_minus)
    proj_plus = project_to_interval(y_plus)
    G_minus = (z_minus - proj_minus) / eta
    G_plus = (z_plus - proj_plus) / eta
    return (G_minus.square() + G_plus.square()).mean()


# Proximal objective: -lambda_adv * adversary + lambda_env * L_env + lambda_prox_opt * L_prox_opt.
def proximal_loss(cfg: Config, model: Eikonal1D, critic: nn.Module, prox: nn.Module, anchors: torch.Tensor, M_bank: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    B = anchors.shape[0]
    data = evaluate_violations(model, critic, prox, anchors, M_bank, detach_contacts=False)
    g_super = data["g_super"]
    g_sub = data["g_sub"]
    g_super_max = g_super.max(dim=1).values
    g_sub_max = g_sub.max(dim=1).values
    adv_term = (g_super_max + g_sub_max).mean()

    if cfg.lambda_env != 0.0:
        contacts = data["contacts"]
        E_inf, E_sup = envelope_energies_from_V(data["v_minus"], data["v_plus"], contacts.x_rep, contacts.z_minus, contacts.z_plus, contacts.p_minus, contacts.p_plus, B, cfg.num_M_mats)
        L_env = L_env_worstcase_aligned(E_inf, E_sup, g_super, g_sub)
    else:
        L_env = torch.zeros((), device=anchors.device, dtype=anchors.dtype)

    if cfg.lambda_prox_opt != 0.0:
        contacts = data["contacts"]
        L_prox_opt = prox_opt_loss_from_V(cfg, data["v_minus"], data["v_plus"], contacts.z_minus, contacts.z_plus, contacts.p_minus, contacts.p_plus)
    else:
        L_prox_opt = torch.zeros((), device=anchors.device, dtype=anchors.dtype)

    L_adv = -cfg.lambda_adv * adv_term
    loss = L_adv + cfg.lambda_env * L_env + cfg.lambda_prox_opt * L_prox_opt
    return loss, {
        "prox/adv_term_raw": adv_term,
        "prox/L_env_raw": L_env,
        "prox/L_prox_opt_raw": L_prox_opt,
    }


# Evaluate the value and network derivative on a uniform grid.
def evaluate(critic: torch.nn.Module, model: Eikonal1D, device: torch.device, num_points: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    was_training = critic.training
    critic.eval()
    with torch.enable_grad():
        x_tensor = torch.linspace(0.0, 1.0, num_points, device=device, dtype=torch.float32).unsqueeze(-1)
        x_tensor.requires_grad_(True)
        prediction_tensor = critic(x_tensor)
        derivative_tensor = torch.autograd.grad(prediction_tensor, x_tensor, grad_outputs=torch.ones_like(prediction_tensor), create_graph=False, retain_graph=False, only_inputs=True)[0]

    with torch.no_grad():
        truth_tensor = model.exact_value(x_tensor)
        error = prediction_tensor - truth_tensor
        metrics = {
            "linf": float(error.abs().max().item()),
            "l2_rms": float(error.square().mean().sqrt().item()),
            "mean_abs": float(error.abs().mean().item()),
        }
    critic.train(was_training)
    return (x_tensor.detach().squeeze(-1).cpu(), prediction_tensor.detach().cpu(), truth_tensor.detach().cpu(), derivative_tensor.detach().squeeze(-1).cpu(), metrics)


# Interpolated secant slopes; omit windows crossing the true cusp.
def local_average_derivative(x: np.ndarray, prediction: np.ndarray, window: float, *, cusp: float = 0.5) -> np.ndarray:
    xx = np.asarray(x, dtype=float).reshape(-1)
    vv = np.asarray(prediction, dtype=float).reshape(-1)
    if xx.shape != vv.shape:
        raise ValueError("x and prediction must have the same shape")
    if xx.size < 2 or not np.all(np.diff(xx) > 0.0):
        raise ValueError("x must be a strictly increasing grid")
    if not (0.0 < float(window) <= float(xx[-1] - xx[0])):
        raise ValueError("window must lie in (0, domain length]")

    half = 0.5 * float(window)
    left = np.maximum(xx - half, xx[0])
    right = np.minimum(xx + half, xx[-1])
    value_left = np.interp(left, xx, vv)
    value_right = np.interp(right, xx, vv)
    averaged = (value_right - value_left) / (right - left)

    # A window that straddles the cusp averages two different one-sided
    # derivatives and should not be presented as a pointwise slope.
    crosses_cusp = (left < cusp) & (right > cusp)
    averaged[crosses_cusp] = np.nan
    return averaged


# Include the averaged derivative in the saved evaluation arrays.
def evaluation_snapshot(critic: nn.Module, model: Eikonal1D, device: torch.device, cfg: Config) -> tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    x, prediction, truth, derivative, metrics = evaluate(critic, model, device, cfg.eval_points)
    averaged = local_average_derivative(x.numpy(), prediction.numpy(), cfg.derivative_plot_window)
    arrays = {
        "x": x,
        "V_pred": prediction,
        "V_true": truth,
        "abs_error": (prediction - truth).abs(),
        "dV_dx_ad": derivative,
        "dV_dx_local_average": torch.from_numpy(averaged),
    }
    return arrays, metrics
