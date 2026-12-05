from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from config import Config
from problem import Eikonal1D
from runtime import resolve_dtype


########## PINN method and diagnostics ##########

def input_derivative(value: torch.Tensor, x: torch.Tensor, *, create_graph: bool) -> torch.Tensor:
    return torch.autograd.grad(value, x, grad_outputs=torch.ones_like(value), create_graph=create_graph, retain_graph=create_graph, only_inputs=True)[0]


def pde_loss(model: Eikonal1D, critic: nn.Module, anchors: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    value = critic(anchors)
    derivative = input_derivative(value, anchors, create_graph=True)
    residual = model.operator(value, derivative)
    return torch.mean(residual.square()), {"derivative": derivative}


# Evaluate the value, derivative, and residual on fixed grids.
def evaluate(critic: nn.Module, model: Eikonal1D, device: torch.device, cfg: Config) -> tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    was_training = critic.training
    critic.eval()
    dtype = resolve_dtype(cfg.dtype)
    try:
        with torch.enable_grad():
            x = torch.linspace(0.0, 1.0, cfg.eval_points, dtype=dtype, device=device).reshape(-1, 1).requires_grad_(True)
            value = critic(x)
            derivative = input_derivative(value, x, create_graph=False)
            original = torch.abs(derivative) - 1.0
            transformed = model.operator(value, derivative)
            truth = model.exact_value(x)
            idx = torch.arange(cfg.residual_eval_points, device=device, dtype=dtype).reshape(-1, 1)
            u = (idx + 0.5) / float(cfg.residual_eval_points)
            xr = (0.0 + (1.0 - 0.0) * u).requires_grad_(True)
            vr = critic(xr)
            dr = input_derivative(vr, xr, create_graph=False)
            rr_original = torch.abs(dr) - 1.0
            rr_transformed = model.operator(vr, dr)
            error = value - truth
            metrics = {
                "linf": float(torch.max(torch.abs(error)).item()),
                "l2_rms": float(torch.sqrt(torch.mean(error.square())).item()),
                "mean_abs": float(torch.mean(torch.abs(error)).item()),
                "trained_residual_mae_ae": float(torch.mean(torch.abs(rr_transformed)).item()),
                "trained_residual_l2_rms_ae": float(torch.sqrt(torch.mean(rr_transformed.square())).item()),
                "trained_residual_linf_ae": float(torch.max(torch.abs(rr_transformed)).item()),
                "original_residual_l2_rms_ae": float(torch.sqrt(torch.mean(rr_original.square())).item()),
            }
            arrays = {
                "x": x.detach().cpu().reshape(-1),
                "V_pred": value.detach().cpu().reshape(-1),
                "V_true": truth.detach().cpu().reshape(-1),
                "abs_error": error.detach().abs().cpu().reshape(-1),
                "dV_dx_ad": derivative.detach().cpu().reshape(-1),
                "residual_original": original.detach().cpu().reshape(-1),
                "residual_transformed": transformed.detach().cpu().reshape(-1),
            }
        return arrays, metrics
    finally:
        critic.train(was_training)


# Interpolated secant slopes; omit windows crossing the true cusp.
def local_average_derivative(x: np.ndarray, prediction: np.ndarray, window: float, *, cusp: float = 0.5) -> np.ndarray:
    xx = np.asarray(x, dtype=float).reshape(-1)
    vv = np.asarray(prediction, dtype=float).reshape(-1)
    if xx.shape != vv.shape:
        raise ValueError("x and prediction must have the same shape")
    if xx.size < 2 or not np.all(np.diff(xx) > 0.0):
        raise ValueError("x must be a strictly increasing grid")
    if not 0.0 < float(window) <= float(xx[-1] - xx[0]):
        raise ValueError("window must lie in (0, domain length]")
    half = 0.5 * float(window)
    left = np.maximum(xx - half, xx[0])
    right = np.minimum(xx + half, xx[-1])
    value_left = np.interp(left, xx, vv)
    value_right = np.interp(right, xx, vv)
    averaged = (value_right - value_left) / (right - left)
    averaged[(left < cusp) & (right > cusp)] = np.nan
    return averaged


# Include the averaged derivative in the saved evaluation arrays.
def evaluation_snapshot(critic: nn.Module, model: Eikonal1D, device: torch.device, cfg: Config) -> tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    arrays, metrics = evaluate(critic, model, device, cfg)
    arrays["dV_dx_local_average"] = torch.from_numpy(local_average_derivative(arrays["x"].numpy(), arrays["V_pred"].numpy(), cfg.derivative_plot_window))
    return arrays, metrics
