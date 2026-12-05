import atexit
import ctypes
import math
import os
import shutil
import subprocess
import tempfile
from typing import Tuple

import numpy as np
import torch

from config import Config


########## Van der Pol problem and domain ##########

def clamp_to_box(x: torch.Tensor, R: float) -> torch.Tensor:
    return torch.clamp(x, min=-R, max=R)


def sanitize_onpolicy_states(onpol_states: torch.Tensor, cfg: Config, device: torch.device) -> torch.Tensor:
    x = onpol_states.detach().clone()
    finite_row = torch.isfinite(x).all(dim=1)
    if not finite_row.all():
        n_bad = int((~finite_row).sum().item())
        x_bad = sample_uniform_states(n_bad, cfg, device)
        x[~finite_row] = x_bad

    R = float(cfg.domain_radius)
    out = torch.any(torch.abs(x) > R, dim=1)
    if out.any():
        x[out] = clamp_to_box(x[out], R)
    return x


# CPU rollout environment
class VanDerPolEnvCPU:
    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

        self.domain_radius = float(cfg.domain_radius)
        self.target_radius = float(cfg.target_radius)
        self.action_limit = float(cfg.action_limit)

        self.state: np.ndarray | None = None
        self.ep_len = 0

        self.last_done_code = 0
        self.last_episode_terminal_norm = 0.0

        self.last_step_dt = float(cfg.dt)
        self.last_step_running_cost = 0.0

    def reset(self) -> np.ndarray:
        self.ep_len = 0

        R = float(self.domain_radius)
        d = int(self.cfg.state_dim)
        rmin = float(self.cfg.init_radius_min)
        rmax = float(self.cfg.init_radius_max)

        rmin = max(rmin, float(self.target_radius))
        rmax = min(rmax, R * math.sqrt(d))

        if rmax <= rmin:
            raise ValueError(f"Invalid init radius range: [{rmin}, {rmax}] with target_radius={self.target_radius}, domain_half_width={R}")

        while True:
            x = self.rng.uniform(-R, R, size=(d,)).astype(np.float32)
            rr = float(np.linalg.norm(x))
            if (rr > rmin) and (rr < rmax):
                self.state = x
                return x.copy()

    def in_target(self, x: np.ndarray) -> bool:
        return float(np.linalg.norm(x)) <= self.target_radius

    def in_domain(self, x: np.ndarray) -> bool:
        return float(np.max(np.abs(x))) <= self.domain_radius

    def drift(self, y: np.ndarray, u: float) -> np.ndarray:
        y1, y2 = float(y[0]), float(y[1])
        f1 = y2
        f2 = -y1 + y2 * (1.0 - y1 * y1) + float(u)
        return np.array([f1, f2], dtype=np.float32)

    def running_cost(self, y: np.ndarray, u: np.ndarray | float) -> float:
        return float(self.cfg.beta)

    def _rk4_step(self, y: np.ndarray, u: float, dt: float) -> np.ndarray:
        k1 = self.drift(y, u)
        k2 = self.drift(y + 0.5 * dt * k1, u)
        k3 = self.drift(y + 0.5 * dt * k2, u)
        k4 = self.drift(y + dt * k3, u)
        return (y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).astype(np.float32)

    # Check target hits and box exits after each integration substep.
    def _rk4_integrate(self, y: np.ndarray, u: float, dt: float) -> Tuple[np.ndarray, float, bool, bool]:
        dt2 = float(self.cfg.dt2)
        if (not math.isfinite(dt2)) or (dt2 <= 0.0) or (dt2 >= dt):
            y_next = self._rk4_step(y, u, dt)
            out_domain = not self.in_domain(y_next)
            hit = (not out_domain) and self.in_target(y_next)
            return y_next.astype(np.float32), float(dt), bool(hit), bool(out_domain)

        n_full = int(math.floor(dt / dt2 + 1e-12))
        rem = float(dt - n_full * dt2)
        if rem < 0.0:
            rem = 0.0

        y_next = y
        t_used = 0.0
        hit_target = False
        out_domain = False

        for _ in range(n_full):
            y_next = self._rk4_step(y_next, u, dt2)
            t_used += dt2
            if not self.in_domain(y_next):
                out_domain = True
                break
            if self.in_target(y_next):
                hit_target = True
                break

        if (not hit_target) and (not out_domain) and (rem > 1e-12):
            y_next = self._rk4_step(y_next, u, rem)
            t_used += rem
            if not self.in_domain(y_next):
                out_domain = True
            elif self.in_target(y_next):
                hit_target = True

        return y_next.astype(np.float32), float(t_used), bool(hit_target), bool(out_domain)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, int, np.ndarray]:
        cfg = self.cfg
        dt = float(cfg.dt)

        y = self.state
        if y is None:
            y = self.reset()

        u = float(np.clip(float(action[0]), -self.action_limit, self.action_limit))
        y_next, dt_used, hit_target_substep, out_domain_substep = self._rk4_integrate(y, u, dt)

        # Integrate the transformed running cost over the elapsed step.
        step_cost_learn = (1.0 - math.exp(-cfg.beta * float(dt_used))) / cfg.beta
        cost = self.running_cost(y, u) * step_cost_learn

        self.last_step_dt = float(dt_used)
        self.last_step_running_cost = float(cost)

        self.state = y_next.astype(np.float32)
        self.ep_len += 1
        terminal_state = self.state.copy()

        out_domain = bool(out_domain_substep) or (not self.in_domain(terminal_state))
        hit_target = (not out_domain) and (bool(hit_target_substep) or self.in_target(terminal_state))
        time_up = self.ep_len >= cfg.max_episode_steps
        done = bool(hit_target or out_domain or time_up)

        done_code = 0
        if hit_target:
            done_code = 1
        elif out_domain:
            done_code = 2
        elif time_up:
            done_code = 3

        terminal_penalty = 0.0
        gamma = math.exp(-cfg.beta * float(dt_used))
        # Discount the outer-exit penalty over the elapsed step.
        if out_domain:
            terminal_penalty = float(cfg.terminal_exit_penalty_coef) * gamma * 1.0

        reward = -(cost + terminal_penalty)

        if done:
            self.last_done_code = int(done_code)
            self.last_episode_terminal_norm = float(np.linalg.norm(terminal_state))

            reset_state = self.reset()
            next_state_for_rollout = reset_state.copy()
        else:
            self.last_done_code = 0
            next_state_for_rollout = terminal_state

        return next_state_for_rollout, float(reward), done, int(done_code), terminal_state


# Optional C integrator for CPU rollouts
_ROLLOUT_RK4_SOURCE = r"""#include <float.h>
#include <math.h>

typedef struct { float a, b; } State;

static State drift(State x, double u) {
    double a = x.a, b = x.b;
    return (State){x.b, (float)(-a + b * (1.0 - a*a) + u)};
}

static State advance(State x, State k, float h) {
    return (State){x.a + h * k.a, x.b + h * k.b};
}

static State step(State x, double u, double dt) {
    State k1 = drift(x, u);
    State k2 = drift(advance(x, k1, (float)(dt*0.5)), u);
    State k3 = drift(advance(x, k2, (float)(dt*0.5)), u);
    State k4 = drift(advance(x, k3, (float)dt), u);
    State sum = {k1.a + 2.f*k2.a + 2.f*k3.a + k4.a,
                 k1.b + 2.f*k2.b + 2.f*k3.b + k4.b};
    return advance(x, sum, (float)(dt/6.0));
}

int integrate(float *y, double u, double dt, double sub, double radius,
              double box, double *elapsed) {
    int single = !isfinite(sub) || sub <= 0.0 || sub >= dt;
    if (!single && dt/sub > 1000000.0) return -1;
    int count = single ? 1 : (int)floor(dt/sub + 1e-12);
    double rem = single ? 0.0 : dt - count*sub;
    int steps = count + (rem > 1e-12);
    State x = {y[0], y[1]};
    int code = 0;
    *elapsed = 0.0;
    for (int i = 0; i < steps; i++) {
        double h = single ? dt : (i < count ? sub : rem);
        x = step(x, u, h);
        *elapsed += h;
        if (!isfinite(x.a) || !isfinite(x.b)) return -1;
        if (fabsf(x.a) > box || fabsf(x.b) > box) { code = 2; break; }
        float norm = sqrtf(x.a*x.a + x.b*x.b);
        // Near the target boundary use the original NumPy norm implementation;
        // linked BLAS implementations may round its dot product differently.
        if (fabs((double)norm - radius) <= 8.0*FLT_EPSILON*fmax(norm,FLT_MIN))
            return -1;
        if ((double)norm <= radius) { code = 1; break; }
    }
    y[0] = x.a;
    y[1] = x.b;
    return code;
}
"""


# Compile the optional CPU rollout kernel once for this job.
def prepare_rollout_kernel(use_c_rollout: bool) -> None:
    os.environ.pop("VDP_ROLLOUT_KERNEL", None)
    cc = shutil.which("cc") if use_c_rollout and os.name == "posix" else None
    if cc is None:
        print("[MAIN] CPU rollouts use the NumPy RK4 integrator.", flush=True)
        return

    directory = tempfile.TemporaryDirectory(prefix="vdp_rk4_")
    library = os.path.join(directory.name, "rollout_rk4.so")
    try:
        subprocess.run([cc, "-O3", "-std=c11", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off", "-x", "c", "-", "-o", library, "-lm"], input=_ROLLOUT_RK4_SOURCE.encode("ascii"), check=True, capture_output=True)
        ctypes.CDLL(library)
    except (OSError, subprocess.CalledProcessError):
        directory.cleanup()
        print("[MAIN] CPU rollouts use the NumPy RK4 integrator.", flush=True)
        return
    atexit.register(directory.cleanup)
    os.environ["VDP_ROLLOUT_KERNEL"] = library
    print("[MAIN] CPU rollouts use the compiled RK4 integrator.", flush=True)


# Keep the original environment for resets, terminal costs and episode statistics.
def rollout_environment_class():
    library = os.environ.get("VDP_ROLLOUT_KERNEL")
    if not library:
        return VanDerPolEnvCPU

    integrate = ctypes.CDLL(library).integrate
    floatp = ctypes.POINTER(ctypes.c_float)
    integrate.argtypes = [floatp] + [ctypes.c_double] * 5 + [ctypes.POINTER(ctypes.c_double)]
    integrate.restype = ctypes.c_int

    class FastVanDerPolEnvCPU(VanDerPolEnvCPU):
        def _rk4_integrate(self, y: np.ndarray, u: float, dt: float):
            if y.dtype == np.float32 and y.shape == (2,) and 0.0 < dt < math.inf:
                result = y.copy()
                elapsed = ctypes.c_double()
                code = integrate(result.ctypes.data_as(floatp), u, dt, self.cfg.dt2, self.target_radius, self.domain_radius, ctypes.byref(elapsed))
                if code >= 0:
                    return result, elapsed.value, code == 1, code == 2
            return super()._rk4_integrate(y, u, dt)

    return FastVanDerPolEnvCPU


# GPU model for the PDE losses
class VanDerPolModelGPU:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def drift(self, y: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        y1, y2 = y[..., 0], y[..., 1]
        u0 = u[..., 0]
        f1 = y2
        f2 = -y1 + y2 * (1.0 - y1 * y1) + u0
        return torch.stack([f1, f2], dim=-1)

    def running_cost(self, y: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        beta = float(self.cfg.beta)
        return torch.full(y.shape[:-1], beta, device=y.device, dtype=y.dtype)


def sample_uniform_states(num: int, cfg: Config, device: torch.device) -> torch.Tensor:
    d = int(cfg.state_dim)
    R = float(cfg.domain_radius)
    x = torch.empty(num, d, device=device).uniform_(-R, R)
    if float(cfg.target_radius) > 0.0:
        mask = torch.linalg.norm(x, dim=1) <= float(cfg.target_radius)
        while bool(mask.any()):
            n = int(mask.sum().item())
            x[mask] = torch.empty(n, d, device=device).uniform_(-R, R)
            mask = torch.linalg.norm(x, dim=1) <= float(cfg.target_radius)
    return x


# Exclude the target and box boundary, with a tolerance for roundoff.
def boundary_contact_mask(z: torch.Tensor, cfg: Config, eps: float = 1e-6) -> torch.Tensor:
    R = float(cfg.domain_radius)
    inside_box = (torch.abs(z) < (R - eps)).all(dim=-1)

    rt = float(cfg.target_radius)
    if rt > 0.0:
        outside_target = torch.linalg.norm(z, dim=-1) > (rt + eps)
    else:
        outside_target = torch.ones_like(inside_box, dtype=torch.bool)
    return ~(inside_box & outside_target)


# Exact control for gap diagnostics; training uses the actor feedback.
@torch.no_grad()
def optimal_control_closed_form_vanderpol(cfg: Config, p: torch.Tensor) -> torch.Tensor:
    L = float(cfg.action_limit)
    p2 = p[..., 1]
    u = torch.where(p2 > 0, -L, torch.where(p2 < 0, L, torch.zeros_like(p2)))
    return u.unsqueeze(-1)
