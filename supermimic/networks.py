"""World model, policy (motion encoder + shared decoder), and critic (paper Table A.4)."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn

from .mdp import INV_DIM, NUM_J, XI_DIM, invariant_features, soft_clip

BIAS_EST_DIM = 7
from .motion import CONTROL_DT
from .rotations import mat_mul, mat_vec, so3_exp, yaw_mat


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``.

    Under torch.distributed every rank must call ``update`` together; the batch statistics are merged
    across ranks so all ranks keep identical normalizers. Dims pinned with ``fix`` keep their values.
    """

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.register_buffer("fixed", torch.zeros(dim, dtype=torch.bool), persistent=False)
        self.max_count, self.eps = max_count, eps
        self._count_bound, self.frozen = 0.0, False

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._count_bound, self.frozen = float(self.count), False

    @torch.no_grad()
    def fix(self, idx, mean: torch.Tensor, std: torch.Tensor):
        """Pin dims ``idx`` to ``mean`` / ``std``; ``update`` leaves them unchanged."""
        self.mean[idx] = mean
        self.var[idx] = std**2
        self.fixed[idx] = True

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        if self.frozen:
            return
        x = x.reshape(-1, x.shape[-1]).float()
        distributed = dist.is_initialized() and dist.get_world_size() > 1
        if (distributed or self._count_bound >= self.max_count) and self.count >= self.max_count:
            self.frozen = True
            return
        ok = torch.isfinite(x).all(-1, keepdim=True)
        x = torch.where(ok, x, 0.0)
        n = ok.sum().float()
        m = x.sum(0) / n.clamp(min=1)
        v = (((x - m) ** 2) * ok).sum(0) / n.clamp(min=1)
        if distributed:
            s = torch.cat((n.view(1), m * n, (v + m * m) * n)).double()
            dist.all_reduce(s)
            mg = s[1 : 1 + m.numel()] / s[0].clamp(min=1)
            n, m, v = s[0].float(), mg.float(), (s[1 + m.numel() :] / s[0].clamp(min=1) - mg * mg).clamp(min=0).float()
        tot = (self.count + n).clamp(min=1)
        delta = m - self.mean
        mean = self.mean + delta * n / tot
        var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        self.mean.copy_(torch.where(self.fixed, self.mean, mean))
        self.var.copy_(torch.where(self.fixed, self.var, var))
        self.count = tot
        self._count_bound = (self._count_bound + max(x.shape[0], 1)) * (1 + 2**-23)

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


def load_adam_state(opt: torch.optim.Adam, sd: dict):
    """``load_state_dict`` restores the saved param_groups with their implementation flags: a state saved by the
    default (foreach) Adam is switched to the fused kernel, which keeps the step counts on the GPU."""
    opt.load_state_dict(sd)
    for group in opt.param_groups:
        group["fused"], group["foreach"] = True, None
    for p, state in opt.state.items():
        if "step" in state:
            state["step"] = state["step"].to(p.device, torch.float32)


WM_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J
WM_ACCEL_OUT = 3 + 3 + NUM_J


def _accel_part(x: torch.Tensor) -> torch.Tensor:
    """Root linear / angular and joint velocity increments of a WM_OUT-layout vector."""
    return torch.cat((x[..., 6:12], x[..., 12 + NUM_J :]), -1)

AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, xi) predicting frame-local state increments.

    With ``a_prev`` the previous action is an input as well: under actuator delay its target still
    drives the first physics substeps of the control step.

    With ``accel`` the network predicts the velocity increments only (root linear and angular velocity in the
    current root frame, joint velocities), and the poses integrate the velocities as the simulator does over
    ``substeps`` steps of constant acceleration, so every predicted state is kinematically consistent.
    ``out_norm`` keeps the statistics of every increment either way.

    With ``contact_head`` a linear head on the last hidden layer gives the logits of the two feet's ground contact
    at the end of the step (:meth:`step_contact`), an auxiliary training target that shapes the shared features.
    """

    def __init__(self, hidden=(2048, 2048, 2048), xi_dim: int = XI_DIM, a_prev: bool = False, accel: bool = False,
                 substeps: int = 4, contact_head: bool = False):
        super().__init__()
        self.a_prev, self.accel = a_prev, accel
        self.substep_coeff = (substeps + 1) / (2 * substeps)
        self.in_dim = INV_DIM + NUM_J * (2 if a_prev else 1) + xi_dim
        self.net = mlp(self.in_dim, list(hidden), WM_ACCEL_OUT if accel else WM_OUT, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.contact = nn.Linear(hidden[-1], 2) if contact_head else None
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(WM_OUT, eps=1e-4)

    def inputs(self, S, a, xi_n, a_prev=None):
        if self.a_prev:
            return torch.cat((invariant_features(S), a, a_prev, xi_n), -1)
        return torch.cat((invariant_features(S), a, xi_n), -1)

    @staticmethod
    def targets(S, S1):
        """Frame-local increments from S to S1 (the regression targets)."""
        from .rotations import so3_log

        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mat_vec(H.transpose(-1, -2), p1 - p),
                so3_log(mat_mul(Rt, R1)),
                mat_vec(Rt, v1 - v),
                mat_vec(Rt, w1 - w),
                q1 - q,
                qd1 - qd,
            ),
            -1,
        )

    def step(self, S, a, xi_n, a_prev=None):
        return self._integrate(S, run_mlp(self.net, self.in_norm(self.inputs(S, a, xi_n, a_prev))))

    def step_contact(self, S, a, xi_n, a_prev=None):
        """:meth:`step` and the feet's contact logits (..., 2) at its end."""
        h = run_mlp(self.net[:-1], self.in_norm(self.inputs(S, a, xi_n, a_prev)))
        return self._integrate(S, run_mlp(self.net[-1:], h)), run_mlp(self.contact, h)

    def _integrate(self, S, y):
        p, R, v, w, q, qd = S
        if self.accel:
            d = y * _accel_part(self.out_norm.std()) + _accel_part(self.out_norm.mean)
            dv, dw, dqd = d.split((3, 3, NUM_J), -1)
            c, dt = self.substep_coeff, CONTROL_DT
            v1, w1 = v + mat_vec(R, dv), w + mat_vec(R, dw)
            p1 = p + (v + c * (v1 - v)) * dt
            R1 = mat_mul(R, so3_exp(mat_vec(R.transpose(-1, -2), w) * dt + c * dt * dw))
            return (p1, R1, v1, w1, q + (qd + c * dqd) * dt, qd + dqd)
        d = y * self.out_norm.std() + self.out_norm.mean
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
        p1 = p + mat_vec(H, dp)
        R1 = mat_mul(R, so3_exp(dth))
        v1 = v + mat_vec(R, dv)
        w1 = w + mat_vec(R, dw)
        return (p1, R1, v1, w1, q + dq, qd + dqd)

    @staticmethod
    def state_error(S_hat, S):
        """Frame-local state error components (same layout as ``targets``)."""
        from .rotations import so3_log

        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mat_vec(H.transpose(-1, -2), ph - p),
                so3_log(mat_mul(Rt, Rh)),
                mat_vec(Rt, vh - v),
                mat_vec(Rt, wh - w),
                qh - q,
                qdh - qd,
            ),
            -1,
        )


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}); deterministic, latent z in R^32 bounded by tanh. With ``soft_clip_actions``
    the output passes :func:`supermimic.mdp.soft_clip`, so the simulator's hard clip never acts and
    imagination sees the same bounded action."""

    def __init__(self, obs_dim: int, goal_dim: int, hist: int = 10, z_dim: int = 32, soft_clip_actions: bool = False,
                 vel_est: bool = False, bias_est: bool = False):
        super().__init__()
        self.hist, self.soft_clip_actions, self.vel_est, self.bias_est = hist, soft_clip_actions, vel_est, bias_est
        self.enc = mlp(goal_dim, [2048, 1024, 512, 256], z_dim)
        if vel_est:
            self.est = mlp(obs_dim * hist, [256, 128], 3)
        if bias_est:
            self.bias = mlp(obs_dim * hist, [256, 128], BIAS_EST_DIM)
        self.dec = mlp(z_dim + obs_dim * hist + 3 * vel_est + BIAS_EST_DIM * bias_est, [2048, 1024, 512, 256], NUM_J)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last."""
        return self.act(obs_hist, self.encode(goal))

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        """Goal latent z; it depends on the goal only, so it can be shared by all states at one reference frame."""
        return torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))

    def estimate_vel(self, obs_hist: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.est, self.obs_norm(obs_hist).flatten(-2))

    def estimate_bias(self, obs_hist: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.bias, self.obs_norm(obs_hist).flatten(-2))

    def act(self, obs_hist: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        o = self.obs_norm(obs_hist).flatten(-2)
        x = [z, o]
        if self.vel_est:
            x.append(run_mlp(self.est, o).detach())
        if self.bias_est:
            x.append(run_mlp(self.bias, o).detach())
        a = run_mlp(self.dec, torch.cat(x, -1))
        return soft_clip(a) if self.soft_clip_actions else a


class Critic(nn.Module):
    def __init__(self, in_dim: int, layer_norm: bool = False):
        super().__init__()
        self.net = mlp(in_dim, [256, 128], 1, layer_norm=layer_norm)
        self.norm = RunningNorm(in_dim)

    def forward(self, x):
        return self.head(self.norm(x))

    def head(self, xn):
        """Value of inputs that are already normalized by ``norm``."""
        return self.net(xn).squeeze(-1)
