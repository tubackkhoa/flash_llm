"""
A tiny model in the style of Mamba-3 (Lahoti, Gu, Dao et al., ICLR 2026,
"Mamba-3: Improved Sequence Modeling using State Space Principles").

Mamba-3 is not a Transformer: its sequence mixer is a selective state-space model
(SSM). Each head keeps a fixed-size state h (head_dim x d_state) that every token
updates, so generation costs the same at token 10 and at token 10 million and
there is no KV cache that grows with the context.

What the paper and the official code (state-spaces/mamba, mamba_ssm/modules/
mamba3.py) describe, and what this file implements:
  * Exponential-trapezoidal discretization. Mamba-2 updated the state with the
    current input only, h_t = a_t h_{t-1} + dt_t B_t x_t. Mamba-3 blends the
    previous and the current input:
        h_t = alpha_t h_{t-1} + beta_t B_{t-1} x_{t-1} + gamma_t B_t x_t
        alpha_t = exp(dt_t A_t),  beta_t = (1 - lambda_t) dt_t alpha_t,
        gamma_t = lambda_t dt_t,  lambda_t = sigmoid(projection)
    This acts like a width-2 convolution, so Mamba's short causal conv is removed.
  * Complex-valued state via the "RoPE trick": a complex SSM equals a real one
    whose B and C are rotated by data-dependent, accumulated angles
        phi_t = phi_{t-1} + pi * tanh(theta_t) * dt_t
    applied to pairs of state dimensions, like RoPE in attention (half of the
    state dimensions are rotated, as in the official default rope_fraction=0.5).
    This lets the model track states, e.g. parity, which Mamba-2 cannot.
  * BCNorm: RMSNorm on B and C (like QK-norm), then a learnable per-head bias on
    each, initialised to 1.
  * Data-dependent A = -heavy_tail(projection), at most -A_floor;
    dt = softplus(projection + dt_bias), dt_bias initialised so dt is
    log-uniform in [0.001, 0.1]; a skip term D x; output gated by SiLU(z).
  * Llama-style stack: pre-norm blocks, each a Mamba-3 mixer then a SwiGLU MLP.

Not included: the MIMO variant (rank-4 B/C/x per head; official training kernels
need TileLang), and the chunked hardware kernels. Training here runs the exact
same recurrence in its parallel "attention-like" form: for a 64-token context the
whole sequence is one chunk, y_t = sum_s L[t, s] (C_t . B_s) x_s.

Scaled down here: d_state 16 (official 128), head_dim 16 (official 64), expand 2,
so 8 heads per layer; 4 layers; MLP width chosen so the total parameter count
matches the other demo models.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gluon_ops import RMSNorm, swiglu
from .kv_cache import Cache, State


@dataclass
class Mamba3Config:
    vocab_size: int
    block_size: int = 64  # training context; generation has no length limit
    dim: int = 64
    n_layer: int = 4
    d_state: int = 16  # official default 128
    expand: int = 2
    head_dim: int = 16  # official default 64
    mlp_dim: int = 116  # SwiGLU hidden size, chosen to match the other models' size


# ---------------------------------------------------------------------------
# Mamba-3 mixer
# ---------------------------------------------------------------------------
def heavy_tail(x):
    """1 + x for x >= 0, 1 / (1 - x) for x < 0 (official Mamba-3 activation for -A)."""
    return F.relu(x) + torch.reciprocal(1 - x.clamp(max=0))


def rotate_pairs(v, angles):
    """Rotate pairs of dimensions (2i, 2i+1) of v by angles[..., i]; dimensions past
    2 * angles.shape[-1] are left as they are. v: (..., N), angles: (..., n)."""
    n = angles.shape[-1]
    pairs, rest = v[..., : 2 * n].unflatten(-1, (n, 2)), v[..., 2 * n :]
    v0, v1 = pairs.unbind(-1)
    cos, sin = angles.cos(), angles.sin()
    rotated = torch.stack([v0 * cos - v1 * sin, v0 * sin + v1 * cos], dim=-1).flatten(-2)
    return torch.cat([rotated, rest], dim=-1)


class Mamba3Mixer(nn.Module):
    """One Mamba-3 (SISO) sequence-mixing layer, following the official module."""

    def __init__(self, dim, d_state=16, expand=2, head_dim=16, rope_fraction=0.5,
                 dt_min=0.001, dt_max=0.1, A_floor=1e-4):
        super().__init__()
        self.d_inner = expand * dim
        self.H, self.P, self.N = self.d_inner // head_dim, head_dim, d_state
        self.n_angles = int(d_state * rope_fraction) // 2
        self.A_floor = A_floor
        H, N = self.H, self.N
        # One projection, split as [z, x, B, C, dt, A, lambda, angles] (official order).
        # B and C are shared by all heads (one group), as in the official default.
        self.split = [self.d_inner, self.d_inner, N, N, H, H, H, self.n_angles]
        self.in_proj = nn.Linear(dim, sum(self.split), bias=False)
        dt = torch.exp(torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # softplus(dt_bias) = dt
        self.B_norm, self.C_norm = RMSNorm(N, eps=1e-5), RMSNorm(N, eps=1e-5)
        self.B_bias = nn.Parameter(torch.ones(H, N))
        self.C_bias = nn.Parameter(torch.ones(H, N))
        self.D = nn.Parameter(torch.ones(H))
        self.out_proj = nn.Linear(self.d_inner, dim, bias=False)

    def project(self, u):
        """u: (..., dim) -> per-token quantities, heads on the second-to-last axis."""
        z, x, B, C, dd_dt, dd_A, trap, theta = self.in_proj(u).split(self.split, dim=-1)
        dt = F.softplus(dd_dt + self.dt_bias)  # (..., H)
        A = (-heavy_tail(dd_A)).clamp(max=-self.A_floor)  # (..., H), always negative
        lam = torch.sigmoid(trap)  # trapezoid blend: 1 = Mamba-2's Euler rule, 1/2 = trapezoid rule
        # Rotation of each head's state this step: shared projection, scaled by that head's dt
        d_angle = math.pi * torch.tanh(theta).unsqueeze(-2) * dt.unsqueeze(-1)  # (..., H, n_angles)
        x = x.unflatten(-1, (self.H, self.P))
        B = self.B_norm(B).unsqueeze(-2) + self.B_bias  # (..., H, N)
        C = self.C_norm(C).unsqueeze(-2) + self.C_bias
        return z, x, B, C, dt, A, lam, d_angle

    def forward(self, u):
        """Parallel form over a whole sequence u: (batch, T, dim)."""
        z, x, B, C, dt, A, lam, d_angle = self.project(u)
        angle = d_angle.cumsum(dim=1)  # accumulated rotation phi_t, (b, T, H, n_angles)
        k = rotate_pairs(B, angle).transpose(1, 2)  # (b, H, T, N), plays the role of attention keys
        q = rotate_pairs(C, angle).transpose(1, 2)  # queries
        v = x.transpose(1, 2)  # values, (b, H, T, P)
        dt, A, lam = dt.transpose(1, 2), A.transpose(1, 2), lam.transpose(1, 2)  # (b, H, T)

        # Unrolling the recurrence, input s reaches output t with weight
        #   L[t, s] = exp(sum_{s<r<=t} dt_r A_r) * (gamma_s + [s < t] dt_{s+1} (1 - lambda_{s+1}))
        # (the second term is the beta part, which feeds x_s into step s+1)
        T = u.shape[1]
        log_a = (dt * A).cumsum(dim=-1)
        causal = torch.ones(T, T, dtype=torch.bool, device=u.device).tril()
        decay = (log_a[..., :, None] - log_a[..., None, :]).masked_fill(~causal, float("-inf")).exp()
        gamma = lam * dt
        beta_next = F.pad(dt[..., 1:] * (1 - lam[..., 1:]), (0, 1))  # dt_{s+1} (1 - lambda_{s+1})
        strictly_past = torch.ones(T, T, dtype=torch.bool, device=u.device).tril(-1)
        L = decay * (gamma[..., None, :] + beta_next[..., None, :] * strictly_past)

        y = ((q @ k.transpose(-2, -1)) * L) @ v + self.D[:, None, None] * v  # (b, H, T, P)
        y = y.transpose(1, 2).flatten(-2)  # (b, T, d_inner)
        return self.out_proj(swiglu(z, y))  # y * SiLU(z)

    def new_state(self, device):
        """Everything one sequence needs to continue: the SSM state, the previous token's
        rotated B and x (for the trapezoid's beta term) and the accumulated angles."""
        H, P, N = self.H, self.P, self.N
        return {"h": State((H, P, N), device), "k": State((H, N), device),
                "x": State((H, P), device), "angle": State((H, self.n_angles), device)}

    def decode(self, u, state):
        """Recurrent form for one new token u: (1, dim). Constant cost per token."""
        z, x, B, C, dt, A, lam, d_angle = self.project(u[0])
        angle = torch.remainder(state["angle"].data + d_angle, 2 * math.pi)
        k, q = rotate_pairs(B, angle), rotate_pairs(C, angle)  # (H, N)
        alpha = torch.exp(dt * A)
        beta, gamma = alpha * dt * (1 - lam), lam * dt
        h = (alpha[:, None, None] * state["h"].data
             + beta[:, None, None] * state["x"].data[:, :, None] * state["k"].data[:, None, :]
             + gamma[:, None, None] * x[:, :, None] * k[:, None, :])  # (H, P, N)
        y = (h @ q[:, :, None])[..., 0] + self.D[:, None] * x  # (H, P)
        state["h"].data, state["k"].data, state["x"].data, state["angle"].data = h, k, x, angle
        return self.out_proj(swiglu(z, y.reshape(1, -1)))

    def state_floats(self):
        return self.H * (self.P * self.N + self.N + self.P + self.n_angles)


# ---------------------------------------------------------------------------
# Model: Llama-style blocks, Mamba-3 mixer + SwiGLU MLP
# ---------------------------------------------------------------------------
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w_down(swiglu(self.w_gate(x), self.w_up(x)))


class Block(nn.Module):
    def __init__(self, cfg: Mamba3Config):
        super().__init__()
        self.mixer_norm = RMSNorm(cfg.dim, eps=1e-5)
        self.mixer = Mamba3Mixer(cfg.dim, cfg.d_state, cfg.expand, cfg.head_dim)
        self.mlp_norm = RMSNorm(cfg.dim, eps=1e-5)
        self.mlp = SwiGLU(cfg.dim, cfg.mlp_dim)

    def forward(self, x):
        x = x + self.mixer(self.mixer_norm(x))
        return x + self.mlp(self.mlp_norm(x))

    def decode(self, x, state):
        x = x + self.mixer.decode(self.mixer_norm(x), state)
        return x + self.mlp(self.mlp_norm(x))


class TinyMamba3(nn.Module):
    name = "Mamba-3 style"

    def __init__(self, cfg: Mamba3Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.dim, eps=1e-5)
        self.unembed = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        return self.unembed(self.norm(x))

    def loss(self, idx, targets):
        """Returns (loss to optimise, next-token cross-entropy)."""
        ce = F.cross_entropy(self(idx).flatten(0, 1), targets.flatten())
        return ce, ce

    def after_step(self):
        pass

    def param_counts(self):
        """(total, active per token): dense, every parameter is used for every token."""
        total = sum(p.numel() for p in self.parameters())
        return total, total

    def new_cache(self, max_tokens, device):
        return Cache([block.mixer.new_state(device) for block in self.blocks])

    @torch.no_grad()
    def decode_step(self, token, cache):
        """Generate one token (shape (1,)) from the recurrent state, return its logits."""
        x = self.embed(token)
        for block, state in zip(self.blocks, cache.layers):
            x = block.decode(x, state)
        cache.pos += 1
        return self.unembed(self.norm(x))[0]

    def kv_cache_floats(self, context):
        """Floats kept per sequence: the recurrent state, the same at every context length."""
        return sum(block.mixer.state_floats() for block in self.blocks)
