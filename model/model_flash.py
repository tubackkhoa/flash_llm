"""
MiniMind-Flash: a small hybrid language model built for fast token-by-token generation
on CPUs and Apple silicon, mixing ideas from Mamba-3 and DeepSeek-V4-Flash.

    Layer stack (default "MMMAMMMA", 8 layers):
      M  Mamba-3 mixer + SwiGLU MLP. A selective state-space layer: each head keeps a
         fixed-size state, so a new token costs the same at position 10 or 10,000 and
         nothing grows in memory as the chat gets longer.
      A  Multi-head latent attention (MLA, DeepSeek) + SwiGLU MLP. Gives the model exact
         recall of earlier tokens (names, facts from earlier in the chat), which pure
         state-space models are weak at. Only a small latent vector per token is cached
         (kv_latent_dim + qk_rope_dim floats per layer, 160 by default) instead of full
         per-head keys and values.
    Multi-token prediction (MTP, DeepSeek): a small extra module that predicts the token
    after next. Training adds its loss (denser signal per token). Generation uses it as a
    built-in draft model: each step feeds [token, draft] and keeps the draft when the
    main model agrees (speculative decoding), giving up to 2 tokens per forward pass with
    the same output distribution as ordinary decoding.

The Mamba-3 mixer follows demo/tiny_mamba3.py (exponential-trapezoidal update, complex
state via data-dependent rotations of B and C, BCNorm with biases, heavy-tailed A).
Additions here: a chunked parallel scan (memory O(T * chunk) instead of O(T^2)) that can
start from a cached state, a Mamba-2-style gated RMSNorm before out_proj for training
stability, and state snapshots so speculative decoding can roll back a rejected token.
"""

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FlashConfig:
    vocab_size: int = 16384
    hidden_size: int = 768
    layer_pattern: str = "MMMAMMMA"  # M = Mamba-3 layer, A = MLA attention layer
    intermediate_size: int = 2048  # SwiGLU hidden size
    # Mamba-3
    d_state: int = 64
    expand: int = 2
    mamba_head_dim: int = 128
    rope_fraction: float = 0.5  # fraction of state dims rotated (complex-valued state)
    chunk_size: int = 64  # parallel-scan chunk length
    A_floor: float = 1e-4
    # MLA
    num_heads: int = 8
    qk_nope_dim: int = 64
    qk_rope_dim: int = 32
    v_head_dim: int = 64
    kv_latent_dim: int = 128
    rope_theta: float = 1e6
    max_position: int = 32768
    # Multi-token prediction
    mtp: bool = True
    mtp_weight: float = 0.3
    # Misc
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0

    def to_dict(self):
        return asdict(self)


# Inputs of at most this many new tokens use the step-by-step decode paths (Mamba recurrence,
# MLA weight absorption); longer ones use the parallel paths. 0 = always parallel.
RECURRENT_MAX_T = 4
ABSORB_MAX_T = 4


# ---------------------------------------------------------------------------
# Basic layers
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x if x.dtype == torch.float64 else x.float()
        return F.rms_norm(xf, (xf.shape[-1],), self.weight.to(xf.dtype), self.eps).type_as(x)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def rope_cache(dim, length, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    ang = torch.outer(torch.arange(length).float(), inv_freq)
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return (x * cos + torch.cat([-x2, x1], dim=-1) * sin).to(x.dtype)


def weight_of(linear):
    """Float weight of a Linear, also when it has been dynamically quantized to int8."""
    w = linear.weight
    w = w() if callable(w) else w
    return w.dequantize() if w.is_quantized else w


# ---------------------------------------------------------------------------
# Mamba-3 mixer
# ---------------------------------------------------------------------------
def heavy_tail(x):
    """1 + x for x >= 0, 1 / (1 - x) for x < 0 (Mamba-3's activation for -A)."""
    return F.relu(x) + torch.reciprocal(1 - x.clamp(max=0))


def rotate_pairs(v, angles):
    """Rotate dimension pairs (2i, 2i+1) of v by angles[..., i]; the rest stay as they are."""
    n = angles.shape[-1]
    if v.device.type == "cpu" and v.dtype in (torch.float32, torch.float64):  # complex multiply: fewest ops
        pairs = torch.view_as_complex(v[..., : 2 * n].unflatten(-1, (n, 2)).contiguous())
        rotated = torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)).flatten(-2)
    else:  # real arithmetic (complex tensors on MPS gave wrong results)
        v0, v1 = v[..., : 2 * n].unflatten(-1, (n, 2)).unbind(-1)
        cos, sin = angles.cos(), angles.sin()
        rotated = torch.stack([v0 * cos - v1 * sin, v0 * sin + v1 * cos], dim=-1).flatten(-2)
    return torch.cat([rotated, v[..., 2 * n:]], dim=-1)


def running_sum(x, dim):
    """cumsum, but as an explicit running sum when the dimension is short and x is not on the
    CPU: inside the model's decode step on Apple MPS, torch.cumsum over 1-4 tokens returned
    wrong values and overwrote neighbouring memory (seen with torch 2.15)."""
    if x.device.type == "cpu" or x.shape[dim] > 16:
        return x.cumsum(dim)
    acc, out = None, []
    for v in x.unbind(dim):
        acc = v if acc is None else acc + v
        out.append(acc)
    return torch.stack(out, dim)


class MambaState:
    """Recurrent state of one Mamba-3 layer for a batch of sequences:
        h      (B, H, P, N)  the SSM state
        k, x   (B, H, N), (B, H, P)  previous token's rotated B and input (trapezoid term)
        angle  (B, H, n_angles)      accumulated rotation
    `history` keeps the states after each token of the last small decode call, so that
    speculative decoding can drop rejected tokens."""

    def __init__(self):
        self.h = self.k = self.x = self.angle = None
        self.history = []

    def set(self, h, k, x, angle):
        # own, contiguous copies: views into temporaries kept across calls were corrupted on MPS
        self.h, self.k, self.x, self.angle = (t.contiguous() for t in (h, k, x, angle))

    def rollback(self, n):
        if n:
            self.set(*self.history[-1 - n])
            self.history = self.history[:-n]


class Mamba3Mixer(nn.Module):
    def __init__(self, cfg: FlashConfig):
        super().__init__()
        d = cfg.hidden_size
        self.d_inner = cfg.expand * d
        self.P, self.N = cfg.mamba_head_dim, cfg.d_state
        self.H = self.d_inner // self.P
        self.n_angles = int(self.N * cfg.rope_fraction) // 2
        self.chunk = cfg.chunk_size
        self.A_floor = cfg.A_floor
        H, N = self.H, self.N
        # one projection: [z, x, B, C, dt, A, lambda, angles]; B and C shared by all heads
        self.split = [self.d_inner, self.d_inner, N, N, H, H, H, self.n_angles]
        self.in_proj = nn.Linear(d, sum(self.split), bias=False)
        dt = torch.exp(torch.rand(H) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # softplus(dt_bias) = dt
        self.B_norm, self.C_norm = RMSNorm(N, 1e-5), RMSNorm(N, 1e-5)
        self.B_bias = nn.Parameter(torch.ones(H, N))
        self.C_bias = nn.Parameter(torch.ones(H, N))
        self.D = nn.Parameter(torch.ones(H))
        self.out_norm = RMSNorm(self.d_inner, cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.d_inner, d, bias=False)

    def project(self, u):
        """u: (B, T, d) -> per-token SSM quantities in float32, heads on axis 1."""
        ft = torch.float64 if u.dtype == torch.float64 else torch.float32  # scan in >= fp32
        z, x, Bp, Cp, dd_dt, dd_A, trap, theta = self.in_proj(u).to(ft).split(self.split, dim=-1)
        dt = F.softplus(dd_dt + self.dt_bias.to(ft))  # (B, T, H)
        A = (-heavy_tail(dd_A)).clamp(max=-self.A_floor)
        lam = torch.sigmoid(trap)
        d_angle = math.pi * torch.tanh(theta).unsqueeze(-2) * dt.unsqueeze(-1)  # (B, T, H, n)
        x = x.unflatten(-1, (self.H, self.P))
        Bm = self.B_norm(Bp).unsqueeze(-2) + self.B_bias.to(ft)  # (B, T, H, N)
        Cm = self.C_norm(Cp).unsqueeze(-2) + self.C_bias.to(ft)
        t = lambda v: v.transpose(1, 2).contiguous()  # (MPS computed wrong results on these strided views)
        return z, t(x), t(Bm), t(Cm), t(dt), t(A), t(lam), t(d_angle)

    def forward(self, u, state: MambaState = None):
        B_, T, _ = u.shape
        z, x, Bm, Cm, dt, A, lam, d_angle = self.project(u)
        if state is not None and state.h is not None and T <= RECURRENT_MAX_T:
            y = self._recurrent(x, Bm, Cm, dt, A, lam, d_angle, state)
        else:
            y = self._chunked(x, Bm, Cm, dt, A, lam, d_angle, state)
        y = y.transpose(1, 2).reshape(B_, T, self.d_inner)  # (B, T, d_inner)
        y = self.out_norm(y * F.silu(z))
        return self.out_proj(y.to(u.dtype))

    def _chunked(self, x, Bm, Cm, dt, A, lam, d_angle, state):
        """Parallel scan over the whole input, in chunks. x: (B, H, T, P); others (B, H, T, ...).
        Token s reaches output t >= s with weight
            decay(t, s) * (gamma_s                      if s == t
                           gamma_s + (1-lam_{s+1}) dt_{s+1}  if s < t)
        where decay(t, s) = exp(sum_{s<r<=t} dt_r A_r)."""
        Bsz, H, T, P = x.shape
        N, L = self.N, self.chunk
        has_prev = state is not None and state.h is not None
        angle0 = state.angle if has_prev else x.new_zeros(Bsz, H, self.n_angles)
        angle = angle0.unsqueeze(2) + running_sum(d_angle, 2)
        k, q = rotate_pairs(Bm, angle), rotate_pairs(Cm, angle)  # (B, H, T, N)
        la = dt * A
        gamma = lam * dt
        g = gamma + F.pad(dt[..., 1:] * (1 - lam[..., 1:]), (0, 1))
        h0 = x.new_zeros(Bsz, H, P, N)
        if has_prev:  # fold the previous token's trapezoid term into the start state
            c = ((1 - lam[..., 0]) * dt[..., 0])[..., None, None]
            h0 = state.h + c * state.x.unsqueeze(-1) * state.k.unsqueeze(-2)

        pad = (-T) % L
        if pad:
            p2 = lambda v: F.pad(v, (0, 0, 0, pad))
            x, k, q = p2(x), p2(k), p2(q)
            la, gamma, g = (F.pad(v, (0, pad)) for v in (la, gamma, g))
        nc = (T + pad) // L
        ch = lambda v: v.unflatten(2, (nc, L))
        x, k, q, la, gamma, g = map(ch, (x, k, q, la, gamma, g))
        cum = la.cumsum(-1)  # (B, H, nc, L)

        idx = torch.arange(L, device=x.device)
        causal = idx[:, None] >= idx[None, :]
        diag = idx[:, None] == idx[None, :]
        seg = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(~causal, float("-inf")).exp()
        coef = torch.where(diag, gamma.unsqueeze(-2), g.unsqueeze(-2)) * seg  # (B, H, nc, L, L)
        y = ((q @ k.transpose(-2, -1)) * coef) @ x  # intra-chunk, (B, H, nc, L, P)

        # states at chunk ends, carried from chunk to chunk
        w_end = (cum[..., -1:] - cum).exp() * g  # (B, H, nc, L)
        local = torch.einsum("bhcl,bhclp,bhcln->bhcpn", w_end, x, k)
        chunk_decay = cum[..., -1].exp()  # (B, H, nc)
        S, prev = h0, []
        for c in range(nc):
            prev.append(S)
            S = chunk_decay[:, :, c, None, None] * S + local[:, :, c]
        prev = torch.stack(prev, dim=2)  # (B, H, nc, P, N): state before each chunk
        y = y + torch.einsum("bhcln,bhcpn->bhclp", q, prev) * cum.exp().unsqueeze(-1)
        y = y.flatten(2, 3)[:, :, :T] + self.D.to(x.dtype)[:, None, None] * x.flatten(2, 3)[:, :, :T]

        if state is not None:
            last = lambda v: v.flatten(2, 3)[:, :, T - 1]
            state.set(S, last(k), last(x), torch.remainder(angle[:, :, -1], 2 * math.pi))
            state.history = [(state.h, state.k, state.x, state.angle)]
        return y.contiguous()

    def _recurrent(self, x, Bm, Cm, dt, A, lam, d_angle, state: MambaState):
        """Token-by-token update from the cached state (decoding, a few tokens).
        h_t = alpha_t h_{t-1} + [beta_t x_{t-1}, gamma_t x_t] @ [k_{t-1}; k_t]."""
        Bsz, H, n, P = x.shape
        N = self.N
        h, kp, xp, angle = state.h, state.k, state.x, state.angle
        state.history = [(h, kp, xp, angle)]
        angles = torch.remainder(angle.unsqueeze(2) + running_sum(d_angle, 2), 2 * math.pi)  # (B, H, n, a)
        k_all, q_all = rotate_pairs(Bm, angles), rotate_pairs(Cm, angles)  # (B, H, n, N)
        alpha = torch.exp(dt * A)
        beta, gamma = alpha * dt * (1 - lam), lam * dt  # (B, H, n)
        D = self.D.to(x.dtype)[:, None]
        ys = []
        for i in range(n):
            k, xi = k_all[:, :, i], x[:, :, i]
            X2 = torch.stack([xp * beta[:, :, i, None], xi * gamma[:, :, i, None]], dim=-1)  # (B, H, P, 2)
            K2 = torch.stack([kp, k], dim=-2)  # (B, H, 2, N)
            h = h * alpha[:, :, i, None, None] + X2 @ K2  # (B, H, P, N)
            ys.append((h @ q_all[:, :, i, :, None].contiguous()).squeeze(-1) + D * xi)
            kp, xp = k, xi
            state.history.append((h, kp.contiguous(), xp.contiguous(), angles[:, :, i].contiguous()))
        state.set(h, kp, xp, angles[:, :, -1])
        return torch.stack(ys, dim=2)  # (B, H, n, P)


# ---------------------------------------------------------------------------
# Multi-head latent attention
# ---------------------------------------------------------------------------
class LatentCache:
    """Per-token latent (kv_latent_dim) + shared RoPE key (qk_rope_dim), preallocated and
    grown by doubling, so appending a token never copies the whole cache."""

    def __init__(self):
        self.buf, self.len = None, 0

    def append(self, entry):  # entry: (B, n, D)
        B, n, D = entry.shape
        if self.buf is None or self.len + n > self.buf.shape[1]:
            cap = max(256, 2 * (self.len + n))
            new = entry.new_zeros(B, cap, D)
            if self.buf is not None:
                new[:, : self.len] = self.buf[:, : self.len]
            self.buf = new
        self.buf[:, self.len: self.len + n] = entry
        self.len += n
        return self.buf[:, : self.len]

    def rollback(self, n):
        self.len -= n


class MLA(nn.Module):
    def __init__(self, cfg: FlashConfig):
        super().__init__()
        self.H, self.Dn, self.Dr, self.Dv, self.Dc = (cfg.num_heads, cfg.qk_nope_dim, cfg.qk_rope_dim,
                                                      cfg.v_head_dim, cfg.kv_latent_dim)
        d = cfg.hidden_size
        self.q_proj = nn.Linear(d, self.H * (self.Dn + self.Dr), bias=False)
        self.kv_down = nn.Linear(d, self.Dc + self.Dr, bias=False)
        self.kv_norm = RMSNorm(self.Dc, cfg.rms_norm_eps)
        self.kv_up = nn.Linear(self.Dc, self.H * (self.Dn + self.Dv), bias=False)
        self.o_proj = nn.Linear(self.H * self.Dv, d, bias=False)
        self.scale = 1 / math.sqrt(self.Dn + self.Dr)

    def forward(self, x, cos, sin, cache: LatentCache = None):
        B, T, _ = x.shape
        H, Dn, Dr, Dv, Dc = self.H, self.Dn, self.Dr, self.Dv, self.Dc
        q = self.q_proj(x).view(B, T, H, Dn + Dr)
        q_nope, q_rope = q.split([Dn, Dr], dim=-1)
        q_rope = apply_rope(q_rope, cos[:, None], sin[:, None])
        c, kr = self.kv_down(x).split([Dc, Dr], dim=-1)
        entry = torch.cat([self.kv_norm(c), apply_rope(kr, cos, sin)], dim=-1)  # (B, T, Dc + Dr)
        past = cache.len if cache is not None else 0
        if cache is not None:
            entry = cache.append(entry)
        lat, kr = entry.split([Dc, Dr], dim=-1)  # (B, S, Dc), (B, S, Dr)
        S = lat.shape[1]

        if past == 0 or T > ABSORB_MAX_T:  # training / prefill: expand latents to per-head K and V
            k_nope, v = self.kv_up(lat).view(B, S, H, Dn + Dv).split([Dn, Dv], dim=-1)
            k = torch.cat([k_nope, kr.unsqueeze(2).expand(B, S, H, Dr)], dim=-1).transpose(1, 2)
            qf = torch.cat([q_nope, q_rope], dim=-1).transpose(1, 2)
            if past == 0:
                out = F.scaled_dot_product_attention(qf, k, v.transpose(1, 2), is_causal=True)
            else:  # new queries see all cached tokens and the new ones up to themselves
                pos = torch.arange(S, device=x.device)
                mask = pos[None, :] <= pos[S - T:, None]
                out = F.scaled_dot_product_attention(qf, k, v.transpose(1, 2), attn_mask=mask)
            out = out.transpose(1, 2)  # (B, T, H, Dv)
        else:  # decoding: absorb kv_up into the query and the output, attend over latents
            w = self._absorbed(q.dtype)
            q_lat = torch.einsum("bthd,hdc->bhtc", q_nope, w[:, :Dn])  # (B, H, T, Dc)
            scores = q_lat @ lat.unsqueeze(1).transpose(-2, -1) + q_rope.transpose(1, 2) @ kr.unsqueeze(1).transpose(-2, -1)
            scores = scores.float() * self.scale
            if T > 1:
                pos = torch.arange(S, device=x.device)
                scores = scores.masked_fill(pos[None, :] > pos[S - T:, None], float("-inf"))
            att = scores.softmax(-1).to(lat.dtype)
            ctx = att @ lat.unsqueeze(1)  # (B, H, T, Dc)
            out = torch.einsum("bhtc,hvc->bthv", ctx, w[:, Dn:])
        return self.o_proj(out.reshape(B, T, H * Dv))

    def _absorbed(self, dtype):
        """kv_up weight as (H, Dn + Dv, Dc), cached between decode steps (dequantized once
        if int8); the cache is dropped whenever the module is put in training mode."""
        w = getattr(self, "_w_cache", None)
        if w is None or w.dtype != dtype or self.training:
            w = weight_of(self.kv_up).view(self.H, self.Dn + self.Dv, self.Dc).to(dtype)
            self._w_cache = None if self.training else w
        return w

    def train(self, mode=True):
        self._w_cache = None
        return super().train(mode)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, cfg: FlashConfig, kind: str):
        super().__init__()
        self.kind = kind
        self.mixer_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mixer = Mamba3Mixer(cfg) if kind == "M" else MLA(cfg)
        self.mlp_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x, cos, sin, cache=None):
        h = self.mixer_norm(x)
        x = x + (self.mixer(h, cache) if self.kind == "M" else self.mixer(h, cos, sin, cache))
        return x + self.mlp(self.mlp_norm(x))


class MTP(nn.Module):
    """From the hidden state at t and the embedding of token t+1, predict token t+2.
    Stateless (no sequence mixer), so drafting costs one small MLP per token."""

    def __init__(self, cfg: FlashConfig):
        super().__init__()
        d = cfg.hidden_size
        self.norm_h, self.norm_e = RMSNorm(d, cfg.rms_norm_eps), RMSNorm(d, cfg.rms_norm_eps)
        self.proj = nn.Linear(2 * d, d, bias=False)
        self.mlp_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.mlp = SwiGLU(d, cfg.intermediate_size)
        self.norm = RMSNorm(d, cfg.rms_norm_eps)

    def forward(self, h, next_emb):
        x = self.proj(torch.cat([self.norm_h(h), self.norm_e(next_emb)], dim=-1))
        x = x + self.mlp(self.mlp_norm(x))
        return self.norm(x)


class Cache:
    def __init__(self, model):
        self.layers = [MambaState() if b.kind == "M" else LatentCache() for b in model.layers]
        self.pos = 0

    def rollback(self, n):
        for c in self.layers:
            c.rollback(n)
        self.pos -= n


class MiniMindFlash(nn.Module):
    def __init__(self, cfg: FlashConfig):
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Block(cfg, k) for k in cfg.layer_pattern)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.mtp = MTP(cfg) if cfg.mtp else None
        cos, sin = rope_cache(cfg.qk_rope_dim, cfg.max_position, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():  # scale residual-branch outputs (GPT-2 style)
            if n.endswith(("out_proj.weight", "o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * len(cfg.layer_pattern)))
        self.last_stats = {}

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        mtp = sum(p.numel() for p in self.mtp.parameters()) if self.mtp is not None else 0
        return total, total - mtp

    # -- forward -----------------------------------------------------------
    def hidden(self, input_ids, cache: Cache = None):
        T = input_ids.shape[1]
        p0 = cache.pos if cache is not None else 0
        cos, sin = self.rope_cos[p0: p0 + T], self.rope_sin[p0: p0 + T]
        x = self.embed_tokens(input_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache.layers[i] if cache is not None else None)
        if cache is not None:
            cache.pos += T
        return x

    def forward(self, input_ids, labels=None, cache: Cache = None, logits_to_keep=0):
        """labels are aligned with input_ids (shifted inside), -100 = ignored, as in MiniMind."""
        h = self.hidden(input_ids, cache)
        if labels is None:
            keep = slice(-logits_to_keep, None) if logits_to_keep else slice(None)
            return {"logits": self.lm_head(self.norm(h[:, keep])), "hidden": h}
        ce = F.cross_entropy(self.lm_head(self.norm(h[:, :-1])).flatten(0, 1).float(),
                             labels[:, 1:].flatten(), ignore_index=-100)
        out = {"loss": ce, "ce": ce}
        if self.mtp is not None and self.config.mtp_weight > 0 and input_ids.shape[1] > 2:
            # position t: hidden h_t + token t+1 (from the input) -> token t+2
            m = self.mtp(h[:, :-2], self.embed_tokens(input_ids[:, 1:-1]))
            mtp_ce = F.cross_entropy(self.lm_head(m).flatten(0, 1).float(), labels[:, 2:].flatten(), ignore_index=-100)
            out["mtp_ce"] = mtp_ce
            out["loss"] = ce + self.config.mtp_weight * mtp_ce
        return out

    # -- generation --------------------------------------------------------
    @staticmethod
    def _probs(logits, seen, temperature, top_k, top_p, repetition_penalty, do_sample):
        logits = logits.float().clone()
        if repetition_penalty != 1.0 and seen is not None:
            s = logits[seen]
            logits[seen] = torch.where(s > 0, s / repetition_penalty, s * repetition_penalty)
        if not do_sample:
            return F.one_hot(logits.argmax(), logits.shape[-1]).float()
        logits = logits / temperature
        if top_k and top_k > 0:
            kth = torch.topk(logits, min(top_k, logits.shape[-1]))[0][-1]
            logits[logits < kth] = -float("inf")
        if top_p < 1.0:
            sl, si = torch.sort(logits, descending=True)
            cum = sl.softmax(-1).cumsum(-1)
            drop = cum - sl.softmax(-1) > top_p  # keep the smallest set with mass >= top_p
            logits[si[drop]] = -float("inf")
        return logits.softmax(-1)

    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=512, temperature=0.85, top_p=0.85,
                 top_k=50, eos_token_id=2, streamer=None, do_sample=True, repetition_penalty=1.0,
                 speculative=True, **kwargs):
        """Batch size 1. With speculative=True (and a trained MTP module) each step feeds the last
        token plus an MTP draft and keeps the draft if accepted (speculative sampling: the
        output distribution is unchanged)."""
        ids = kwargs.pop("input_ids", inputs)
        assert ids.shape[0] == 1, "generate() supports batch size 1"
        # only with a trained MTP module (pretraining with mtp_weight 0 leaves it untrained)
        if self.mtp is None or self.config.mtp_weight <= 0:
            speculative = False
        # on CPU in fp32, Accelerate's 2-row matmuls are so slow that drafting loses (int8 and MPS gain)
        # (speculative="always" forces it, e.g. for tests)
        if speculative is True and ids.device.type == "cpu" and not callable(getattr(self.lm_head, "weight", None)):
            speculative = False
        gen = list(ids[0].tolist())
        prompt_len = len(gen)
        if streamer:
            streamer.put(ids.cpu())
        # sampling runs on the CPU: one small vector per token, and on MPS it avoids dozens of tiny
        # kernel launches per step (and MPS indexing quirks that gave intermittent NaN probabilities)
        probs = lambda lg, extra=(): self._probs(lg.float().cpu(), torch.tensor(gen + list(extra)),
                                                temperature, top_k, top_p, repetition_penalty, do_sample)
        draw = lambda p: int(torch.multinomial(p, 1)) if do_sample else int(p.argmax())

        cache = Cache(self)
        out = self(ids, cache=cache, logits_to_keep=1)
        h_last = out["hidden"][:, -1:]
        tok = draw(probs(out["logits"][0, -1]))
        steps = accepted = 0

        def emit(t):
            gen.append(t)
            if streamer:
                streamer.put(torch.tensor([t]))
            return (eos_token_id is not None and t == eos_token_id) or len(gen) - prompt_len >= max_new_tokens

        done = emit(tok)
        while not done:
            steps += 1
            if not speculative:
                out = self(torch.tensor([[tok]], device=ids.device), cache=cache)
                h_last = out["hidden"][:, -1:]
                tok = draw(probs(out["logits"][0, -1]))
                done = emit(tok)
                continue
            # draft token after `tok` with the MTP head
            tok_t = torch.tensor([[tok]], device=ids.device)
            q = probs(self.lm_head(self.mtp(h_last, self.embed_tokens(tok_t)))[0, -1])
            d = draw(q)
            out = self(torch.tensor([[tok, d]], device=ids.device), cache=cache)
            p1 = probs(out["logits"][0, 0])
            ratio = (p1[d] / q[d].clamp_min(1e-12)).item()
            if (ratio >= 1.0) or (do_sample and torch.rand(()).item() < ratio):
                accepted += 1
                if emit(d):
                    break
                h_last = out["hidden"][:, 1:2]
                tok = draw(probs(out["logits"][0, 1]))
            else:
                cache.rollback(1)
                h_last = out["hidden"][:, 0:1]
                resid = (p1 - q).clamp_min(0)
                tok = draw(resid / resid.sum() if resid.sum() > 0 else p1)
            done = emit(tok)
        if streamer:
            streamer.end()
        new = len(gen) - prompt_len
        self.last_stats = {"new_tokens": new, "forward_passes": steps + 1,
                           "draft_acceptance": accepted / steps if speculative and steps else None}
        return torch.tensor([gen], device=ids.device)


def quantize_int8(model):
    """Dynamic int8 quantization of every Linear layer, for CPU inference: weights take 4x
    less RAM and matmuls run faster. On Apple's Accelerate BLAS it also avoids a very slow
    fp32 path for 2-row matmuls, which speculative decoding uses. Embeddings stay float."""
    import warnings
    engines = torch.backends.quantized.supported_engines
    torch.backends.quantized.engine = "qnnpack" if "qnnpack" in engines else engines[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.ao.quantization.quantize_dynamic(model.cpu().float(), {nn.Linear}, dtype=torch.qint8)


def load_flash(path, device="cpu", int8=False):
    """Load a checkpoint saved by trainer/train_flash.py: {'config': dict, 'model': state_dict}."""
    ck = torch.load(path, map_location="cpu")
    model = MiniMindFlash(FlashConfig(**ck["config"]))
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=True)
    model.eval()
    return quantize_int8(model) if int8 else model.to(device)


if __name__ == "__main__":
    m = MiniMindFlash(FlashConfig())
    total, infer = m.param_counts()
    print(f"params: {total / 1e6:.2f}M total, {infer / 1e6:.2f}M used at inference (without MTP)")
