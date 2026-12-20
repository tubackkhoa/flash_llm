"""
MiniMind-Flash on Apple silicon with MLX: fast generation, plus the whole-sequence path
(cache None) that trainer/train_flash_mlx.py trains through.

Same model and checkpoints as model/model_flash.py, rewritten so that one generated token is one
compiled MLX graph on the GPU: the Mamba-3 recurrence, the MLA latent-cache attention, sampling
(temperature / top-k / top-p / repetition penalty) and MTP speculative decoding all run on the
device, and the host only reads the finished tokens. Speculative decoding is branch-free: the
accept/reject decision picks between the two candidate states with mx.where instead of rolling
back on the host, so the next step can be queued before the current one is read.

    from model.model_flash_mlx import load_flash_mlx
    model = load_flash_mlx("out/flash_sft_small.pth", dtype="float16")   # or bits=4 / bits=8
    ids = model.generate(prompt_ids, max_new_tokens=200, temperature=0.8, top_p=0.9)
"""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

RECURRENT_MAX_T = 4  # inputs of at most this many tokens use the decode paths


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight.astype(x.dtype), self.eps)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def merge(self):
        """One matmul for gate and up (fewer kernel launches per token)."""
        w = mx.concatenate([self.gate_proj.weight, self.up_proj.weight], axis=0)
        self.gate_up = nn.Linear(w.shape[1], w.shape[0], bias=False)
        self.gate_up.weight = w
        del self["gate_proj"], self["up_proj"]

    def __call__(self, x):
        if "gate_up" in self:
            g, u = mx.split(self.gate_up(x), 2, axis=-1)
            return self.down_proj(nn.silu(g) * u)
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def rotate_pairs(v, angles):
    """Rotate dimension pairs (2i, 2i+1) of v by angles[..., i]; the rest stay as they are."""
    n = angles.shape[-1]
    v0, v1 = v[..., 0:2 * n:2], v[..., 1:2 * n:2]
    c, s = mx.cos(angles), mx.sin(angles)
    rot = mx.stack([v0 * c - v1 * s, v0 * s + v1 * c], axis=-1).reshape(*v.shape[:-1], 2 * n)
    return mx.concatenate([rot, v[..., 2 * n:]], axis=-1)


MAMBA_STEP_SOURCE = """
    // one threadgroup per head, one thread per head channel p (owns row h[p, :] of the state)
    uint hh = threadgroup_position_in_grid.x;
    uint pp = thread_position_in_threadgroup.x;
    uint tid = hh * P_ + pp;
    threadgroup float ks[N_];
    threadgroup float qs[N_];
    threadgroup float kps[N_];
    threadgroup float ang[NA_];
    if (pp < N_) kps[pp] = k0[hh * N_ + pp];
    if (pp < NA_) ang[pp] = a0[hh * NA_ + pp];
    float hrow[N_];
    for (uint n = 0; n < N_; n++) hrow[n] = h0[tid * N_ + n];
    float xp = x0[tid];
    float dtb = dt_bias[hh];
    float Dh = Dp[hh];
    for (int t = 0; t < NT; t++) {
        uint base = t * TOT_;
        float u = (float)proj[base + OFF_DT_ + hh] + dtb;
        float dt = metal::max(u, 0.0f) + metal::log(1.0f + metal::exp(-metal::abs(u)));  // softplus
        float dA = (float)proj[base + OFF_A_ + hh];
        float A = metal::min(-(metal::max(dA, 0.0f) + 1.0f / (1.0f - metal::min(dA, 0.0f))), -A_FLOOR_);
        float lam = 1.0f / (1.0f + metal::exp(-(float)proj[base + OFF_L_ + hh]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pp < N_) {  // BCNorm + per-head bias
            float sb = 0.0f, sc = 0.0f;
            for (uint n = 0; n < N_; n++) {
                float b = (float)proj[base + OFF_B_ + n]; sb += b * b;
                float c = (float)proj[base + OFF_C_ + n]; sc += c * c;
            }
            float rb = metal::rsqrt(sb / N_ + 1e-5f), rc = metal::rsqrt(sc / N_ + 1e-5f);
            ks[pp] = (float)proj[base + OFF_B_ + pp] * rb * Bw[pp] + Bb[hh * N_ + pp];
            qs[pp] = (float)proj[base + OFF_C_ + pp] * rc * Cw[pp] + Cb[hh * N_ + pp];
        }
        if (pp < NA_) {  // accumulated rotation angle, kept in [0, 2 pi)
            float a = ang[pp] + M_PI_F * metal::tanh((float)proj[base + OFF_TH_ + pp]) * dt;
            ang[pp] = a - TWO_PI_ * metal::floor(a / TWO_PI_);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pp < NA_) {  // rotate dimension pairs of B and C (complex-valued state)
            float c = metal::cos(ang[pp]), s = metal::sin(ang[pp]);
            float b0 = ks[2 * pp], b1 = ks[2 * pp + 1];
            ks[2 * pp] = b0 * c - b1 * s; ks[2 * pp + 1] = b0 * s + b1 * c;
            float c0 = qs[2 * pp], c1 = qs[2 * pp + 1];
            qs[2 * pp] = c0 * c - c1 * s; qs[2 * pp + 1] = c0 * s + c1 * c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float alpha = metal::exp(dt * A);
        float xi = (float)proj[base + OFF_X_ + tid];
        float cb = xp * alpha * dt * (1.0f - lam), cg = xi * lam * dt;  // trapezoid weights
        float acc = 0.0f;
        for (uint n = 0; n < N_; n++) {
            float hv = hrow[n] * alpha + cb * kps[n] + cg * ks[n];
            hrow[n] = hv;
            acc += hv * qs[n];
        }
        float z = (float)proj[base + OFF_Z_ + tid];
        y[t * DI_ + tid] = (acc + Dh * xi) * z / (1.0f + metal::exp(-z));  // gated by silu(z)
        for (uint n = 0; n < N_; n++) hout[(t * DI_ + tid) * N_ + n] = hrow[n];
        xout[t * DI_ + tid] = xi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pp < N_) { kps[pp] = ks[pp]; kout[(t * H_ + hh) * N_ + pp] = ks[pp]; }
        if (pp < NA_) aout[(t * H_ + hh) * NA_ + pp] = ang[pp];
        xp = xi;
    }
"""


def mamba_step_kernel(mixer):
    """Fused Metal kernel for Mamba-3 decoding: everything between in_proj and out_norm (dt, A,
    lambda, BCNorm, rotations, trapezoid state update, readout, silu gate) for a few tokens, in
    one launch instead of dozens of small ones."""
    m = mixer
    sizes = [m.di, m.di, m.N, m.N, m.H, m.H, m.H, m.na]
    offs = [0] + [int(v) for v in np.cumsum(sizes)[:-1]]
    consts = dict(P_=m.P, N_=m.N, H_=m.H, NA_=m.na, DI_=m.di, TOT_=sum(sizes), OFF_Z_=offs[0], OFF_X_=offs[1],
                  OFF_B_=offs[2], OFF_C_=offs[3], OFF_DT_=offs[4], OFF_A_=offs[5], OFF_L_=offs[6], OFF_TH_=offs[7])
    header = "".join(f"#define {k} {v}\n" for k, v in consts.items())
    header += f"#define A_FLOOR_ {float(m.A_floor)!r}f\n#define TWO_PI_ {2 * math.pi!r}f\n"
    return mx.fast.metal_kernel(
        name=f"mamba3_step_{m.H}_{m.P}_{m.N}_{m.na}",
        input_names=["proj", "h0", "k0", "x0", "a0", "dt_bias", "Bw", "Cw", "Bb", "Cb", "Dp"],
        output_names=["y", "hout", "kout", "xout", "aout"],
        header=header, source=MAMBA_STEP_SOURCE)


class Mamba3Mixer(nn.Module):
    """State of one layer: (h (B,H,P,N), k (B,H,N), x (B,H,P), angle (B,H,n_angles))."""

    def use_fused_kernel(self):
        """Decode with the fused Metal kernel (batch size 1); call after loading the weights."""
        f = lambda v: v.astype(mx.float32)
        # kept outside the module's parameter tree (plain attribute)
        object.__setattr__(self, "fused", (mamba_step_kernel(self), f(self.dt_bias), f(self.B_norm.weight), f(self.C_norm.weight),
                      f(self.B_bias), f(self.C_bias), f(self.D)))

    def _fused_step(self, u, state):
        kernel, dtb, Bw, Cw, Bb, Cb, D = self.fused
        proj = self.in_proj(u)
        T, H, P, N, na = u.shape[1], self.H, self.P, self.N, self.na
        y, hs, ks, xs, angs = kernel(
            inputs=[proj, *state, dtb, Bw, Cw, Bb, Cb, D], template=[("NT", T)],
            grid=(H * P, 1, 1), threadgroup=(P, 1, 1),
            output_shapes=[(1, T, self.di), (T, H, P, N), (T, H, N), (T, H, P), (T, H, na)],
            output_dtypes=[mx.float32] * 5)
        states = [(hs[t:t + 1], ks[t:t + 1], xs[t:t + 1], angs[t:t + 1]) for t in range(T)]
        return self.out_proj(self.out_norm(y).astype(u.dtype)), states

    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.di = c["expand"] * d
        self.P, self.N = c["mamba_head_dim"], c["d_state"]
        self.H = self.di // self.P
        self.na = int(self.N * c["rope_fraction"]) // 2
        self.L, self.A_floor = c["chunk_size"], c["A_floor"]
        H, N = self.H, self.N
        sizes = [self.di, self.di, N, N, H, H, H, self.na]
        self.cuts = tuple(int(v) for v in np.cumsum(sizes)[:-1])
        self.in_proj = nn.Linear(d, sum(sizes), bias=False)
        self.dt_bias = mx.zeros((H,))
        self.B_norm, self.C_norm = RMSNorm(N, 1e-5), RMSNorm(N, 1e-5)
        self.B_bias, self.C_bias = mx.zeros((H, N)), mx.zeros((H, N))
        self.D = mx.zeros((H,))
        self.out_norm = RMSNorm(self.di, c["rms_norm_eps"])
        self.out_proj = nn.Linear(self.di, d, bias=False)

    def project(self, u):
        f = mx.float32  # the scan always runs in fp32
        z, x, Bp, Cp, ddt, dA, trap, th = mx.split(self.in_proj(u).astype(f), self.cuts, axis=-1)
        dt = mx.logaddexp(ddt + self.dt_bias.astype(f), 0.0)  # softplus
        A = mx.minimum(-(mx.maximum(dA, 0) + 1 / (1 - mx.minimum(dA, 0))), -self.A_floor)
        lam = mx.sigmoid(trap)
        d_angle = math.pi * mx.tanh(th)[..., None, :] * dt[..., None]  # (B, T, H, na)
        B_, T = u.shape[:2]
        x = x.reshape(B_, T, self.H, self.P)
        Bm = self.B_norm(Bp)[..., None, :] + self.B_bias.astype(f)  # (B, T, H, N)
        Cm = self.C_norm(Cp)[..., None, :] + self.C_bias.astype(f)
        t = lambda v: v.swapaxes(1, 2)
        return z, t(x), t(Bm), t(Cm), t(dt), t(A), t(lam), t(d_angle)

    def __call__(self, u, state):
        """Returns the output and the list of states after each input token (only the last one
        for the parallel path)."""
        B_, T, _ = u.shape
        if state is not None and T <= RECURRENT_MAX_T and B_ == 1 and getattr(self, "fused", None):
            return self._fused_step(u, state)
        z, x, Bm, Cm, dt, A, lam, d_angle = self.project(u)
        if state is not None and T <= RECURRENT_MAX_T:
            y, states = self._recurrent(x, Bm, Cm, dt, A, lam, d_angle, state)
        else:
            y, states = self._chunked(x, Bm, Cm, dt, A, lam, d_angle, state)
        y = y.swapaxes(1, 2).reshape(B_, T, self.di)
        y = self.out_norm(y * nn.silu(z))
        return self.out_proj(y.astype(u.dtype)), states

    def _recurrent(self, x, Bm, Cm, dt, A, lam, d_angle, state):
        h, kp, xp, angle = state
        alpha = mx.exp(dt * A)
        beta, gamma = alpha * dt * (1 - lam), lam * dt  # (B, H, T)
        D = self.D.astype(mx.float32)[:, None]
        ys, states = [], []
        for i in range(x.shape[2]):
            angle = mx.remainder(angle + d_angle[:, :, i], 2 * math.pi)
            k, q, xi = rotate_pairs(Bm[:, :, i], angle), rotate_pairs(Cm[:, :, i], angle), x[:, :, i]
            h = (h * alpha[:, :, i, None, None]
                 + (xp * beta[:, :, i, None])[..., None] * kp[..., None, :]
                 + (xi * gamma[:, :, i, None])[..., None] * k[..., None, :])
            ys.append((h @ q[..., None])[..., 0] + D * xi)
            kp, xp = k, xi
            states.append((h, kp, xp, angle))
        return mx.stack(ys, axis=2), states

    def _chunked(self, x, Bm, Cm, dt, A, lam, d_angle, state):
        """Parallel scan in chunks (prompt processing); see model_flash.Mamba3Mixer._chunked."""
        Bsz, H, T, P = x.shape
        N, L = self.N, self.L
        if state is None:
            h0 = mx.zeros((Bsz, H, P, N))
            angle0 = mx.zeros((Bsz, H, self.na))
        else:
            hs, ks, xs, angle0 = state
            c = ((1 - lam[..., 0]) * dt[..., 0])[..., None, None]
            h0 = hs + c * xs[..., None] * ks[..., None, :]
        angle = angle0[:, :, None] + mx.cumsum(d_angle, axis=2)
        k, q = rotate_pairs(Bm, angle), rotate_pairs(Cm, angle)
        la, gamma = dt * A, lam * dt
        g = gamma + mx.pad(dt[..., 1:] * (1 - lam[..., 1:]), [(0, 0), (0, 0), (0, 1)])
        pad = (-T) % L
        if pad:
            x, k, q = (mx.pad(v, [(0, 0), (0, 0), (0, pad), (0, 0)]) for v in (x, k, q))
            la, gamma, g = (mx.pad(v, [(0, 0), (0, 0), (0, pad)]) for v in (la, gamma, g))
        nc = (T + pad) // L
        ch = lambda v: v.reshape(Bsz, H, nc, L, *v.shape[3:])
        x, k, q, la, gamma, g = map(ch, (x, k, q, la, gamma, g))
        cum = mx.cumsum(la, axis=-1)  # (B, H, nc, L)
        idx = mx.arange(L)
        causal, diag = idx[:, None] >= idx[None, :], idx[:, None] == idx[None, :]
        seg = mx.exp(mx.where(causal, cum[..., :, None] - cum[..., None, :], -mx.inf))
        coef = mx.where(diag, gamma[..., None, :], g[..., None, :]) * seg  # (B, H, nc, L, L)
        y = ((q @ k.swapaxes(-1, -2)) * coef) @ x  # (B, H, nc, L, P)
        w_end = mx.exp(cum[..., -1:] - cum) * g
        local = (x * w_end[..., None]).swapaxes(-1, -2) @ k  # (B, H, nc, P, N)
        decay = mx.exp(cum[..., -1])
        S, prev = h0, []
        for c in range(nc):
            prev.append(S)
            S = decay[:, :, c, None, None] * S + local[:, :, c]
        prev = mx.stack(prev, axis=2)
        y = y + (q @ prev.swapaxes(-1, -2)) * mx.exp(cum)[..., None]
        flat = lambda v: v.reshape(Bsz, H, nc * L, *v.shape[4:])
        y = flat(y)[:, :, :T] + self.D.astype(mx.float32)[:, None, None] * flat(x)[:, :, :T]
        last = lambda v: flat(v)[:, :, T - 1]
        return y, [(S, last(k), last(x), mx.remainder(angle[:, :, -1], 2 * math.pi))]


class MLA(nn.Module):
    """Cache of one layer: a preallocated (B, capacity, kv_latent + rope) buffer; the valid
    length is the position counter, so dropping a rejected token only moves the position."""

    def __init__(self, c):
        super().__init__()
        self.H, self.Dn, self.Dr, self.Dv, self.Dc = (c["num_heads"], c["qk_nope_dim"], c["qk_rope_dim"],
                                                      c["v_head_dim"], c["kv_latent_dim"])
        d = c["hidden_size"]
        self.q_proj = nn.Linear(d, self.H * (self.Dn + self.Dr), bias=False)
        self.kv_down = nn.Linear(d, self.Dc + self.Dr, bias=False)
        self.kv_norm = RMSNorm(self.Dc, c["rms_norm_eps"])
        self.kv_up = nn.Linear(self.Dc, self.H * (self.Dn + self.Dv), bias=False)
        self.o_proj = nn.Linear(self.H * self.Dv, d, bias=False)
        self.scale = 1 / math.sqrt(self.Dn + self.Dr)
        self.theta = c["rope_theta"]

    def absorb(self):
        """kv_up as (H, Dn + Dv, Dc) for weight-absorbed decoding; call before quantizing."""
        self.w_abs = self.kv_up.weight.reshape(self.H, self.Dn + self.Dv, self.Dc)

    def merge(self):
        """One matmul for q_proj and kv_down (fewer kernel launches per token)."""
        w = mx.concatenate([self.q_proj.weight, self.kv_down.weight], axis=0)
        self.q_kv_down = nn.Linear(w.shape[1], w.shape[0], bias=False)
        self.q_kv_down.weight = w
        del self["q_proj"], self["kv_down"]

    def __call__(self, x, pos, buf):
        B, T, _ = x.shape
        H, Dn, Dr, Dv, Dc = self.H, self.Dn, self.Dr, self.Dv, self.Dc
        rope = lambda v: mx.fast.rope(v, Dr, traditional=False, base=self.theta, scale=1.0, offset=pos)
        if "q_kv_down" in self:
            q, ckr = mx.split(self.q_kv_down(x), [H * (Dn + Dr)], axis=-1)
        else:
            q, ckr = self.q_proj(x), self.kv_down(x)
        q = q.reshape(B, T, H, Dn + Dr).swapaxes(1, 2)  # (B, H, T, Dn + Dr)
        q_nope, q_rope = q[..., :Dn], rope(q[..., Dn:])
        if buf is None:  # training: the whole sequence, causal, no cache
            kv = self.kv_up(self.kv_norm(ckr[..., :Dc])).reshape(B, T, H, Dn + Dv).swapaxes(1, 2)
            kr = mx.broadcast_to(rope(ckr[:, None, :, Dc:]), (B, H, T, Dr))
            k = mx.concatenate([kv[..., :Dn], kr], axis=-1)
            out = mx.fast.scaled_dot_product_attention(mx.concatenate([q_nope, q_rope], axis=-1), k, kv[..., Dn:],
                                                       scale=self.scale, mask="causal")
            return self.o_proj(out.swapaxes(1, 2).reshape(B, T, H * Dv)), None
        entry = mx.concatenate([self.kv_norm(ckr[..., :Dc]), rope(ckr[:, None, :, Dc:])[:, 0]], axis=-1)
        start = mx.array([pos]) if isinstance(pos, int) else pos.reshape(1)
        buf = mx.slice_update(buf, entry.astype(buf.dtype), start, axes=(1,))
        S = pos + T if isinstance(pos, int) else buf.shape[1]  # prefill: only the filled part
        lat, kr = buf[:, :S, :Dc], buf[:, :S, Dc:]
        mask = mx.arange(S)[None, :] <= (pos + mx.arange(T))[:, None]  # (T, S)
        if T > RECURRENT_MAX_T:  # prompt: expand the latents to per-head keys and values
            kv = self.kv_up(lat).reshape(B, S, H, Dn + Dv).swapaxes(1, 2)
            k = mx.concatenate([kv[..., :Dn], mx.broadcast_to(kr[:, None], (B, H, S, Dr))], axis=-1)
            scores = mx.concatenate([q_nope, q_rope], axis=-1) @ k.swapaxes(-1, -2)
        else:  # decoding: attend over the latents with kv_up absorbed into query and output
            w = self.w_abs.astype(x.dtype)
            scores = (q_nope @ w[:, :Dn]) @ lat[:, None].swapaxes(-1, -2) + q_rope @ kr[:, None].swapaxes(-1, -2)
        scores = mx.where(mask, scores.astype(mx.float32) * self.scale, -mx.inf)
        att = mx.softmax(scores, axis=-1).astype(x.dtype)
        if T > RECURRENT_MAX_T:
            out = att @ kv[..., Dn:]
        else:
            out = (att @ lat[:, None]) @ w[:, Dn:].swapaxes(-1, -2)  # (B, H, T, Dv)
        return self.o_proj(out.swapaxes(1, 2).reshape(B, T, H * Dv)), buf


class Block(nn.Module):
    def __init__(self, c, kind):
        super().__init__()
        self.kind = kind
        self.mixer_norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.mixer = Mamba3Mixer(c) if kind == "M" else MLA(c)
        self.mlp_norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.mlp = SwiGLU(c["hidden_size"], c["intermediate_size"])

    def __call__(self, x, pos, cache):
        h = self.mixer_norm(x)
        o, cache = self.mixer(h, cache) if self.kind == "M" else self.mixer(h, pos, cache)
        x = x + o
        return x + self.mlp(self.mlp_norm(x)), cache


class MTP(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.norm_h, self.norm_e = RMSNorm(d, c["rms_norm_eps"]), RMSNorm(d, c["rms_norm_eps"])
        self.proj = nn.Linear(2 * d, d, bias=False)
        self.mlp_norm = RMSNorm(d, c["rms_norm_eps"])
        self.mlp = SwiGLU(d, c["intermediate_size"])
        self.norm = RMSNorm(d, c["rms_norm_eps"])

    def __call__(self, h, e):
        x = self.proj(mx.concatenate([self.norm_h(h), self.norm_e(e)], axis=-1))
        return self.norm(x + self.mlp(self.mlp_norm(x)))


def make_probs(temperature, top_k, top_p, repetition_penalty, do_sample):
    """logits (V,) float32, seen (V,) bool -> probabilities, as model_flash.MiniMindFlash._probs."""
    def probs(logits, seen):
        l = logits.astype(mx.float32)
        if repetition_penalty != 1.0:
            l = mx.where(seen, mx.where(l > 0, l / repetition_penalty, l * repetition_penalty), l)
        if not do_sample:
            return (mx.arange(l.shape[-1]) == mx.argmax(l)).astype(mx.float32)
        l = l / temperature
        if top_k and top_k > 0:
            top = mx.topk(l, min(top_k, l.shape[-1]))
            l = mx.where(l < mx.min(top), -mx.inf, l)
            cand = mx.sort(top)[::-1]
        else:
            cand = mx.sort(l)[::-1]
        if top_p < 1.0:
            p = mx.softmax(cand)
            drop = mx.cumsum(p) - p > top_p  # keep the smallest set with mass >= top_p
            l = mx.where(l < mx.min(mx.where(drop, mx.inf, cand)), -mx.inf, l)
        return mx.softmax(l)
    return probs


def make_sampler(temperature, top_k, top_p, repetition_penalty, do_sample):
    """Draws a token directly (same distribution as make_probs + draw), working on the top-k
    candidates only instead of full-vocabulary masks: for the plain (non-speculative) step."""
    probs = make_probs(temperature, top_k, top_p, repetition_penalty, do_sample)
    if not do_sample or not top_k or top_k <= 0:
        return lambda logits, seen: draw(probs(logits, seen), do_sample)

    def sample(logits, seen):
        l = logits.astype(mx.float32)
        if repetition_penalty != 1.0:
            l = mx.where(seen, mx.where(l > 0, l / repetition_penalty, l * repetition_penalty), l)
        k = min(top_k, l.shape[-1])
        idx = mx.argpartition(-l, k - 1)[:k]
        vals = l[idx] / temperature
        order = mx.argsort(-vals)
        idx, vals = idx[order], vals[order]
        if top_p < 1.0:
            p = mx.softmax(vals)
            vals = mx.where(mx.cumsum(p) - p > top_p, -mx.inf, vals)
        return idx[mx.random.categorical(vals)].reshape(1).astype(mx.int32)
    return sample


def draw(p, do_sample):
    return (mx.random.categorical(mx.log(p)) if do_sample else mx.argmax(p)).reshape(1).astype(mx.int32)


class FlashMLX(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = [Block(c, k) for k in c["layer_pattern"]]
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.mtp = MTP(c) if c.get("mtp", False) else None
        self.last_stats = {}

    def __call__(self, ids, pos, caches):
        """ids (B, T); caches: per layer, a Mamba state (or None) or an MLA buffer. Returns the
        hidden states and, per layer, the list of Mamba states after each token or the buffer."""
        x = self.embed_tokens(ids)
        new = []
        for layer, cache in zip(self.layers, caches):
            x, cache = layer(x, pos, cache)
            new.append(cache)
        return x, new

    def lm_head(self, h):
        return self.embed_tokens.as_linear(h)

    def logits(self, h):
        lg = self.lm_head(self.norm(h))
        ban = self.__dict__.get("_ban")
        return lg if ban is None else lg + ban

    def ban_tokens(self, ids):
        """Never generate these token ids (e.g. <think> for a model trained with thoughts as an
        extra task but run without them). Call before generate()."""
        V = self.c["vocab_size"]
        if ids:
            mask = np.zeros(V, dtype=np.float32)
            mask[list(ids)] = -np.inf
            self.__dict__["_ban"] = mx.array(mask)
        else:
            self.__dict__["_ban"] = None
        self.__dict__.pop("_compiled", None)

    # -- generation --------------------------------------------------------
    def _steps(self, key):
        """Compiled one-token and speculative steps for one sampling setting (cached)."""
        cache = self.__dict__.setdefault("_compiled", {})
        if key in cache:
            return cache[key]
        temperature, top_k, top_p, rep, do_sample = key
        probs = make_probs(temperature, top_k, top_p, rep, do_sample)
        sample = make_sampler(temperature, top_k, top_p, rep, do_sample)
        V = self.c["vocab_size"]
        onehot = lambda t: mx.arange(V) == t

        def step(tok, pos, caches, seen):
            h, new = self(tok[None], pos, caches)
            caches = [c[-1] if isinstance(c, list) else c for c in new]
            nt = sample(self.logits(h)[0, -1], seen)
            return nt, h, pos + 1, caches, seen | onehot(nt)

        def spec(tok, h_last, pos, caches, seen):
            q = probs(self.lm_head(self.mtp(h_last, self.embed_tokens(tok[None])))[0, -1], seen)
            d = draw(q, do_sample)
            h, new = self(mx.concatenate([tok, d])[None], pos, caches)
            lg = self.logits(h)[0]
            p1 = probs(lg[0], seen)
            p2 = probs(lg[1], seen | onehot(d))
            ratio = p1[d] / mx.maximum(q[d], 1e-12)
            acc = (ratio >= 1.0) | (mx.random.uniform(shape=(1,)) < ratio) if do_sample else ratio >= 1.0
            resid = mx.maximum(p1 - q, 0)
            rs = resid.sum()
            t_rej = draw(mx.where(rs > 0, resid / mx.maximum(rs, 1e-30), p1), do_sample)
            nt = mx.where(acc, draw(p2, do_sample), t_rej)
            out = []
            for c in new:  # keep the state after the draft if accepted, else after `tok`
                out.append(tuple(mx.where(acc, b, a) for a, b in zip(c[0], c[1])) if isinstance(c, list) else c)
            h_new = mx.where(acc, h[:, 1:2], h[:, 0:1])
            seen = seen | onehot(nt) | (onehot(d) & acc)
            return d, nt, acc, h_new, pos + 1 + acc.astype(mx.int32)[0], out, seen

        state = [mx.random.state]
        cache[key] = (mx.compile(step, inputs=state, outputs=state),
                      mx.compile(spec, inputs=state, outputs=state) if self.mtp is not None else None)
        return cache[key]

    def generate(self, ids, max_new_tokens=512, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2,
                 do_sample=True, repetition_penalty=1.0, speculative=True, stream=None):
        """ids: list or 1-D array of token ids (batch 1). Returns the prompt plus the new tokens.
        stream: optional callback, called with each new token id."""
        ids = [int(t) for t in np.asarray(ids).reshape(-1)]
        speculative = bool(speculative and self.mtp is not None and self.c.get("mtp_weight", 0) > 0)
        step, spec = self._steps((float(temperature), int(top_k or 0), float(top_p), float(repetition_penalty),
                                  bool(do_sample)))
        c = self.c
        cap = 256 * math.ceil((len(ids) + max_new_tokens + 4) / 256)
        dt = self.embed_tokens.weight.dtype if not hasattr(self.embed_tokens, "scales") else self.embed_tokens.scales.dtype
        caches = [None if b.kind == "M" else mx.zeros((1, cap, c["kv_latent_dim"] + c["qk_rope_dim"]), dt)
                  for b in self.layers]
        seen_np = np.zeros(c["vocab_size"], bool)
        seen_np[ids] = True
        probs = make_probs(temperature, top_k, top_p, repetition_penalty, do_sample)

        h, new = self(mx.array(ids)[None], 0, caches)  # prompt
        caches = [x[-1] if isinstance(x, list) else x for x in new]
        h_last = h[:, -1:]
        tok = draw(probs(self.logits(h_last)[0, -1], mx.array(seen_np)), do_sample)
        seen = mx.array(seen_np) | (mx.arange(c["vocab_size"]) == tok)
        pos = mx.array(len(ids), dtype=mx.int32)

        gen, steps, accepted = list(ids), 0, 0
        done = False

        def emit(t):
            gen.append(t)
            if stream:
                stream(t)
            return (eos_token_id is not None and t == eos_token_id) or len(gen) - len(ids) >= max_new_tokens

        def run(tok, h_last, pos, caches, seen):
            if speculative:
                d, nt, acc, h_last, pos, caches, seen = spec(tok, h_last, pos, caches, seen)
                return (d, nt, acc), (nt, h_last, pos, caches, seen)
            nt, h, pos, caches, seen = step(tok, pos, caches, seen)
            return (nt,), (nt, h, pos, caches, seen)

        mx.eval(tok)
        done = emit(tok.item())
        cur = run(tok, h_last, pos, caches, seen)
        mx.async_eval(cur[0])
        while not done:
            nxt = run(*cur[1])  # queue the next step before reading this one
            mx.async_eval(nxt[0])
            steps += 1
            if speculative:
                d, nt, acc = cur[0]
                if acc.item():
                    accepted += 1
                    if emit(d.item()):
                        break
                done = emit(nt.item())
            else:
                done = emit(cur[0][0].item())
            cur = nxt
            if len(gen) + 6 > cap:  # out of cache room (only if max_new_tokens was exceeded)
                break
        self.last_stats = {"new_tokens": len(gen) - len(ids), "forward_passes": steps + 1,
                           "draft_acceptance": accepted / steps if speculative and steps else None}
        return gen


def _load_safetensors(path, fused=True):
    import json
    w, meta = mx.load(path, return_metadata=True)
    model = FlashMLX(json.loads(meta["config"]))
    model.set_dtype(mx.float16)
    for b in model.layers:
        if b.kind == "A":
            b.mixer.absorb()
            b.mixer.merge()
        b.mlp.merge()
    if model.mtp is not None:
        model.mtp.mlp.merge()
    bits = int(meta.get("bits", 0))
    if bits:
        nn.quantize(model, group_size=int(meta.get("group_size", 64)), bits=bits,
                    class_predicate=lambda p, m: isinstance(m, (nn.Linear, nn.Embedding)))
    model.load_weights(list(w.items()), strict=True)
    if fused:
        for b in model.layers:
            if b.kind == "M":
                b.mixer.use_fused_kernel()
    mx.eval(model.parameters())
    model.eval()
    return model


def load_flash_mlx(path, dtype="float16", bits=0, group_size=64, fused=True):
    """Load a trainer/train_flash.py checkpoint. dtype: float16 or float32; bits: 4 or 8 to
    quantize the linear layers and the (tied) embedding / output layer; fused: decode the
    Mamba-3 layers with the fused Metal kernel."""
    if str(path).endswith(".safetensors"):  # pre-quantized export (scripts/export_flash.py): no torch, ~0.1 s
        return _load_safetensors(path, fused)
    import torch
    ck = torch.load(path, map_location="cpu")
    c = dict(ck["config"])
    model = FlashMLX(c)
    weights = [(k, mx.array(v.float().numpy())) for k, v in ck["model"].items() if k != "lm_head.weight"]
    model.load_weights(weights, strict=True)
    if dtype == "float16":
        model.set_dtype(mx.float16)
    for b in model.layers:
        if b.kind == "A":
            b.mixer.absorb()
            b.mixer.merge()
        b.mlp.merge()
    if model.mtp is not None:
        model.mtp.mlp.merge()
    if bits:
        nn.quantize(model, group_size=group_size, bits=bits,
                    class_predicate=lambda p, m: isinstance(m, (nn.Linear, nn.Embedding)))
    if fused:
        for b in model.layers:
            if b.kind == "M":
                b.mixer.use_fused_kernel()
    mx.eval(model.parameters())
    model.eval()
    return model
