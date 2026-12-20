"""Export a trained MiniMind-Flash checkpoint for deployment.

    python scripts/export_flash.py out/flash_dora_voice2.pth --out out/dora_edge

writes into --out:
    model_int8.onnx    CPU model (dynamic int8 weights): Linux / ARM robots, onnxruntime
    model_int4.onnx    CPU model (int4 weights and embedding, blocks of 32): smallest and fastest
    *_decode.onnx      the same for exactly one new token (fewer graph nodes per token)
    *_spec.onnx        two tokens per call: MTP drafts the next one, the model checks it
    model.onnx         the same in float32 (reference; --keep_fp32)
    mlx_int4.safetensors  pre-quantized MLX weights for Apple silicon: loads in ~0.1 s
                       (load_flash_mlx accepts it directly)
    tokenizer.json, config.json  everything scripts/dora_runtime.py needs (no transformers)

The ONNX graph is one step function over T >= 1 new tokens:
    inputs   input_ids (1, T) int64, pos () int64 = tokens already in the state,
             per Mamba-3 layer i: m{i}_h (1, H, P, N), m{i}_k (1, H, N), m{i}_x (1, H, P), m{i}_angle (1, H, n)
             per attention layer i: a{i}_kv (1, S, Dc + Dr)   (S = pos; empty at the start)
    outputs  logits (1, V) for the last token, then the new states in the same order
             (a{i}_kv grows to S + T).
So a prompt is fed in one call (T = its length) and each new token with T = 1; between
chat turns the state is kept, and only the new turn is fed. The Mamba-3 layers run the
whole T tokens as one chunk of the parallel scan (exact, O(T^2) for the chunk), and the
attention layers attend over the compressed latent cache with kv_up absorbed into the
query and output projections (DeepSeek MLA decoding), so the cache holds Dc + Dr floats
per token and layer. MTP drafting is not exported.
"""

import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model.model_flash import FlashConfig, MiniMindFlash, heavy_tail, rope_cache, weight_of  # noqa: E402


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


def rotate(v, angles):
    """Rotate dimension pairs (2i, 2i+1) of v by angles[..., i] (real arithmetic, exportable)."""
    n = angles.shape[-1]
    v0, v1 = v[..., 0:2 * n:2], v[..., 1:2 * n:2]
    c, s = angles.cos(), angles.sin()
    rot = torch.stack([v0 * c - v1 * s, v0 * s + v1 * c], dim=-1).flatten(-2)
    return torch.cat([rot, v[..., 2 * n:]], dim=-1)


class FlashStep(nn.Module):
    """Stateless step function around a trained MiniMindFlash (float32), for export."""

    def __init__(self, model: MiniMindFlash, max_ctx: int):
        super().__init__()
        self.m = model.float().eval()
        c = model.config
        self.c = c
        cos, sin = rope_cache(c.qk_rope_dim, max_ctx, c.rope_theta)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        # untied, pre-transposed output head: a plain MatMul that int8 quantization can take
        self.register_buffer("head", weight_of(model.lm_head).detach().t().contiguous().clone())
        self.absorbed = [None if b.kind == "M" else
                         weight_of(b.mixer.kv_up).detach().view(b.mixer.H, b.mixer.Dn + b.mixer.Dv, b.mixer.Dc).clone()
                         for b in model.layers]
        for i, w in enumerate(self.absorbed):
            if w is not None:
                self.register_buffer(f"w_abs{i}", w)

    def mamba(self, mx, u, h, kp, xp, angle0):
        B, T, _ = u.shape
        H, P, N = mx.H, mx.P, mx.N
        z, x, Bp, Cp, dd_dt, dd_A, trap, theta = mx.in_proj(u).split(mx.split, dim=-1)
        dt = F.softplus(dd_dt + mx.dt_bias)  # (B, T, H)
        A = (-heavy_tail(dd_A)).clamp(max=-mx.A_floor)
        lam = torch.sigmoid(trap)
        d_angle = math.pi * torch.tanh(theta).unsqueeze(-2) * dt.unsqueeze(-1)  # (B, T, H, n)
        x = x.view(B, T, H, P).transpose(1, 2)  # (B, H, T, P)
        Bm = (rms(Bp, mx.B_norm.weight, mx.B_norm.eps).unsqueeze(-2) + mx.B_bias).transpose(1, 2)  # (B, H, T, N)
        Cm = (rms(Cp, mx.C_norm.weight, mx.C_norm.eps).unsqueeze(-2) + mx.C_bias).transpose(1, 2)
        dt, A, lam = dt.transpose(1, 2), A.transpose(1, 2), lam.transpose(1, 2)  # (B, H, T)
        angle = angle0.unsqueeze(2) + d_angle.transpose(1, 2).cumsum(2)  # (B, H, T, n)
        k, q = rotate(Bm, angle), rotate(Cm, angle)
        gamma = lam * dt
        g = gamma + torch.cat([dt[..., 1:] * (1 - lam[..., 1:]), torch.zeros_like(dt[..., :1])], dim=-1)
        c0 = ((1 - lam[..., 0]) * dt[..., 0])[..., None, None]
        h0 = h + c0 * xp.unsqueeze(-1) * kp.unsqueeze(-2)  # previous token's trapezoid term
        cum = (dt * A).cumsum(-1)  # (B, H, T)
        ar = torch.arange(T)
        causal = ar[:, None] >= ar[None, :]
        diag = ar[:, None] == ar[None, :]
        seg = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(~causal, float("-inf")).exp()
        coef = torch.where(diag, gamma.unsqueeze(-2), g.unsqueeze(-2)) * seg  # (B, H, T, T)
        y = ((q @ k.transpose(-2, -1)) * coef) @ x
        y = y + (q @ h0.transpose(-2, -1)) * cum.exp().unsqueeze(-1) + mx.D[:, None, None] * x
        w_end = (cum[..., -1:] - cum).exp() * g  # (B, H, T)
        h_new = cum[..., -1].exp()[..., None, None] * h0 + (x * w_end.unsqueeze(-1)).transpose(-2, -1) @ k
        y = y.transpose(1, 2).reshape(B, T, H * P)
        y = rms(y * F.silu(z), mx.out_norm.weight, mx.out_norm.eps)
        new = (h_new, k[:, :, -1], x[:, :, -1], torch.remainder(angle[:, :, -1], 2 * math.pi))
        return mx.out_proj(y), new

    def mla(self, at, w, u, cos, sin, kv_past):
        B, T, _ = u.shape
        H, Dn, Dr, Dv, Dc = at.H, at.Dn, at.Dr, at.Dv, at.Dc
        q = at.q_proj(u).view(B, T, H, Dn + Dr)
        q_nope, q_rope = q[..., :Dn], rope(q[..., Dn:], cos[:, None], sin[:, None])
        ckr = at.kv_down(u)
        entry = torch.cat([rms(ckr[..., :Dc], at.kv_norm.weight, at.kv_norm.eps), rope(ckr[..., Dc:], cos, sin)], dim=-1)
        kv = torch.cat([kv_past, entry], dim=1)  # (B, S, Dc + Dr)
        lat, kr = kv[..., :Dc], kv[..., Dc:]
        S = kv.shape[1]
        q_lat = torch.einsum("bthd,hdc->bhtc", q_nope, w[:, :Dn])  # (B, H, T, Dc)
        scores = (q_lat @ lat.unsqueeze(1).transpose(-2, -1)
                  + q_rope.transpose(1, 2) @ kr.unsqueeze(1).transpose(-2, -1)) * at.scale  # (B, H, T, S)
        qpos = torch.arange(T) + (S - T)
        scores = scores.masked_fill(torch.arange(S)[None, :] > qpos[:, None], float("-inf"))
        ctx = scores.softmax(-1) @ lat.unsqueeze(1)  # (B, H, T, Dc)
        out = torch.einsum("bhtc,hvc->bthv", ctx, w[:, Dn:])
        return at.o_proj(out.reshape(B, T, H * Dv)), kv

    def forward(self, input_ids, pos, *states):
        T = input_ids.shape[1]
        idx = torch.arange(T) + pos
        cos, sin = self.cos.index_select(0, idx), self.sin.index_select(0, idx)
        x = self.m.embed_tokens(input_ids)
        out, s = [], 0
        for i, b in enumerate(self.m.layers):
            u = rms(x, b.mixer_norm.weight, b.mixer_norm.eps)
            if b.kind == "M":
                y, new = self.mamba(b.mixer, u, *states[s:s + 4])
                s += 4
                out += list(new)
            else:
                y, kv = self.mla(b.mixer, getattr(self, f"w_abs{i}"), u, cos, sin, states[s])
                s += 1
                out.append(kv)
            x = x + y
            x = x + b.mlp(rms(x, b.mlp_norm.weight, b.mlp_norm.eps))
        h = rms(x[:, -1], self.m.norm.weight, self.m.norm.eps)
        return (h @ self.head, x[:, -1], *out)  # logits, hidden (pre-norm, feeds the MTP draft), states


class DecodeStep(FlashStep):
    """The same step for exactly one new token, written with as few graph nodes as possible
    (each node costs a fixed overhead that dominates on a small CPU): the Mamba-3 recurrence
    h = alpha h + beta x_prev k_prev^T + gamma x k^T instead of the chunked scan, no causal
    masks, and the absorbed MLA as batched matmuls over heads. Same inputs and outputs, T = 1."""

    def __init__(self, model, max_ctx):
        super().__init__(model, max_ctx)
        for i, b in enumerate(model.layers):
            if b.kind == "A":
                w = getattr(self, f"w_abs{i}")  # (H, Dn + Dv, Dc)
                self.register_buffer(f"wk{i}", w[:, :b.mixer.Dn].contiguous())                    # (H, Dn, Dc)
                self.register_buffer(f"wv{i}", w[:, b.mixer.Dn:].transpose(1, 2).contiguous())    # (H, Dc, Dv)

    def mamba(self, mx, u, h, kp, xp, angle0):
        H, P, N = mx.H, mx.P, mx.N
        z, x, Bp, Cp, dd_dt, dd_A, trap, theta = mx.in_proj(u).split(mx.split, dim=-1)  # u: (1, d)
        dt = F.softplus(dd_dt + mx.dt_bias)  # (1, H)
        A = (-heavy_tail(dd_A)).clamp(max=-mx.A_floor)
        lam = torch.sigmoid(trap)
        angle = angle0 + (math.pi * torch.tanh(theta)).unsqueeze(1) * dt.unsqueeze(-1)  # (1, H, n)
        x = x.view(1, H, P)
        k = rotate(rms(Bp, mx.B_norm.weight, mx.B_norm.eps).unsqueeze(1) + mx.B_bias, angle)  # (1, H, N)
        q = rotate(rms(Cp, mx.C_norm.weight, mx.C_norm.eps).unsqueeze(1) + mx.C_bias, angle)
        alpha = torch.exp(dt * A)
        beta = (alpha * dt * (1 - lam)).view(1, H, 1, 1)
        gamma = (lam * dt).view(1, H, 1, 1)
        h = h * alpha.view(1, H, 1, 1) + beta * (xp.unsqueeze(-1) * kp.unsqueeze(-2)) + gamma * (x.unsqueeze(-1) * k.unsqueeze(-2))
        y = (h @ q.unsqueeze(-1)).view(1, H, P) + mx.D.view(1, H, 1) * x
        y = rms(y.view(1, H * P) * F.silu(z), mx.out_norm.weight, mx.out_norm.eps)
        return mx.out_proj(y), (h, k, x, torch.remainder(angle, 2 * math.pi))

    def mla1(self, i, at, u, cos, sin, kv_past):
        H, Dn, Dr, Dv, Dc = at.H, at.Dn, at.Dr, at.Dv, at.Dc
        q = at.q_proj(u).view(H, 1, Dn + Dr)                           # heads first
        q_rope = rope(q[..., Dn:], cos, sin)                            # cos: (1, Dr)
        ckr = at.kv_down(u)                                             # (1, Dc + Dr)
        entry = torch.cat([rms(ckr[:, :Dc], at.kv_norm.weight, at.kv_norm.eps), rope(ckr[:, Dc:], cos, sin)], dim=-1)
        kv = torch.cat([kv_past, entry.unsqueeze(0)], dim=1)            # (1, S, Dc + Dr)
        lat, kr = kv[0, :, :Dc], kv[0, :, Dc:]                          # (S, Dc), (S, Dr)
        q_lat = q[..., :Dn] @ getattr(self, f"wk{i}")                   # (H, 1, Dc)
        scores = (q_lat @ lat.t() + q_rope @ kr.t()) * at.scale         # (H, 1, S)
        ctx = scores.softmax(-1) @ lat                                  # (H, 1, Dc)
        out = ctx @ getattr(self, f"wv{i}")                             # (H, 1, Dv)
        return at.o_proj(out.reshape(1, H * Dv)), kv

    def forward(self, input_ids, pos, *states):
        cos, sin = self.cos.index_select(0, pos.view(1)), self.sin.index_select(0, pos.view(1))  # (1, Dr)
        x = self.m.embed_tokens(input_ids.view(1))                      # (1, d)
        out, s = [], 0
        for i, b in enumerate(self.m.layers):
            u = rms(x, b.mixer_norm.weight, b.mixer_norm.eps)
            if b.kind == "M":
                y, new = self.mamba(b.mixer, u, *states[s:s + 4])
                s += 4
                out += list(new)
            else:
                y, kv = self.mla1(i, b.mixer, u, cos, sin, states[s])
                s += 1
                out.append(kv)
            x = x + y
            x = x + b.mlp(rms(x, b.mlp_norm.weight, b.mlp_norm.eps))
        return (rms(x, self.m.norm.weight, self.m.norm.eps) @ self.head, x, *out)


class SpecStep(DecodeStep):
    """Speculative decoding step with the built-in MTP module as the draft model. Inputs: the
    token just chosen (not yet in the state), the hidden state of the previous position, pos
    and the states. Inside, MTP drafts the token after it (greedy), then the model runs both
    tokens at once (the matmuls take 2 rows; only the Mamba-3 recurrence is unrolled), so one
    call gives the logits of both positions. Outputs: logits (2, V), hidden (2, d), draft (1,),
    the Mamba states after the first token (s1_*, to roll back a rejected draft; the attention
    caches are just cut by one), then all states after both tokens (new_*)."""

    def draft(self, h, tok):
        m = self.m.mtp
        e = self.m.embed_tokens(tok)
        x = m.proj(torch.cat([rms(h, m.norm_h.weight, m.norm_h.eps), rms(e, m.norm_e.weight, m.norm_e.eps)], dim=-1))
        x = x + m.mlp(rms(x, m.mlp_norm.weight, m.mlp_norm.eps))
        return (rms(x, m.norm.weight, m.norm.eps) @ self.head).argmax(-1)  # (1,)

    def mamba2(self, mx, u, h, kp, xp, angle0):
        H, P, N = mx.H, mx.P, mx.N
        z, x, Bp, Cp, dd_dt, dd_A, trap, theta = mx.in_proj(u).split(mx.split, dim=-1)  # u: (2, d)
        dt = F.softplus(dd_dt + mx.dt_bias)  # (2, H)
        A = (-heavy_tail(dd_A)).clamp(max=-mx.A_floor)
        lam = torch.sigmoid(trap)
        da = (math.pi * torch.tanh(theta)).unsqueeze(1) * dt.unsqueeze(-1)  # (2, H, n)
        a1 = angle0 + da[0:1]
        a2 = a1 + da[1:2]
        angles = torch.cat([a1, a2], dim=0)
        x = x.view(2, H, P)
        k = rotate(rms(Bp, mx.B_norm.weight, mx.B_norm.eps).unsqueeze(1) + mx.B_bias, angles)  # (2, H, N)
        q = rotate(rms(Cp, mx.C_norm.weight, mx.C_norm.eps).unsqueeze(1) + mx.C_bias, angles)
        alpha = torch.exp(dt * A)
        al = alpha.view(2, H, 1, 1)
        be = (alpha * dt * (1 - lam)).view(2, H, 1, 1)
        ga = (lam * dt).view(2, H, 1, 1)
        outer = x.unsqueeze(-1) * k.unsqueeze(-2)  # (2, H, P, N)
        h1 = h * al[0:1] + be[0:1] * (xp.unsqueeze(-1) * kp.unsqueeze(-2)) + ga[0:1] * outer[0:1]
        h2 = h1 * al[1:2] + be[1:2] * outer[0:1] + ga[1:2] * outer[1:2]
        y = (torch.cat([h1, h2], dim=0) @ q.unsqueeze(-1)).view(2, H, P) + mx.D.view(1, H, 1) * x
        y = rms(y.view(2, H * P) * F.silu(z), mx.out_norm.weight, mx.out_norm.eps)
        two_pi = 2 * math.pi
        return (mx.out_proj(y), (h1, k[0:1], x[0:1], torch.remainder(a1, two_pi)),
                (h2, k[1:2], x[1:2], torch.remainder(a2, two_pi)))

    def mla2(self, i, at, u, cos, sin, kv_past):
        H, Dn, Dr, Dv, Dc = at.H, at.Dn, at.Dr, at.Dv, at.Dc
        q = at.q_proj(u).view(2, H, Dn + Dr).transpose(0, 1)           # (H, 2, Dn + Dr)
        q_rope = rope(q[..., Dn:], cos, sin)                            # cos: (2, Dr)
        ckr = at.kv_down(u)
        entry = torch.cat([rms(ckr[:, :Dc], at.kv_norm.weight, at.kv_norm.eps), rope(ckr[:, Dc:], cos, sin)], dim=-1)
        kv = torch.cat([kv_past, entry.unsqueeze(0)], dim=1)            # (1, S + 2, Dc + Dr)
        lat, kr = kv[0, :, :Dc], kv[0, :, Dc:]
        S2 = kv.shape[1]
        scores = ((q[..., :Dn] @ getattr(self, f"wk{i}")) @ lat.t() + q_rope @ kr.t()) * at.scale  # (H, 2, S + 2)
        # the first new token must not see the second
        hide = (torch.arange(2)[:, None] == 0) & (torch.arange(S2)[None, :] == S2 - 1)
        scores = scores.masked_fill(hide, float("-inf"))
        out = (scores.softmax(-1) @ lat) @ getattr(self, f"wv{i}")      # (H, 2, Dv)
        return at.o_proj(out.transpose(0, 1).reshape(2, H * Dv)), kv

    def forward(self, input_ids, h_prev, pos, *states):
        tok = input_ids.view(1)
        d = self.draft(h_prev, tok)
        p = pos.view(1)
        idx = torch.cat([p, p + 1])
        cos, sin = self.cos.index_select(0, idx), self.sin.index_select(0, idx)  # (2, Dr)
        x = self.m.embed_tokens(torch.cat([tok, d]))                    # (2, d)
        first, out, s = [], [], 0
        for i, b in enumerate(self.m.layers):
            u = rms(x, b.mixer_norm.weight, b.mixer_norm.eps)
            if b.kind == "M":
                y, n1, n2 = self.mamba2(b.mixer, u, *states[s:s + 4])
                s += 4
                first += list(n1)
                out += list(n2)
            else:
                y, kv = self.mla2(i, b.mixer, u, cos, sin, states[s])
                s += 1
                out.append(kv)
            x = x + y
            x = x + b.mlp(rms(x, b.mlp_norm.weight, b.mlp_norm.eps))
        return (rms(x, self.m.norm.weight, self.m.norm.eps) @ self.head, x, d, *first, *out)


def state_specs(model):
    """(name, shape with S for the cache length) of every state tensor, in graph order."""
    specs = []
    for i, b in enumerate(model.layers):
        if b.kind == "M":
            mx = b.mixer
            specs += [(f"m{i}_h", (1, mx.H, mx.P, mx.N)), (f"m{i}_k", (1, mx.H, mx.N)),
                      (f"m{i}_x", (1, mx.H, mx.P)), (f"m{i}_angle", (1, mx.H, mx.n_angles))]
        else:
            specs.append((f"a{i}_kv", (1, "S", b.mixer.Dc + b.mixer.Dr)))
    return specs


def empty_states(specs):
    return [torch.zeros(*[0 if d == "S" else d for d in shape]) for _, shape in specs]


def export_onnx(model, path, max_ctx, decode=False, spec=False):
    step = (SpecStep if spec else DecodeStep if decode else FlashStep)(model, max_ctx).eval()
    specs = state_specs(model)
    names_in = ["input_ids", "pos"] + [n for n, _ in specs]
    names_out = ["logits", "hidden"] + [f"new_{n}" for n, _ in specs]
    if decode or spec:  # traced with a non-empty cache: the shapes along S stay symbolic
        st = [torch.randn(*[3 if d == "S" else d for d in shape]) * 0.1 for _, shape in specs]
        args = (torch.tensor([[5]]), torch.tensor(3), *st)
    else:
        args = (torch.tensor([[5, 6, 7, 8]]), torch.tensor(0), *empty_states(specs))
    if spec:
        args = (args[0], torch.randn(1, model.config.hidden_size) * 0.5, *args[1:])
        names_in.insert(1, "h_prev")
        mamba = [n for n, _ in specs if n.startswith("m")]
        names_out = ["logits", "hidden", "draft"] + [f"s1_{n}" for n in mamba] + [f"new_{n}" for n, _ in specs]
    dyn = {} if (decode or spec) else {"input_ids": {1: "T"}}
    for n, shape in specs:
        if "S" in shape:
            dyn[n] = {1: "S"}
            dyn[f"new_{n}"] = {1: "S_new"}
    with torch.no_grad():
        torch.onnx.export(step, args, path, input_names=names_in, output_names=names_out,
                          dynamic_axes=dyn, opset_version=17, dynamo=False)
    return step, specs


def check_spec(model, path_step, path_dec, path_spec, specs, tok_ids):
    """The spec graph against two single-token decode calls: same draft as the PyTorch MTP,
    same logits, and states after one and after two tokens."""
    import onnxruntime as ort
    run = lambda sess, feeds: dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))
    st_s, dec, spc = (ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in (path_step, path_dec, path_spec))
    names = [n for n, _ in specs]
    r = run(st_s, dict(zip(names, [s.numpy() for s in empty_states(specs)]), input_ids=np.array([tok_ids]), pos=np.array(0)))
    pos, tok = len(tok_ids), int(r["logits"][0].argmax())
    states, hidden = [r[f"new_{n}"] for n in names], r["hidden"].reshape(1, -1)
    sp = run(spc, dict(zip(names, states), input_ids=np.array([[tok]]), h_prev=hidden, pos=np.array(pos)))
    d = int(sp["draft"][0])
    with torch.no_grad():
        m = model.mtp(torch.tensor(hidden).view(1, 1, -1), model.embed_tokens(torch.tensor([[tok]])))
        d_ref = int(model.lm_head(m)[0, -1].argmax())
    a = run(dec, dict(zip(names, states), input_ids=np.array([[tok]]), pos=np.array(pos)))
    b = run(dec, dict(zip(names, [a[f"new_{n}"] for n in names]), input_ids=np.array([[d]]), pos=np.array(pos + 1)))
    err = max(np.abs(sp["logits"][0] - a["logits"][0]).max(), np.abs(sp["logits"][1] - b["logits"][0]).max(),
              max(np.abs(sp[f"s1_{n}"] - a[f"new_{n}"]).max() for n in names if n.startswith("m")),
              max(np.abs(sp[f"new_{n}"] - b[f"new_{n}"]).max() for n in names))
    return err, d == d_ref


def check_onnx(model, step, path, specs, tok_ids, decode_path=None):
    """The ONNX graph against the PyTorch model: prompt in one call, then token by token (with
    the decode graph if given)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(decode_path, providers=["CPUExecutionProvider"]) if decode_path else sess
    with torch.no_grad():
        ref = model(torch.tensor([tok_ids]))["logits"][0].float().numpy()  # (T, V), no cache
    names = [n for n, _ in specs]
    st = [s.numpy() for s in empty_states(specs)]
    half = len(tok_ids) // 2
    feeds = dict(zip(names, st), input_ids=np.array([tok_ids[:half]]), pos=np.array(0))
    out = sess.run(None, feeds)
    err = [np.abs(out[0][0] - ref[half - 1]).max()]
    st = out[2:]
    for t in range(half, len(tok_ids)):
        out = dec.run(None, dict(zip(names, st), input_ids=np.array([[tok_ids[t]]]), pos=np.array(t)))
        err.append(np.abs(out[0][0] - ref[t]).max())
        st = out[2:]
    return max(err), float(np.abs(ref).max())


def quantize_int8(src, dst):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
                     extra_options={"MatMulConstBOnly": True})


def quantize_int4(src, dst, block_size=32):
    """Weight-only int4 in blocks of block_size for every MatMul (MatMulNBits) and the embedding
    table (GatherBlockQuantized, which needs opset 21); accuracy_level 4 lets the CPU kernels
    compute with int8 activations (fastest on ARM / x86)."""
    import onnx
    from onnx import version_converter
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    q = MatMulNBitsQuantizer(version_converter.convert_version(onnx.load(src), 21), block_size=block_size,
                             is_symmetric=False, accuracy_level=4, op_types_to_quantize=("MatMul", "Gather"),
                             quant_axes=(("MatMul", 0), ("Gather", 1)))
    q.process()
    q.model.save_model_to_file(dst, use_external_data_format=False)


def export_mlx(path, dst, bits=4, group_size=64):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from model.model_flash_mlx import load_flash_mlx
    m = load_flash_mlx(path, bits=bits, group_size=group_size, fused=False)
    cfg = dict(torch.load(path, map_location="cpu")["config"])
    mx.save_safetensors(dst, dict(tree_flatten(m.parameters())),
                        metadata={"config": json.dumps(cfg), "bits": str(bits), "group_size": str(group_size)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "dora_edge"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "model_vi"))
    ap.add_argument("--max_ctx", type=int, default=4096, help="longest context (positions) the ONNX model takes")
    ap.add_argument("--keep_fp32", action="store_true", help="keep model.onnx (float32) next to the int8 one")
    ap.add_argument("--no_mlx", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg = FlashConfig(**{k: v for k, v in ck["config"].items() if k in FlashConfig.__dataclass_fields__})
    model = MiniMindFlash(cfg)
    model.load_state_dict(ck["model"], strict=False)
    model.float().eval()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ids = tok.apply_chat_template([{"role": "user", "content": "hôm nay mình hơi mệt vì công việc nhiều quá"}],
                                  add_generation_prompt=True)
    ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    fp32 = os.path.join(args.out, "model.onnx")
    t = time.time()
    step, specs = export_onnx(model, fp32, args.max_ctx)
    err, scale = check_onnx(model, step, fp32, specs, ids)
    print(f"ONNX float32 -> {fp32} ({os.path.getsize(fp32) / 1e6:.0f} MB, {time.time() - t:.0f}s); "
          f"max logit difference vs PyTorch {err:.2e} (logits up to {scale:.1f})")
    fp32_dec = os.path.join(args.out, "model_decode.onnx")
    export_onnx(model, fp32_dec, args.max_ctx, decode=True)
    err, _ = check_onnx(model, step, fp32, specs, ids, fp32_dec)
    print(f"ONNX float32 decode graph -> {fp32_dec}; max logit difference {err:.2e}")
    fp32_spec = os.path.join(args.out, "model_spec.onnx")
    if model.mtp is not None:
        export_onnx(model, fp32_spec, args.max_ctx, spec=True)
        err, same = check_spec(model, fp32, fp32_dec, fp32_spec, specs, ids)
        print(f"ONNX float32 speculative graph (MTP draft) -> {fp32_spec}; max difference vs 2 decode steps {err:.2e}, "
              f"draft matches PyTorch MTP: {same}")
    int8 = os.path.join(args.out, "model_int8.onnx")
    quantize_int8(fp32, int8)
    quantize_int8(fp32_dec, int8.replace(".onnx", "_decode.onnx"))
    if model.mtp is not None:
        quantize_int8(fp32_spec, int8.replace(".onnx", "_spec.onnx"))
    err8, _ = check_onnx(model, step, int8, specs, ids, int8.replace(".onnx", "_decode.onnx"))
    print(f"ONNX int8 -> {int8} + _decode ({os.path.getsize(int8) / 1e6:.0f} MB each); max logit difference {err8:.2f}")
    int4 = os.path.join(args.out, "model_int4.onnx")
    quantize_int4(fp32, int4)
    quantize_int4(fp32_dec, int4.replace(".onnx", "_decode.onnx"))
    if model.mtp is not None:
        quantize_int4(fp32_spec, int4.replace(".onnx", "_spec.onnx"))
    err4, _ = check_onnx(model, step, int4, specs, ids, int4.replace(".onnx", "_decode.onnx"))
    print(f"ONNX int4 -> {int4} + _decode ({os.path.getsize(int4) / 1e6:.0f} MB each); max logit difference {err4:.2f}")
    if not args.keep_fp32:
        for f in (fp32, fp32_dec, fp32_spec):
            if os.path.exists(f):
                os.remove(f)

    shutil.copy(os.path.join(args.tokenizer, "tokenizer.json"), os.path.join(args.out, "tokenizer.json"))
    meta = {
        "arch": "minimind-flash", "source": os.path.basename(args.checkpoint), "max_ctx": args.max_ctx,
        "vocab_size": cfg.vocab_size, "layer_pattern": cfg.layer_pattern,
        "states": [{"name": n, "shape": list(s)} for n, s in specs],
        "bos": "<|im_start|>", "eos": "<|im_end|>",
        "eos_token_id": tok.convert_tokens_to_ids("<|im_end|>"),
        "ban_tokens": [tok.convert_tokens_to_ids(t) for t in ("<think>", "</think>")],
        "chat_format": "<|im_start|>{role}\n{content}<|im_end|>\n",
        "generation": {"temperature": 0.7, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.1, "max_new_tokens": 160},
    }
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    if not args.no_mlx:
        dst = os.path.join(args.out, "mlx_int4.safetensors")
        export_mlx(args.checkpoint, dst)
        print(f"MLX int4 -> {dst} ({os.path.getsize(dst) / 1e6:.0f} MB)")
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
