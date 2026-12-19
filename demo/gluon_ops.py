# Pyright doesn't understand Triton's kernel language (constexpr layouts,
# kernel[grid](..., num_warps=...)), so silence its false positives here.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
"""
Triton Gluon kernels shared by the models, with PyTorch fallbacks.

    layernorm_kernel       LayerNorm                          (GPT-2)
    rmsnorm_kernel         RMSNorm                            (gpt-oss, DeepSeek)
    masked_softmax_kernel  scale + mask + softmax for attention scores, with
                           optional per-head attention sinks  (all; sinks: gpt-oss)
    gelu_kernel            GELU                               (GPT-2 MLP)
    swiglu_kernel          silu(gate) * up                    (DeepSeek experts)
    swiglu_oss_kernel      clamped SwiGLU with (up + 1)       (gpt-oss experts)
    selected_attention_kernel
                           AlphaSharpe's exact attention branch at decode time:
                           reads the selected blocks in place from the latent cache

Gluon has no CPU interpreter, so the kernels run only on an NVIDIA GPU, and
only at inference time (they have no backward pass). Everywhere else the
PyTorch version of the op is used.

Unlike classic Triton, Gluon makes you choose the layout: how a block of
values is spread over threads and warps. BlockedLayout(size_per_thread,
threads_per_warp, warps_per_cta, order) does that for a 1-D block here.
The warps in the layout must match the num_warps used at launch.
"""

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

HAS_GPU = torch.cuda.is_available()
NUM_WARPS = 4
# The row kernels keep a whole row in registers (one program per row). Past this
# length that stops fitting (Triton's hard limit is 2^20 elements), so longer rows,
# e.g. attention over a long KV cache, use the PyTorch op instead.
MAX_ROW = 8192
_enabled = HAS_GPU


@contextmanager
def pytorch_ops():
    """Temporarily use the PyTorch ops, e.g. to check the Gluon kernels against them."""
    global _enabled
    previous, _enabled = _enabled, False
    try:
        yield
    finally:
        _enabled = previous


def gluon_active(x):
    return _enabled and x.is_cuda and not torch.is_grad_enabled()


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@gluon.jit
def layernorm_kernel(X, W, B, Out, N, eps, BLOCK: gl.constexpr, NUM_WARPS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    row = gl.program_id(0)
    cols = gl.arange(0, BLOCK, layout=layout)
    mask = cols < N

    x = gl.load(X + row * N + cols, mask=mask, other=0.0)
    mean = gl.sum(x, axis=0) / N
    diff = gl.where(mask, x - mean, 0.0)
    rstd = gl.rsqrt(gl.sum(diff * diff, axis=0) / N + eps)

    w = gl.load(W + cols, mask=mask)
    b = gl.load(B + cols, mask=mask)
    gl.store(Out + row * N + cols, diff * rstd * w + b, mask=mask)


@gluon.jit
def rmsnorm_kernel(X, W, Out, N, eps, BLOCK: gl.constexpr, NUM_WARPS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    row = gl.program_id(0)
    cols = gl.arange(0, BLOCK, layout=layout)
    mask = cols < N

    x = gl.load(X + row * N + cols, mask=mask, other=0.0)
    rstd = gl.rsqrt(gl.sum(x * x, axis=0) / N + eps)  # no mean subtraction
    w = gl.load(W + cols, mask=mask)
    gl.store(Out + row * N + cols, x * rstd * w, mask=mask)


@gluon.jit
def masked_softmax_kernel(X, M, Sink, Out, S, T, H, scale, HAS_SINK: gl.constexpr,
                          BLOCK: gl.constexpr, NUM_WARPS: gl.constexpr):
    # One program per row of (B, H, T, S) scores. M holds 1 where a key may be
    # attended to. A sink is a learned per-head logit that joins the softmax's
    # denominator but has no value, so a head can give some weight to "nothing".
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    row = gl.program_id(0)
    cols = gl.arange(0, BLOCK, layout=layout)
    in_row = cols < S

    keep = gl.load(M + row * S + cols, mask=in_row, other=0) != 0
    x = gl.load(X + row * S + cols, mask=in_row & keep, other=float("-inf"))
    x = x * scale
    m = gl.max(x, axis=0)  # subtract the max for numerical stability
    if HAS_SINK:
        sink = gl.load(Sink + (row // T) % H)
        m = gl.maximum(m, sink)
        num = gl.exp(x - m)  # masked positions: exp(-inf) = 0
        denom = gl.sum(num, axis=0) + gl.exp(sink - m)
    else:
        num = gl.exp(x - m)
        denom = gl.sum(num, axis=0)
    gl.store(Out + row * S + cols, num / denom, mask=in_row)


@gluon.jit
def gelu_kernel(X, Out, n, BLOCK: gl.constexpr, NUM_WARPS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [NUM_WARPS], [0])
    offs = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n
    x = gl.load(X + offs, mask=mask)
    gl.store(Out + offs, 0.5 * x * (1.0 + gl.erf(x * 0.7071067811865476)), mask=mask)


@gluon.jit
def swiglu_kernel(G, U, Out, n, BLOCK: gl.constexpr, NUM_WARPS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [NUM_WARPS], [0])
    offs = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n
    g = gl.load(G + offs, mask=mask)
    u = gl.load(U + offs, mask=mask)
    gl.store(Out + offs, g / (1.0 + gl.exp(-g)) * u, mask=mask)


@gluon.jit
def swiglu_oss_kernel(G, U, Out, n, alpha, limit, BLOCK: gl.constexpr, NUM_WARPS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [NUM_WARPS], [0])
    offs = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n
    g = gl.minimum(gl.load(G + offs, mask=mask), limit)
    u = gl.minimum(gl.maximum(gl.load(U + offs, mask=mask), -limit), limit)
    gl.store(Out + offs, g / (1.0 + gl.exp(-alpha * g)) * (u + 1.0), mask=mask)


@gluon.jit
def selected_attention_kernel(Q, Raw, Blocks, Sinks, Out, n_sel, first, pos, D, scale,
                              R: gl.constexpr, BLOCK_N: gl.constexpr, BLOCK_D: gl.constexpr,
                              NUM_WARPS: gl.constexpr):
    # AlphaSharpe's exact branch for one decoded token. One program per head. Entries
    # 0 .. n_sel*R-1 are the tokens of the selected blocks, read in place from the
    # latent cache (each block is R contiguous rows); entries after that are the
    # window first .. pos. Nothing is gathered or copied first.
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [NUM_WARPS, 1], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, layout)
    h = gl.program_id(0)
    j = gl.arange(0, BLOCK_N, layout=row_layout)
    cols = gl.arange(0, BLOCK_D, layout=col_layout)
    in_dim = cols < D

    in_blocks = j < n_sel * R
    block = gl.load(Blocks + j // R, mask=in_blocks, other=0)
    row_blk = block * R + j % R
    row_win = first + (j - n_sel * R)
    row = gl.where(in_blocks, row_blk, row_win)
    # Selected-block tokens inside the window are skipped: the window already has them
    valid = gl.where(in_blocks, row_blk < first, (row_win <= pos) & (j >= n_sel * R))

    ptrs = Raw + gl.expand_dims(row, 1) * D + gl.expand_dims(cols, 0)
    lat = gl.load(ptrs, mask=gl.expand_dims(valid, 1) & gl.expand_dims(in_dim, 0), other=0.0)
    q = gl.load(Q + h * D + cols, mask=in_dim, other=0.0)
    s = gl.sum(lat * gl.expand_dims(q, 0), axis=1) * scale
    s = gl.where(valid, s, float("-inf"))
    sink = gl.load(Sinks + h)
    m = gl.maximum(gl.max(s, axis=0), sink)
    p = gl.exp(s - m)
    p = p / (gl.sum(p, axis=0) + gl.exp(sink - m))
    out = gl.sum(lat * gl.expand_dims(p, 1), axis=0)
    gl.store(Out + h * D + cols, out, mask=in_dim)


# ---------------------------------------------------------------------------
# Ops: Gluon on the GPU at inference time, PyTorch otherwise
# ---------------------------------------------------------------------------
class LayerNorm(nn.LayerNorm):
    def forward(self, input):
        if not gluon_active(input):
            return super().forward(input)
        N = input.shape[-1]
        x = input.contiguous()
        out = torch.empty_like(x)
        layernorm_kernel[(x.numel() // N,)](
            x, self.weight, self.bias, out, N, self.eps,
            BLOCK=triton.next_power_of_2(N), NUM_WARPS=NUM_WARPS, num_warps=NUM_WARPS,
        )
        return out


class RMSNorm(nn.RMSNorm):
    def __init__(self, dim, eps=1e-6):
        super().__init__(dim, eps=eps)

    def forward(self, x):
        if not gluon_active(x):
            return super().forward(x)
        N = x.shape[-1]
        x = x.contiguous()
        out = torch.empty_like(x)
        rmsnorm_kernel[(x.numel() // N,)](
            x, self.weight, out, N, self.eps,
            BLOCK=triton.next_power_of_2(N), NUM_WARPS=NUM_WARPS, num_warps=NUM_WARPS,
        )
        return out


def masked_softmax(scores, mask, scale, sinks=None):
    """softmax(scale * scores) over the last dim, keeping only entries where mask is True.

    scores: (B, H, T, S). mask: bool, broadcastable to scores. Every row must keep
    at least one entry. sinks: optional (H,) logits that join each row's softmax
    with no value attached, so the returned row can sum to less than 1.
    """
    B, H, T, S = scores.shape
    if not gluon_active(scores) or S > MAX_ROW:
        logits = (scores * scale).masked_fill(~mask, float("-inf"))
        if sinks is None:
            return F.softmax(logits, dim=-1)
        sink_col = sinks.view(1, H, 1, 1).expand(B, H, T, 1)
        return F.softmax(torch.cat([logits, sink_col], dim=-1), dim=-1)[..., :-1]
    scores = scores.contiguous()
    mask = mask.expand_as(scores).contiguous().to(torch.uint8)
    out = torch.empty_like(scores)
    masked_softmax_kernel[(scores.numel() // S,)](
        scores, mask, scores if sinks is None else sinks.contiguous(), out, S, T, H, scale,
        HAS_SINK=sinks is not None,
        BLOCK=triton.next_power_of_2(S), NUM_WARPS=NUM_WARPS, num_warps=NUM_WARPS,
    )
    return out


def selected_attention(q, raw, blocks, ratio, first, pos, sinks, scale):
    """Attention of one query over AlphaSharpe's exact branch, in latent space.

    q: (H, D) query, already absorbed into the latent space. raw: (capacity, D) latent
    cache, valid up to row `pos`. blocks: (n,) ids of the selected blocks of `ratio`
    tokens. The entries are the selected blocks' tokens before `first` plus the window
    first..pos, with one sink per head. Returns (H, D), attention-weighted latents.
    Blocks are read whole (contiguous rows), never token by token.
    """
    H, D = q.shape
    n_entries = blocks.numel() * ratio + pos + 1 - first
    if gluon_active(q) and triton.next_power_of_2(n_entries) * triton.next_power_of_2(D) <= 16384:
        out = torch.empty_like(q)
        selected_attention_kernel[(H,)](
            q.contiguous(), raw, blocks.contiguous(), sinks.contiguous(), out,
            blocks.numel(), first, pos, D, scale,
            R=ratio, BLOCK_N=triton.next_power_of_2(n_entries), BLOCK_D=triton.next_power_of_2(D),
            NUM_WARPS=NUM_WARPS, num_warps=NUM_WARPS,
        )
        return out
    window = raw[first : pos + 1]  # a view: no copy
    scores, values, keep = [q @ window.T], [window], [torch.ones(window.shape[0], dtype=torch.bool, device=q.device)]
    if blocks.numel():
        whole_blocks = raw[: raw.shape[0] // ratio * ratio].view(-1, ratio, D)
        chosen = whole_blocks.index_select(0, blocks).flatten(0, 1)  # copies n contiguous blocks
        tokens = (blocks[:, None] * ratio + torch.arange(ratio, device=q.device)).flatten()
        scores.insert(0, q @ chosen.T)
        values.insert(0, chosen)
        keep.insert(0, tokens < first)  # tokens already in the window are skipped
    att = masked_softmax(torch.cat(scores, -1).view(1, H, 1, -1), torch.cat(keep), scale, sinks).view(H, -1)
    return sum(a @ v for a, v in zip(att.split([v.shape[0] for v in values], dim=-1), values))


def _elementwise(kernel, inputs, *scalars):
    inputs = [t.contiguous() for t in inputs]
    out = torch.empty_like(inputs[0])
    BLOCK = 1024
    n = out.numel()
    kernel[(triton.cdiv(n, BLOCK),)](
        *inputs, out, n, *scalars, BLOCK=BLOCK, NUM_WARPS=NUM_WARPS, num_warps=NUM_WARPS
    )
    return out


def gelu(x):
    return _elementwise(gelu_kernel, [x]) if gluon_active(x) else F.gelu(x)


def swiglu(gate, up):
    return _elementwise(swiglu_kernel, [gate, up]) if gluon_active(gate) else F.silu(gate) * up


def swiglu_oss(gate, up, alpha=1.702, limit=7.0):
    """gpt-oss expert activation: clamp both halves, gate * sigmoid(alpha * gate) * (up + 1)."""
    if gluon_active(gate):
        return _elementwise(swiglu_oss_kernel, [gate, up], alpha, limit)
    gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return gate * torch.sigmoid(alpha * gate) * (up + 1)
