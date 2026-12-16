"""
A tiny model in the style of OpenAI's gpt-oss (August 2025), the most recent
GPT architecture with a public description.

What the gpt-oss model card describes (gpt-oss-20b: 21B total / 3.6B active
params; gpt-oss-120b: 117B / 5.1B):
  * Pre-norm Transformer with RMSNorm and RoPE positions (no learned position table)
  * Attention alternates between a 128-token sliding window ("banded") and full
    attention, layer by layer
  * Grouped-query attention: many query heads share fewer key/value heads
  * Attention sinks: each head has a learned bias in the softmax denominator,
    so it can choose to attend to nothing
  * A mixture-of-experts MLP in every layer: 32 (20b) or 128 (120b) experts,
    top-4 per token, no shared expert, gated SwiGLU with clamping and a
    residual (+1) on the linear half

Compared with GPT-2 (tiny_gpt.py): RMSNorm instead of LayerNorm, RoPE instead
of a learned position table, GQA + sinks + sliding windows instead of full
multi-head attention, and an MoE of SwiGLU experts instead of a dense GELU MLP.

Scaled down here: context 64, window 16, 4 layers [sliding, full, sliding, full],
4 query heads sharing 2 key/value heads, 8 experts with top-2 (the same expert
counts as the DeepSeek-style model). Plain RoPE: gpt-oss's YaRN scaling only
matters when stretching the context length.
(assumed) The router softmaxes over the top-k logits. How gpt-oss balanced its
experts in training isn't public, so this uses the standard Switch-Transformer
auxiliary loss.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gluon_ops import RMSNorm, masked_softmax, swiglu_oss
from .kv_cache import Buffer, Cache, Window, attend


@dataclass
class GPTOSSConfig:
    vocab_size: int
    block_size: int = 64
    dim: int = 64
    n_layer: int = 4  # even layers use a sliding window, odd layers full attention
    n_head: int = 4  # query heads
    n_kv_head: int = 2  # key/value heads, each shared by n_head / n_kv_head query heads
    head_dim: int = 16
    window: int = 16  # gpt-oss: 128
    rope_base: float = 150000.0
    n_experts: int = 8  # gpt-oss: 32 or 128
    n_active: int = 2  # gpt-oss: 4
    expert_dim: int = 24  # hidden size of one expert
    swiglu_alpha: float = 1.702
    swiglu_limit: float = 7.0
    balance_weight: float = 0.01


def rope_tables(dim, length, base):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.outer(torch.arange(length).float(), inv_freq)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def rope_at(pos, dim, base, device):
    """cos/sin for one position (for generating beyond the precomputed table)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    angles = torch.cat([pos * inv_freq, pos * inv_freq])
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class Attention(nn.Module):
    """Grouped-query attention with attention sinks, sliding-window or full."""

    def __init__(self, cfg: GPTOSSConfig, sliding: bool):
        super().__init__()
        self.cfg = cfg
        H, KV, hd = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        self.qkv = nn.Linear(cfg.dim, (H + 2 * KV) * hd)
        self.out = nn.Linear(H * hd, cfg.dim)
        self.sinks = nn.Parameter(torch.zeros(H))  # one learned "attend to nothing" logit per head
        self.window = cfg.window if sliding else None

    def forward(self, x, cos, sin):
        cfg = self.cfg
        H, KV, hd = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split([H * hd, KV * hd, KV * hd], dim=-1)
        q = apply_rope(q.view(B, T, H, hd).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, KV, hd).transpose(1, 2), cos, sin)
        v = v.view(B, T, KV, hd).transpose(1, 2)
        # Each key/value head serves a group of H / KV query heads
        k = k.repeat_interleave(H // KV, dim=1)
        v = v.repeat_interleave(H // KV, dim=1)

        pos = torch.arange(T, device=x.device)
        dist = pos[:, None] - pos[None, :]
        mask = dist >= 0  # causal
        if self.window:
            mask = mask & (dist < self.window)  # only the last `window` tokens
        att = masked_softmax(q @ k.transpose(-2, -1), mask, 1 / math.sqrt(hd), self.sinks)
        return self.out((att @ v).transpose(1, 2).reshape(B, T, H * hd))

    def decode(self, x, cache, cos, sin):
        """One new token x: (1, dim). The cache is a Window in sliding layers, a Buffer otherwise."""
        cfg = self.cfg
        H, KV, hd = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        G = H // KV  # query heads per key/value head
        q, k, v = self.qkv(x).split([H * hd, KV * hd, KV * hd], dim=-1)
        q = apply_rope(q.view(KV, G, hd), cos, sin)
        cache["k"].append(apply_rope(k.view(KV, 1, hd), cos, sin))
        cache["v"].append(v.view(KV, 1, hd))
        K, V = cache["k"].view(), cache["v"].view()  # (KV, S, hd), read without copying
        scores = (q @ K.transpose(1, 2)).view(1, H, 1, -1)
        att = masked_softmax(scores, scores.new_ones((), dtype=torch.bool), 1 / math.sqrt(hd), self.sinks)
        return self.out(attend(att.view(KV, G, -1), V).reshape(1, H * hd))


class Expert(nn.Module):
    def __init__(self, cfg: GPTOSSConfig):
        super().__init__()
        self.cfg = cfg
        self.w_gate = nn.Linear(cfg.dim, cfg.expert_dim)
        self.w_up = nn.Linear(cfg.dim, cfg.expert_dim)
        self.w_down = nn.Linear(cfg.expert_dim, cfg.dim)

    def forward(self, x):
        h = swiglu_oss(self.w_gate(x), self.w_up(x), self.cfg.swiglu_alpha, self.cfg.swiglu_limit)
        return self.w_down(h)


class MoE(nn.Module):
    def __init__(self, cfg: GPTOSSConfig):
        super().__init__()
        self.E, self.k = cfg.n_experts, cfg.n_active
        self.router = nn.Linear(cfg.dim, cfg.n_experts)
        self.experts = nn.ModuleList(Expert(cfg) for _ in range(cfg.n_experts))

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        logits = self.router(x)
        top = logits.topk(self.k, dim=-1)
        idx, weights = top.indices, top.values.softmax(dim=-1)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            rows, slot = (idx == e).nonzero(as_tuple=True)
            if rows.numel():
                out = out.index_add(0, rows, expert(x[rows]) * weights[rows, slot, None])

        aux = x.new_zeros(())
        if torch.is_grad_enabled():
            # Switch-Transformer balance loss: E * sum_e (share of picks) * (mean router prob)
            picks = torch.bincount(idx.flatten(), minlength=self.E).float() / idx.numel()
            aux = self.E * (picks * logits.softmax(dim=-1).mean(0)).sum()
        return out.view(shape), aux


class Block(nn.Module):
    def __init__(self, cfg: GPTOSSConfig, sliding: bool):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, eps=1e-5)
        self.attn = Attention(cfg, sliding)
        self.mlp_norm = RMSNorm(cfg.dim, eps=1e-5)
        self.moe = MoE(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        y, aux = self.moe(self.mlp_norm(x))
        return x + y, aux

    def decode(self, x, cache, cos, sin):
        x = x + self.attn.decode(self.attn_norm(x), cache, cos, sin)
        return x + self.moe(self.mlp_norm(x))[0]


class TinyGPTOSS(nn.Module):
    name = "gpt-oss style"

    def __init__(self, cfg: GPTOSSConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg, sliding=i % 2 == 0) for i in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.dim, eps=1e-5)
        self.unembed = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        cos, sin = rope_tables(cfg.head_dim, cfg.block_size, cfg.rope_base)
        self.cos: torch.Tensor
        self.sin: torch.Tensor
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def run(self, idx):
        T = idx.shape[1]
        x, aux = self.embed(idx), 0.0
        for block in self.blocks:
            x, a = block(x, self.cos[:T], self.sin[:T])
            aux = aux + a
        return self.unembed(self.norm(x)), aux

    def forward(self, idx):
        return self.run(idx)[0]

    def loss(self, idx, targets):
        """Returns (loss to optimise, next-token cross-entropy)."""
        logits, aux = self.run(idx)
        ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return ce + self.cfg.balance_weight * aux, ce

    def after_step(self):
        pass

    def param_counts(self):
        """(total, active per token): each token uses n_active of the n_experts experts."""
        total = sum(p.numel() for p in self.parameters())
        per_expert = sum(p.numel() for p in self.blocks[0].moe.experts[0].parameters())
        idle = self.cfg.n_layer * (self.cfg.n_experts - self.cfg.n_active) * per_expert
        return total, total - idle

    def new_cache(self, max_tokens, device):
        cfg = self.cfg
        KV, hd = cfg.n_kv_head, cfg.head_dim
        layers = []
        for i in range(cfg.n_layer):
            if i % 2 == 0:  # sliding window: only the last `window` tokens are kept
                layers.append({"k": Window((KV,), cfg.window, hd, device), "v": Window((KV,), cfg.window, hd, device)})
            else:
                layers.append({"k": Buffer((KV,), max_tokens, hd, device), "v": Buffer((KV,), max_tokens, hd, device)})
        return Cache(layers)

    @torch.no_grad()
    def decode_step(self, token, cache):
        """Generate with a KV cache: process one token (shape (1,)), return its logits."""
        cos, sin = rope_at(cache.pos, self.cfg.head_dim, self.cfg.rope_base, token.device)
        x = self.embed(token)
        for block, layer_cache in zip(self.blocks, cache.layers):
            x = block.decode(x, layer_cache, cos, sin)
        cache.pos += 1
        return self.unembed(self.norm(x))[0]

    def kv_cache_floats(self, context):
        """Floats cached per sequence: K and V for each key/value head; sliding-window
        layers only need the last `window` tokens."""
        cfg = self.cfg
        per_token = 2 * cfg.n_kv_head * cfg.head_dim
        total = 0
        for i in range(cfg.n_layer):
            total += (min(context, cfg.window) if i % 2 == 0 else context) * per_token
        return total
