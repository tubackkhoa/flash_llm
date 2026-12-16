"""
The classic GPT-2-style Transformer (2019).

    tokens -> token embedding + learned position embedding
           -> N x [ LayerNorm -> causal multi-head attention -> residual
                    LayerNorm -> MLP (GELU)                  -> residual ]
           -> LayerNorm -> Linear -> logits
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gluon_ops import LayerNorm, gelu, masked_softmax
from .kv_cache import Buffer, Cache, attend


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 64  # max context length
    dim: int = 64  # embedding dimension
    n_head: int = 4
    n_layer: int = 4


class CausalSelfAttention(nn.Module):
    """Each token looks at every previous token and mixes in its information."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.dim // cfg.n_head
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim)  # Query, Key, Value in one go
        self.proj = nn.Linear(cfg.dim, cfg.dim)
        causal = torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool).tril()
        self.causal: torch.Tensor
        self.register_buffer("causal", causal, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Attention(Q, K, V) = softmax(Q K^T / sqrt(d)) V, token t sees tokens <= t
        att = masked_softmax(q @ k.transpose(-2, -1), self.causal[:T, :T], 1 / math.sqrt(self.head_dim))
        out = (att @ v).transpose(1, 2).reshape(B, T, C)  # concat heads
        return self.proj(out)

    def decode(self, x, cache):
        """One new token x: (1, C). Adds its K and V to the cache, attends to all cached tokens."""
        H, hd = self.n_head, self.head_dim
        q, k, v = self.qkv(x).split(x.shape[-1], dim=-1)
        cache["k"].append(k.view(H, 1, hd))
        cache["v"].append(v.view(H, 1, hd))
        K, V = cache["k"].view(), cache["v"].view()  # (H, S, hd)
        scores = q.view(H, 1, hd) @ K.transpose(1, 2)  # (H, 1, S)
        att = masked_softmax(scores.unsqueeze(0), scores.new_ones((), dtype=torch.bool), 1 / math.sqrt(hd))
        return self.proj(attend(att[0], V).reshape(1, H * hd))


class MLP(nn.Module):
    """Feed-forward network applied to each token on its own."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.dim, 4 * cfg.dim)
        self.proj = nn.Linear(4 * cfg.dim, cfg.dim)

    def forward(self, x):
        return self.proj(gelu(self.fc(x)))


class Block(nn.Module):
    """Pre-norm Transformer block: attention + MLP, each with a residual."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = LayerNorm(cfg.dim)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = LayerNorm(cfg.dim)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # tokens communicate
        x = x + self.mlp(self.ln2(x))  # tokens compute
        return x

    def decode(self, x, cache):
        x = x + self.attn.decode(self.ln1(x), cache)
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    name = "GPT-2 style"

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)  # what the token is
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.dim)  # where the token is
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = LayerNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size)

    def forward(self, idx):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        return self.lm_head(self.ln_f(self.blocks(x)))

    def loss(self, idx, targets):
        """Returns (loss to optimise, next-token cross-entropy)."""
        logits = self(idx)
        ce = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return ce, ce

    def after_step(self):
        pass

    def param_counts(self):
        """(total, active per token). Every weight is used for every token."""
        total = sum(p.numel() for p in self.parameters())
        return total, total

    def new_cache(self, max_tokens, device):
        H, hd = self.cfg.n_head, self.cfg.dim // self.cfg.n_head
        return Cache([
            {"k": Buffer((H,), max_tokens, hd, device), "v": Buffer((H,), max_tokens, hd, device)}
            for _ in range(self.cfg.n_layer)
        ])

    @torch.no_grad()
    def decode_step(self, token, cache):
        """Generate with a KV cache: process one token (shape (1,)), return its logits."""
        # The learned position table only has block_size rows (GPT-2 itself had 1,024),
        # so positions beyond it wrap around. That breaks quality, not speed.
        pos = torch.tensor([cache.pos % self.cfg.block_size], device=token.device)
        x = self.tok_emb(token) + self.pos_emb(pos)
        for block, layer_cache in zip(self.blocks, cache.layers):
            x = block.decode(x, layer_cache)
        cache.pos += 1
        return self.lm_head(self.ln_f(x))[0]

    def kv_cache_floats(self, context):
        """Floats cached per sequence for `context` tokens: K and V in every layer."""
        return self.cfg.n_layer * context * 2 * self.cfg.dim
