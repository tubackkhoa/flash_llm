"""
AlphaSharpe: a hybrid designed for fast generation, with a cache much smaller
than a Transformer's. It combines the parts of the gpt-oss, DeepSeek-V4-Flash
and Mamba-3 demo models that pay off at inference time, and drops the parts that
cost time per token.

Per generated token, what a model must read and compute grows with the context
in its attention layers and stays fixed everywhere else. So the design question
is: how few attention layers, reading how few cached entries per token, while
keeping the exact recall that only attention gives.

Layers (4, like the other demo models): [Mamba-3, Mamba-3, attention, Mamba-3]

  Mamba-3 mixers (from Mamba-3), 3 of the 4 layers
      Constant work and a fixed-size state per token at any context length.
      They also carry position information, which lets the attention layer use
      no positional encoding (NoPE), as in Mamba-3's hybrid models.

  One selective latent-attention layer, placed after two Mamba-3 layers
      * MLA latent (from DeepSeek): keys and values are up-projections of one
        small latent per token. All heads read the same cached latents.
      * NoPE makes MLA weight absorption complete: the latent -> key projection
        folds into the query and latent -> value is applied after attention.
        DeepSeek needs an extra decoupled RoPE key per entry because RoPE breaks
        absorption; here it isn't needed.
      * Two branches, mixed by learned per-head gates (the structure of
        DeepSeek's Native Sparse Attention, NSA):
          compressed  every 16 tokens pooled into one latent (as in DeepSeek
                      HCA); each token attends over all of them: coarse context
          exact       the original latents of the 4 blocks the compressed
                      branch attends to most, plus the last 16 tokens: at most
                      80 entries, at any context length
        The selection reuses the compressed branch's attention weights, so it
        needs no separate indexer and no extra loss (unlike DeepSeek's CSA).
        Each branch has its own softmax, so the exact branch stays sharp however
        long the context grows. An earlier version kept only the compressed
        branch; it could not recall exact tokens more than 16 back
        (bench_recall.py).
      * Attention sinks (from gpt-oss), one per head in each branch, let a head
        attend to nothing.

  Mixture-of-experts MLP in every layer (DeepSeekMoE / gpt-oss)
      One shared expert + 8 routed SwiGLU experts, top-2, sigmoid gating with
      auxiliary-loss-free bias balancing (DeepSeek-V3). Generation gathers the
      2 chosen experts' stacked weights and reads no others.

Left out on purpose: mHC (DeepSeek), 20 Sinkhorn iterations around every
sublayer for every token; sliding-window attention layers (gpt-oss, DeepSeek),
which Mamba-3 layers replace with a constant-size state; multi-token prediction
(DeepSeek), which is training-only unless used for speculative decoding.

Memory and reads per token, at context N with a latent of Dc floats:
  held in memory   3 fixed Mamba-3 states + (N + N/16) * Dc floats: every token's
                   latent must be kept so the exact branch can fetch any block.
                   This grows linearly with N, like any attention cache (gpt-oss
                   demo: 128 floats per token; DeepSeek demo: about 30).
  read per token   N/16 compressed entries + at most 80 original latents. The
                   original latents of unselected blocks are not read, so in a
                   large deployment they could sit in slower memory (host RAM)
                   and only the chosen blocks be fetched.

What this demo does not show, and a large-scale version would need:
  * Routed experts in training (expert_compute): "dense" runs all 8 experts on
    every token and weights the unchosen ones by zero, which is exact and
    fastest at dim 64 but does 4x the routed FLOPs; "grouped" sorts tokens by
    expert and runs each expert on its own tokens only, the layout a grouped
    GEMM kernel takes. "auto" (default) switches to grouped above dim 256.
  * The exact branch reads selected blocks from anywhere in the cache. Blocks
    are read whole (16 contiguous latents), and on an NVIDIA GPU the Gluon
    kernel selected_attention_kernel reads them in place, with no gather copy.
    At large batch sizes a production kernel would also batch sequences and use
    bigger blocks (NSA uses 64 tokens) for fuller memory transactions.
  * One attention layer can do one exact lookup per token, and tasks that chain
    lookups (multi-hop recall) may need more. The demo has 4 layers and so one
    attention layer; larger configs keep the ratio instead (attn_every, see
    hybrid_layout): 12 layers give 3 attention layers. Only single-hop recall
    is tested here (bench_recall.py).
"""

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gluon_ops import RMSNorm, masked_softmax, selected_attention, swiglu
from .kv_cache import Buffer, Cache, attend
from .tiny_mamba3 import Mamba3Mixer


def hybrid_layout(n_layer, attn_every=4):
    """One attention layer in every `attn_every` layers, each after attn_every - 2 Mamba-3
    layers, so the first layer is always Mamba-3 (NoPE attention needs position
    information from below). hybrid_layout(4) = (mamba, mamba, attn, mamba);
    hybrid_layout(12) has 3 attention layers, so lookups can be chained."""
    assert attn_every >= 2
    return tuple("attn" if i > 0 and i % attn_every == attn_every - 2 else "mamba" for i in range(n_layer))


@dataclass
class AlphaSharpeConfig:
    vocab_size: int
    block_size: int = 64  # training context
    dim: int = 64
    n_layer: int = 4
    attn_every: int = 4  # one attention layer per this many layers
    layer_types: tuple | None = None  # default: hybrid_layout(n_layer, attn_every)
    # Mamba-3 layers
    d_state: int = 16
    expand: int = 2
    mamba_head_dim: int = 16
    # Latent attention layer
    n_head: int = 4
    head_dim: int = 16
    kv_latent: int = 16  # floats cached per token (32 recalled no better and learned slower)
    window: int = 16  # uncompressed recent tokens
    ratio: int = 16  # tokens pooled into one compressed entry, and the size of a selectable block
    top_blocks: int = 4  # blocks read exactly per query (NSA: 16 blocks of 64 tokens)
    # MoE
    n_routed: int = 8
    n_active: int = 2
    expert_dim: int = 14
    shared_dim: int = 20
    balance_speed: float = 1e-3
    # How training computes the routed experts:
    #   "dense"    every expert on every token, unchosen ones weighted by zero: exact,
    #              and fastest when experts are tiny, but n_routed / n_active times the FLOPs
    #   "grouped"  tokens sorted by expert, each expert runs on its own tokens only
    #   "auto"     dense up to dim 256, grouped above
    expert_compute: str = "auto"

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = hybrid_layout(self.n_layer, self.attn_every)
        assert self.layer_types[0] == "mamba", "the first layer must be Mamba-3 (NoPE attention needs positions)"
        assert self.expert_compute in ("auto", "dense", "grouped")


# ---------------------------------------------------------------------------
# Selective latent attention: MLA + NoPE + compressed branch + exact selected blocks
# ---------------------------------------------------------------------------
class SelectiveLatentAttention(nn.Module):
    """Two branches over the same cached latents, mixed by learned per-head gates:
        compressed  one pooled latent per completed block of `ratio` tokens: coarse,
                    covers the whole context
        exact       the original latents of the `top_blocks` blocks the compressed
                    branch attends to most, plus the last `window` tokens: at most
                    window + top_blocks * ratio entries, at any context length
    Each branch has its own softmax and sinks, so the exact branch stays sharp however
    many compressed entries there are."""

    def __init__(self, cfg: AlphaSharpeConfig):
        super().__init__()
        self.cfg = cfg
        H, Dh, Dc = cfg.n_head, cfg.head_dim, cfg.kv_latent
        self.wq = nn.Linear(cfg.dim, H * Dh, bias=False)
        self.w_down = nn.Linear(cfg.dim, Dc, bias=False)  # token -> latent (what is cached)
        self.kv_norm = RMSNorm(Dc)
        self.w_uk = nn.Linear(Dc, H * Dh, bias=False)  # latent -> per-head keys
        self.w_uv = nn.Linear(Dc, H * Dh, bias=False)  # latent -> per-head values
        self.wo = nn.Linear(H * Dh, cfg.dim, bias=False)
        self.pool = nn.Linear(Dc, 1)  # softmax weights for pooling a block of latents
        self.gate = nn.Linear(cfg.dim, 2 * H)  # per head: weight of the exact and compressed branches
        self.sinks_exact = nn.Parameter(torch.zeros(H))
        self.sinks_cmp = nn.Parameter(torch.zeros(H))

    def compress(self, block):
        """(..., ratio, Dc) latents -> (..., Dc), a learned weighted average."""
        return (self.pool(block).softmax(dim=-2) * block).sum(-2)

    def forward(self, x):
        cfg = self.cfg
        H, Dh, r = cfg.n_head, cfg.head_dim, cfg.ratio
        B, T, _ = x.shape
        scale = 1 / math.sqrt(Dh)
        q = self.wq(x).view(B, T, H, Dh).transpose(1, 2)
        latent = self.kv_norm(self.w_down(x))  # (B, T, Dc)
        k = self.w_uk(latent).view(B, T, H, Dh).transpose(1, 2)
        v = self.w_uv(latent).view(B, T, H, Dh).transpose(1, 2)

        pos = torch.arange(T, device=x.device)
        dist = pos[:, None] - pos[None, :]
        exact_mask = (dist >= 0) & (dist < cfg.window)  # the last `window` tokens
        out_cmp = torch.zeros_like(q)
        nb = T // r
        if nb:
            latent_cmp = self.compress(latent[:, : nb * r].unflatten(1, (nb, r)))  # (B, nb, Dc)
            k_cmp = self.w_uk(latent_cmp).view(B, nb, H, Dh).transpose(1, 2)
            v_cmp = self.w_uv(latent_cmp).view(B, nb, H, Dh).transpose(1, 2)
            done = ((torch.arange(nb, device=x.device) + 1) * r - 1)[None, :] <= pos[:, None]  # (T, nb)
            att_cmp = masked_softmax(q @ k_cmp.transpose(-2, -1), done, scale, self.sinks_cmp)
            out_cmp = att_cmp @ v_cmp

            # Selection: the completed blocks with the most compressed attention (summed over
            # heads) are read exactly. No separate indexer and no extra loss.
            importance = att_cmp.detach().sum(1).masked_fill(~done, -1.0)  # (B, T, nb)
            top = importance.topk(min(cfg.top_blocks, nb), dim=-1).indices
            chosen = torch.zeros(B, T, nb, dtype=torch.bool, device=x.device).scatter(-1, top, True) & done
            chosen = chosen.repeat_interleave(r, dim=-1)  # block -> its tokens
            tail = torch.zeros(B, T, T - nb * r, dtype=torch.bool, device=x.device)
            exact_mask = (exact_mask | torch.cat([chosen, tail], dim=-1)).unsqueeze(1)  # (B, 1, T, T)

        out_exact = masked_softmax(q @ k.transpose(-2, -1), exact_mask, scale, self.sinks_exact) @ v
        g = torch.sigmoid(self.gate(x)).view(B, T, H, 2).transpose(1, 2)  # (B, H, T, 2)
        out = g[..., :1] * out_exact + g[..., 1:] * out_cmp
        return self.wo(out.transpose(1, 2).reshape(B, T, H * Dh))

    def new_cache(self, max_tokens, device):
        cfg = self.cfg
        return {"raw": Buffer((), max_tokens, cfg.kv_latent, device),
                "cmp": Buffer((), max_tokens, cfg.kv_latent, device, tokens_per_entry=cfg.ratio)}

    def decode(self, x, cache, pos):
        """One new token x: (1, dim) at position `pos`. Reads every compressed entry once
        and at most window + top_blocks * ratio original latents."""
        cfg = self.cfg
        H, Dh, Dc, r = cfg.n_head, cfg.head_dim, cfg.kv_latent, cfg.ratio
        scale = 1 / math.sqrt(Dh)
        everything = x.new_ones((), dtype=torch.bool)  # every compressed entry is visible
        cache["raw"].append(self.kv_norm(self.w_down(x)))
        raw = cache["raw"].view()  # (pos + 1, Dc)
        if (pos + 1) % r == 0:  # a block just completed: pool it into one entry
            cache["cmp"].append(self.compress(raw[-r:]).unsqueeze(0))
        cmp = cache["cmp"].view()

        # Weight absorption: query -> latent space, so cached latents are never expanded
        q = self.wq(x).view(H, Dh)
        q_latent = torch.einsum("hd,hdc->hc", q, self.w_uk.weight.view(H, Dh, Dc))  # (H, Dc)

        ctx_cmp = q_latent.new_zeros(H, Dc)
        top = torch.zeros(0, dtype=torch.long, device=x.device)
        if cmp.shape[0]:
            att_cmp = masked_softmax((q_latent @ cmp.T).view(1, H, 1, -1), everything, scale, self.sinks_cmp)
            att_cmp = att_cmp.view(H, -1)
            ctx_cmp = attend(att_cmp, cmp)  # (H, Dc)
            top = att_cmp.sum(0).topk(min(cfg.top_blocks, cmp.shape[0])).indices
        # Exact branch: the selected blocks, read whole from the cache, plus the window
        first = max(0, pos - cfg.window + 1)
        ctx_exact = selected_attention(q_latent, cache["raw"].data, top, r, first, pos, self.sinks_exact, scale)

        g = torch.sigmoid(self.gate(x)).view(H, 2)
        ctx = g[:, :1] * ctx_exact + g[:, 1:] * ctx_cmp
        out = torch.einsum("hc,hdc->hd", ctx, self.w_uv.weight.view(H, Dh, Dc))  # latent -> value, per head
        return self.wo(out.reshape(1, H * Dh))

    def cache_floats(self, context):
        cfg = self.cfg
        return (context + context // cfg.ratio) * cfg.kv_latent


# ---------------------------------------------------------------------------
# MoE: shared expert + routed experts with stacked weights
# ---------------------------------------------------------------------------
def stacked_linear(E, fan_in, fan_out):
    bound = 1 / math.sqrt(fan_in)  # same initialisation as nn.Linear
    return nn.Parameter(torch.empty(E, fan_in, fan_out).uniform_(-bound, bound))


class MoE(nn.Module):
    def __init__(self, cfg: AlphaSharpeConfig):
        super().__init__()
        E, d, h = cfg.n_routed, cfg.dim, cfg.expert_dim
        self.E, self.k = E, cfg.n_active
        self.w_gate, self.w_up, self.w_down = stacked_linear(E, d, h), stacked_linear(E, d, h), stacked_linear(E, h, d)
        self.shared_gate = nn.Linear(d, cfg.shared_dim, bias=False)
        self.shared_up = nn.Linear(d, cfg.shared_dim, bias=False)
        self.shared_down = nn.Linear(cfg.shared_dim, d, bias=False)
        self.router = nn.Linear(d, E, bias=False)
        self.dense = cfg.expert_compute == "dense" or (cfg.expert_compute == "auto" and d <= 256)
        # Auxiliary-loss-free balancing (DeepSeek-V3): a bias used only to choose
        # experts, nudged toward under-used ones after each step
        self.balance_bias: torch.Tensor
        self.register_buffer("balance_bias", torch.zeros(E))
        self.load: torch.Tensor
        self.register_buffer("load", torch.zeros(E), persistent=False)

    def shared(self, x):
        return self.shared_down(swiglu(self.shared_gate(x), self.shared_up(x)))

    def route(self, x):
        scores = torch.sigmoid(self.router(x))
        idx = (scores + self.balance_bias).topk(self.k, dim=-1).indices
        weights = scores.gather(-1, idx)
        return idx, weights / weights.sum(-1, keepdim=True)

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        idx, weights = self.route(x)
        routed = self.routed_dense(x, idx, weights) if self.dense else self.routed_grouped(x, idx, weights)
        out = routed + self.shared(x)
        if self.training:
            self.load.copy_(torch.bincount(idx.flatten(), minlength=self.E))
        return out.view(shape)

    def routed_dense(self, x, idx, weights):
        """Every expert on every token; unchosen ones get weight 0. Exact, but does
        n_routed / n_active times the routed FLOPs: only for tiny experts."""
        gates = torch.zeros(x.shape[0], self.E, device=x.device).scatter(1, idx, weights)
        h = swiglu(torch.einsum("nd,edh->neh", x, self.w_gate), torch.einsum("nd,edh->neh", x, self.w_up))
        return torch.einsum("neh,ehd->nd", h * gates[..., None], self.w_down)

    def routed_grouped(self, x, idx, weights):
        """Each expert runs only on the tokens routed to it. Token copies are sorted by
        expert so each expert's inputs are one contiguous slice: the layout a grouped
        GEMM kernel takes (e.g. torch._grouped_mm on recent NVIDIA GPUs), which would
        replace the loop below with a single launch."""
        expert = idx.flatten()  # (tokens * k,): expert of each (token, slot)
        order = expert.argsort(stable=True)
        token = order // self.k  # which token each sorted row comes from
        xs = x[token]
        counts = torch.bincount(expert, minlength=self.E).tolist()
        outs = [
            swiglu(xe @ self.w_gate[e], xe @ self.w_up[e]) @ self.w_down[e]
            for e, xe in enumerate(xs.split(counts)) if counts[e]
        ]
        y = torch.cat(outs) * weights.flatten()[order, None]
        return torch.zeros_like(x).index_add(0, token, y)

    def decode(self, x):
        """One token x: (1, dim). Reads only the chosen experts' weights."""
        idx, weights = self.route(x[0])
        h = swiglu(torch.einsum("d,kdh->kh", x[0], self.w_gate[idx]), torch.einsum("d,kdh->kh", x[0], self.w_up[idx]))
        return torch.einsum("kh,khd->d", h * weights[:, None], self.w_down[idx])[None] + self.shared(x)

    @torch.no_grad()
    def update_balance(self, speed):
        self.balance_bias += speed * torch.sign(self.load.mean() - self.load)

    def idle_params(self):
        """Parameters of the routed experts a token does not use."""
        per_expert = (self.w_gate[0].numel() + self.w_up[0].numel() + self.w_down[0].numel())
        return (self.E - self.k) * per_expert


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, cfg: AlphaSharpeConfig, kind: str):
        super().__init__()
        self.kind = kind
        self.mixer_norm = RMSNorm(cfg.dim, eps=1e-5)
        if kind == "mamba":
            self.mixer = Mamba3Mixer(cfg.dim, cfg.d_state, cfg.expand, cfg.mamba_head_dim)
        else:
            self.mixer = SelectiveLatentAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.dim, eps=1e-5)
        self.moe = MoE(cfg)

    def forward(self, x):
        x = x + self.mixer(self.mixer_norm(x))
        return x + self.moe(self.mlp_norm(x))

    def decode(self, x, cache, pos):
        if isinstance(self.mixer, Mamba3Mixer):
            x = x + self.mixer.decode(self.mixer_norm(x), cache)
        else:
            x = x + self.mixer.decode(self.mixer_norm(x), cache, pos)
        return x + self.moe.decode(self.mlp_norm(x))


class TinyAlphaSharpe(nn.Module):
    name = "AlphaSharpe"

    def __init__(self, cfg: AlphaSharpeConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg, kind) for kind in cast(tuple, cfg.layer_types))
        self.norm = RMSNorm(cfg.dim, eps=1e-5)
        self.unembed = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

    @property
    def layers(self) -> list[Block]:
        return cast(list[Block], list(self.blocks))

    def forward(self, idx):
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        return self.unembed(self.norm(x))

    def loss(self, idx, targets):
        """Returns (loss to optimise, next-token cross-entropy). No auxiliary losses."""
        ce = F.cross_entropy(self(idx).flatten(0, 1), targets.flatten())
        return ce, ce

    def after_step(self):
        for block in self.layers:
            block.moe.update_balance(self.cfg.balance_speed)

    def param_counts(self):
        """(total, active per token): each token uses the shared expert and n_active routed ones."""
        total = sum(p.numel() for p in self.parameters())
        return total, total - sum(block.moe.idle_params() for block in self.layers)

    def new_cache(self, max_tokens, device):
        return Cache([
            b.mixer.new_state(device) if isinstance(b.mixer, Mamba3Mixer) else b.mixer.new_cache(max_tokens, device)
            for b in self.layers
        ])

    @torch.no_grad()
    def decode_step(self, token, cache):
        """Generate one token (shape (1,)), return its logits."""
        x = self.embed(token)
        for block, layer_cache in zip(self.layers, cache.layers):
            x = block.decode(x, layer_cache, cache.pos)
        cache.pos += 1
        return self.unembed(self.norm(x))[0]

    def kv_cache_floats(self, context):
        """Floats kept per sequence: fixed Mamba-3 states + the attention layer's latents."""
        total = 0
        for b in self.layers:
            if isinstance(b.mixer, Mamba3Mixer):
                total += b.mixer.state_floats()
            else:
                total += b.mixer.cache_floats(context)
        return total
