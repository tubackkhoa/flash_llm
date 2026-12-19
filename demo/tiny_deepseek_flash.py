"""
A tiny, simplified model in the style of DeepSeek-V4-Flash.

What V4-Flash is publicly described as having (284B total / 13B active params):
  * Multi-head latent attention (MLA-style): keys and values come from one small
    per-token latent vector, so the KV cache is much smaller.
  * Hybrid attention, 43 layers = 2 SWA + 21 CSA + 20 HCA, CSA and HCA interleaved:
      SWA  sliding-window attention over recent tokens only
      CSA  compressed sparse attention: every 4 tokens pooled into one KV entry,
           and a top-k "indexer" picks which compressed entries each query uses
      HCA  heavily compressed attention: every 128 tokens pooled into one entry,
           attended densely
    CSA and HCA also keep a 128-token window of uncompressed recent tokens.
  * mHC (manifold-constrained hyper-connections): 4 residual streams instead of
    one. Each sublayer reads a weighted mix of the streams (pre), writes its
    output back into each stream (post), and the streams are mixed by a 4x4
    doubly stochastic matrix (res), made with 20 Sinkhorn iterations.
  * DeepSeekMoE: 256 routed experts (6 active per token) + 1 shared expert,
    with hash-based routing in the first layers.
  * Multi-token prediction (MTP): an extra module trained to predict one more
    token ahead, dropped at inference.

Scaled down here: context 64, window 16, CSA ratio 4 with top-4, HCA ratio 16,
4 layers [SWA, CSA, HCA, CSA], 8 routed experts (top-2) + 1 shared.

The public descriptions I used don't give every formula. Where they don't, this
file uses DeepSeek-V3 / V3.2 / mHC-paper choices, marked "(assumed)" below:
learned softmax pooling for compression, the DSA-style indexer and its KL loss,
sigmoid gating with bias-based load balancing, the hash function, the mHC
weight parameterisation, and the depth-1 MTP block.

The compressed attention here is computed densely with masks, so it shows the
*pattern* of V4 attention but not its speed: the saving is in what a real
implementation has to compute and cache (see kv_cache_floats).
"""

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gluon_ops import RMSNorm, masked_softmax, swiglu
from .kv_cache import Buffer, Cache, Window, attend


@dataclass
class DeepSeekFlashConfig:
    vocab_size: int
    block_size: int = 64
    dim: int = 64
    layer_types: tuple = ("swa", "csa", "hca", "csa")
    # Multi-head latent attention
    n_head: int = 4
    head_dim: int = 16  # per-head q/k (no position) and v size
    rope_dim: int = 8  # decoupled RoPE part of q/k, key shared by all heads
    kv_latent: int = 32  # the per-token latent that keys and values come from
    # Hybrid attention
    window: int = 16  # uncompressed recent tokens (V4: 128)
    csa_ratio: int = 4  # tokens per compressed entry in CSA (V4: 4)
    csa_topk: int = 4  # compressed entries each query may use in CSA
    hca_ratio: int = 16  # tokens per compressed entry in HCA (V4: 128)
    indexer_dim: int = 16
    indexer_weight: float = 0.1
    # mHC
    n_streams: int = 4  # V4: hc_mult = 4
    sinkhorn_iters: int = 20  # V4: 20
    # MoE
    n_routed: int = 8
    n_active: int = 2  # routed experts per token
    n_shared: int = 1
    expert_dim: int = 12  # hidden size of one expert
    n_hash_layers: int = 1  # first layers route by token hash
    balance_speed: float = 1e-3
    # Multi-token prediction
    mtp_weight: float = 0.3


# ---------------------------------------------------------------------------
# Rotary position embedding (RoPE)
# ---------------------------------------------------------------------------
def rope_tables(dim, length, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.outer(torch.arange(length).float(), inv_freq)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def rope_at(pos, dim, device, base=10000.0):
    """cos/sin for one position (for generating beyond the precomputed table)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    angles = torch.cat([pos * inv_freq, pos * inv_freq])
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


# ---------------------------------------------------------------------------
# Attention: MLA + SWA / CSA / HCA
# ---------------------------------------------------------------------------
class HybridMLA(nn.Module):
    def __init__(self, cfg: DeepSeekFlashConfig, kind: str):
        super().__init__()
        self.cfg, self.kind = cfg, kind
        H, Dh, Dr, Dc = cfg.n_head, cfg.head_dim, cfg.rope_dim, cfg.kv_latent
        self.wq = nn.Linear(cfg.dim, H * (Dh + Dr), bias=False)
        self.wkv_down = nn.Linear(cfg.dim, Dc + Dr, bias=False)  # -> latent + RoPE key
        self.kv_norm = RMSNorm(Dc)
        self.wkv_up = nn.Linear(Dc, H * 2 * Dh, bias=False)  # latent -> per-head K and V
        self.wo = nn.Linear(H * Dh, cfg.dim, bias=False)

        self.ratio = {"swa": 0, "csa": cfg.csa_ratio, "hca": cfg.hca_ratio}[kind]
        if self.ratio:
            self.pool = nn.Linear(Dc, 1)  # (assumed) learned softmax weights within a block
        if kind == "csa":
            # (assumed) DeepSeek Sparse Attention-style "lightning indexer"
            self.idx_q = nn.Linear(cfg.dim, cfg.indexer_dim, bias=False)
            self.idx_k = nn.Linear(Dc, cfg.indexer_dim, bias=False)

    def forward(self, x, cos, sin):
        cfg = self.cfg
        H, Dh, Dr, Dc = cfg.n_head, cfg.head_dim, cfg.rope_dim, cfg.kv_latent
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device)

        q = self.wq(x).view(B, T, H, Dh + Dr).transpose(1, 2)
        q_nope, q_rope = q.split([Dh, Dr], dim=-1)
        q_rope = apply_rope(q_rope, cos, sin)
        latent, k_rope = self.wkv_down(x).split([Dc, Dr], dim=-1)
        latent = self.kv_norm(latent)  # (B, T, Dc): what gets cached per token
        k_rope = apply_rope(k_rope, cos, sin)  # (B, T, Dr), shared by all heads

        # Every layer: token t sees the uncompressed tokens t-window+1 .. t
        dist = pos[:, None] - pos[None, :]
        mask = ((dist >= 0) & (dist < cfg.window)).expand(B, T, T)

        aux = x.new_zeros(())
        indexer = None  # (indexer scores, completed-block mask) in CSA layers
        if self.ratio:
            # Pool each block of `ratio` tokens into one compressed KV entry
            m, nb = self.ratio, T // self.ratio
            blocks = latent[:, : nb * m].view(B, nb, m, Dc)
            w = self.pool(blocks).softmax(dim=2)
            latent_cmp = (w * blocks).sum(2)  # (B, nb, Dc)
            k_rope_cmp = (w * k_rope[:, : nb * m].view(B, nb, m, Dr)).sum(2)

            # A query may use a compressed entry once its whole block is in the past
            done = ((torch.arange(nb, device=x.device) + 1) * m - 1)[None, :] <= pos[:, None]  # (T, nb)
            cmp_mask = done.expand(B, T, nb)

            if self.kind == "csa" and nb > 0:
                # CSA: the indexer scores compressed entries; keep the top-k per query
                iscore = self.idx_q(x) @ self.idx_k(latent_cmp).transpose(1, 2)  # (B, T, nb)
                top = iscore.masked_fill(~done, float("-inf")).topk(min(cfg.csa_topk, nb), dim=-1).indices
                cmp_mask = cmp_mask & torch.zeros_like(cmp_mask).scatter(-1, top, True)
                indexer = (iscore, done)

            mask = torch.cat([mask, cmp_mask], dim=-1)
            latent = torch.cat([latent, latent_cmp], dim=1)
            k_rope = torch.cat([k_rope, k_rope_cmp], dim=1)

        # Up-project latents (local and compressed) into per-head keys and values
        k_nope, v = self.wkv_up(latent).view(B, -1, H, 2 * Dh).transpose(1, 2).split(Dh, dim=-1)
        scores = q_nope @ k_nope.transpose(-2, -1) + q_rope @ k_rope.unsqueeze(1).transpose(-2, -1)
        scale = 1 / math.sqrt(Dh + Dr)
        att = masked_softmax(scores, mask.unsqueeze(1), scale)
        out = self.wo((att @ v).transpose(1, 2).reshape(B, T, H * Dh))

        if indexer is not None and torch.is_grad_enabled():
            aux = indexer_loss(indexer[0], scores[..., T:].detach() * scale, indexer[1])
        return out, aux

    def decode(self, x, cache, pos, cos, sin):
        """One new token x: (1, dim) at position `pos`. The cache holds latents, never full K/V:
            raw_c, raw_kr   Window of the last max(window, ratio) tokens' latents and RoPE keys
            cmp_c, cmp_kr   compressed entries, one per completed block (CSA / HCA)
            idx_k           indexer key per compressed entry (CSA)"""
        cfg = self.cfg
        H, Dh, Dr, Dc = cfg.n_head, cfg.head_dim, cfg.rope_dim, cfg.kv_latent
        q_nope, q_rope = self.wq(x).view(H, Dh + Dr).split([Dh, Dr], dim=-1)
        q_rope = apply_rope(q_rope, cos, sin)
        latent, k_rope = self.wkv_down(x).split([Dc, Dr], dim=-1)
        cache["raw_c"].append(self.kv_norm(latent))
        cache["raw_kr"].append(apply_rope(k_rope, cos, sin))
        raw_c, raw_kr = cache["raw_c"].view(), cache["raw_kr"].view()

        # MLA weight absorption: fold the latent -> key projection into the query and
        # apply latent -> value after attention, so cached latents are never expanded
        w_up = self.wkv_up.weight.view(H, 2 * Dh, Dc)
        q_latent = torch.einsum("hd,hdc->hc", q_nope, w_up[:, :Dh])  # (H, Dc)

        parts = [(raw_c[-cfg.window :], raw_kr[-cfg.window :])]  # local window
        if self.ratio:
            m = self.ratio
            if (pos + 1) % m == 0:  # a block just completed: pool it into one entry
                block_c, block_kr = raw_c[-m:], raw_kr[-m:]
                w = self.pool(block_c).softmax(dim=0)
                cmp_c = (w * block_c).sum(0, keepdim=True)
                cache["cmp_c"].append(cmp_c)
                cache["cmp_kr"].append((w * block_kr).sum(0, keepdim=True))
                if self.kind == "csa":
                    cache["idx_k"].append(self.idx_k(cmp_c))
            cmp_c, cmp_kr = cache["cmp_c"].view(), cache["cmp_kr"].view()
            if self.kind == "csa" and cmp_c.shape[0] > 0:
                iscore = (self.idx_q(x) @ cache["idx_k"].view().T)[0]
                top = iscore.topk(min(cfg.csa_topk, cmp_c.shape[0])).indices
                cmp_c, cmp_kr = cmp_c[top], cmp_kr[top]
            parts.append((cmp_c, cmp_kr))

        scores = torch.cat([q_latent @ c.T + q_rope @ kr.T for c, kr in parts], dim=-1)  # (H, S)
        att = masked_softmax(scores.view(1, H, 1, -1), scores.new_ones((), dtype=torch.bool), 1 / math.sqrt(Dh + Dr))
        att = att.view(H, -1).split([c.shape[0] for c, _ in parts], dim=-1)
        ctx = sum(attend(a, c) for a, (c, _) in zip(att, parts))  # (H, Dc): attention-weighted latents
        out = torch.einsum("hc,hdc->hd", ctx, w_up[:, Dh:])  # latent -> value, per head
        return self.wo(out.reshape(1, H * Dh))


def indexer_loss(iscore, cmp_scores, done):
    """(assumed, as in DeepSeek-V3.2) Top-k selection has no gradient, so the indexer
    is trained to match the attention the model gives each compressed entry (all
    completed entries, averaged over heads), via KL divergence."""
    valid = done.any(-1)  # queries that have at least one completed block
    if not valid.any():
        return iscore.new_zeros(())
    done = done[valid]
    target = cmp_scores[:, :, valid].masked_fill(~done, float("-inf")).softmax(-1).mean(1)
    logp = iscore[:, valid].masked_fill(~done, -1e4).log_softmax(-1)
    return (target * (target.clamp_min(1e-9).log() - logp)).sum(-1).mean()


# ---------------------------------------------------------------------------
# DeepSeekMoE: shared expert + routed experts
# ---------------------------------------------------------------------------
class Expert(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w_down(swiglu(self.w_gate(x), self.w_up(x)))


class MoE(nn.Module):
    def __init__(self, cfg: DeepSeekFlashConfig, hash_routed: bool):
        super().__init__()
        self.E, self.k, self.hash_routed = cfg.n_routed, cfg.n_active, hash_routed
        self.experts = nn.ModuleList(Expert(cfg.dim, cfg.expert_dim) for _ in range(cfg.n_routed))
        self.shared = Expert(cfg.dim, cfg.expert_dim * cfg.n_shared)  # every token uses it
        if not hash_routed:
            self.gate = nn.Linear(cfg.dim, cfg.n_routed, bias=False)
            # (assumed, as in DeepSeek-V3) auxiliary-loss-free balancing: a bias,
            # used only for choosing experts, nudged toward under-used experts
            self.balance_bias: torch.Tensor
            self.register_buffer("balance_bias", torch.zeros(cfg.n_routed))
        self.load: torch.Tensor
        self.register_buffer("load", torch.zeros(cfg.n_routed), persistent=False)

    def route(self, x, tokens):
        if self.hash_routed:
            # (assumed) hash of the token id picks k consecutive experts, equal weights
            first = (tokens * 2654435761) % self.E
            idx = (first[:, None] + torch.arange(self.k, device=x.device)) % self.E
            return idx, torch.full(idx.shape, 1 / self.k, device=x.device)
        scores = torch.sigmoid(self.gate(x))  # (assumed, as in V3) sigmoid gating
        idx = (scores + self.balance_bias).topk(self.k, dim=-1).indices
        weights = scores.gather(1, idx)
        return idx, weights / weights.sum(-1, keepdim=True)

    def forward(self, x, tokens):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        idx, weights = self.route(x, tokens.reshape(-1))
        out = self.shared(x)
        for e, expert in enumerate(self.experts):
            rows, slot = (idx == e).nonzero(as_tuple=True)
            if rows.numel():
                out = out.index_add(0, rows, expert(x[rows]) * weights[rows, slot, None])
        if self.training:
            self.load.copy_(torch.bincount(idx.flatten(), minlength=self.E))
        return out.view(shape), x.new_zeros(())

    @torch.no_grad()
    def update_balance(self, speed):
        if not self.hash_routed:
            self.balance_bias += speed * torch.sign(self.load.mean() - self.load)


# ---------------------------------------------------------------------------
# mHC: 4 residual streams around every sublayer
# ---------------------------------------------------------------------------
def sinkhorn(logits, iters):
    """Turn a square matrix of logits into a doubly stochastic one (rows and columns sum to 1)."""
    m = (logits - logits.amax(dim=(-2, -1), keepdim=True)).exp()
    for _ in range(iters):
        m = m / m.sum(-1, keepdim=True)
        m = m / m.sum(-2, keepdim=True)
    return m


class MHC(nn.Module):
    def __init__(self, cfg: DeepSeekFlashConfig, sublayer: nn.Module):
        super().__init__()
        n = self.n = cfg.n_streams
        self.iters = cfg.sinkhorn_iters
        # (assumed, as in the mHC paper) the mixing weights are a fixed part plus a
        # part computed from the input; the input part starts at zero
        self.mix_norm = RMSNorm(n * cfg.dim)
        self.mix = nn.Linear(n * cfg.dim, 2 * n + n * n, bias=False)
        nn.init.zeros_(self.mix.weight)
        self.pre_bias = nn.Parameter(torch.full((n,), -math.log(n - 1)))  # pre = 1/n
        self.post_bias = nn.Parameter(torch.zeros(n))  # post = 1
        self.res_bias = nn.Parameter(4 * torch.eye(n))  # res close to identity
        self.norm = RMSNorm(cfg.dim)
        self.sublayer = sublayer

    def forward(self, streams, *args):  # streams: (B, T, n, dim)
        return self.wrap(streams, lambda x: self.sublayer(x, *args))

    def wrap(self, streams, sublayer):
        """Run `sublayer` (returning (output, aux)) inside the 4 residual streams."""
        n = self.n
        h = self.mix(self.mix_norm(streams.flatten(-2)))
        pre = torch.sigmoid(h[..., :n] + self.pre_bias)  # in (0, 1)
        post = 2 * torch.sigmoid(h[..., n : 2 * n] + self.post_bias)  # in (0, 2)
        res = sinkhorn(h[..., 2 * n :].unflatten(-1, (n, n)) + self.res_bias, self.iters)

        x = (pre.unsqueeze(-1) * streams).sum(-2)  # pre:  n streams -> 1 input
        y, aux = sublayer(self.norm(x))
        streams = res @ streams + post.unsqueeze(-1) * y.unsqueeze(-2)  # res + post
        return streams, aux


class Block(nn.Module):
    def __init__(self, cfg: DeepSeekFlashConfig, kind: str, hash_routed: bool):
        super().__init__()
        self.attn = MHC(cfg, HybridMLA(cfg, kind))
        self.moe = MHC(cfg, MoE(cfg, hash_routed))

    def forward(self, streams, cos, sin, tokens):
        streams, aux_attn = self.attn(streams, cos, sin)
        streams, aux_moe = self.moe(streams, tokens)
        return streams, aux_attn + aux_moe

    def decode(self, streams, cache, pos, cos, sin, token):  # streams: (1, n, dim)
        attn = cast(HybridMLA, self.attn.sublayer)
        streams, _ = self.attn.wrap(streams, lambda x: (attn.decode(x, cache, pos, cos, sin), 0.0))
        return self.moe(streams, token)[0]


# ---------------------------------------------------------------------------
# Multi-token prediction
# ---------------------------------------------------------------------------
class MTP(nn.Module):
    """(assumed, as in DeepSeek-V3, depth 1) From the main model's hidden state at t
    and the embedding of token t+1, predict token t+2. Training only."""

    def __init__(self, cfg: DeepSeekFlashConfig):
        super().__init__()
        self.norm_h, self.norm_e = RMSNorm(cfg.dim), RMSNorm(cfg.dim)
        self.proj = nn.Linear(2 * cfg.dim, cfg.dim, bias=False)
        self.attn_norm, self.attn = RMSNorm(cfg.dim), HybridMLA(cfg, "swa")
        self.ffn_norm = RMSNorm(cfg.dim)
        self.ffn = Expert(cfg.dim, cfg.expert_dim * (cfg.n_active + cfg.n_shared))

    def forward(self, h, next_emb, cos, sin):
        x = self.proj(torch.cat([self.norm_h(h), self.norm_e(next_emb)], dim=-1))
        x = x + self.attn(self.attn_norm(x), cos, sin)[0]
        return x + self.ffn(self.ffn_norm(x))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class TinyDeepSeekFlash(nn.Module):
    name = "DeepSeek-V4-Flash style"

    def __init__(self, cfg: DeepSeekFlashConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(
            Block(cfg, kind, hash_routed=i < cfg.n_hash_layers) for i, kind in enumerate(cfg.layer_types)
        )
        self.head_mix = nn.Parameter(torch.zeros(cfg.n_streams))  # (assumed) streams -> 1 at the end
        self.norm = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.mtp = MTP(cfg)
        cos, sin = rope_tables(cfg.rope_dim, cfg.block_size)
        self.cos: torch.Tensor
        self.sin: torch.Tensor
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def hidden(self, idx):
        T = idx.shape[1]
        cos, sin = self.cos[:T], self.sin[:T]
        streams = self.embed(idx).unsqueeze(2).expand(-1, -1, self.cfg.n_streams, -1)  # copy into 4 streams
        aux = 0.0
        for layer in self.layers:
            streams, a = layer(streams, cos, sin, idx)
            aux = aux + a
        h = (self.head_mix.softmax(0)[:, None] * streams).sum(2)
        return h, aux

    def forward(self, idx):
        return self.lm_head(self.norm(self.hidden(idx)[0]))

    def loss(self, idx, targets):
        """Returns (loss to optimise, next-token cross-entropy)."""
        h, indexer_aux = self.hidden(idx)
        ce = F.cross_entropy(self.lm_head(self.norm(h)).flatten(0, 1), targets.flatten())
        # MTP: at position t, use h_t and token t+1 (= idx[t+1]) to predict targets[t+1]. The
        # input is used, not targets[t], so targets may be masked with -100 (ignored positions).
        T = idx.shape[1]
        h2 = self.mtp(h[:, :-1], self.embed(idx[:, 1:]), self.cos[: T - 1], self.sin[: T - 1])
        mtp_ce = F.cross_entropy(self.lm_head(self.norm(h2)).flatten(0, 1), targets[:, 1:].flatten())
        return ce + self.cfg.mtp_weight * mtp_ce + self.cfg.indexer_weight * indexer_aux, ce

    def after_step(self):
        for m in self.modules():
            if isinstance(m, MoE):
                m.update_balance(self.cfg.balance_speed)

    def param_counts(self):
        """(total, active per token), excluding the MTP module, which inference drops."""
        total = sum(p.numel() for n, p in self.named_parameters() if not n.startswith("mtp."))
        idle = 0
        for m in self.modules():
            if isinstance(m, MoE):
                per_expert = sum(p.numel() for p in m.experts[0].parameters())
                idle += (m.E - m.k) * per_expert
        return total, total - idle

    def new_cache(self, max_tokens, device):
        cfg = self.cfg
        layers = []
        for kind in cfg.layer_types:
            ratio = {"swa": 0, "csa": cfg.csa_ratio, "hca": cfg.hca_ratio}[kind]
            raw = max(cfg.window, ratio)  # enough for the local window and the block being filled
            layer: dict[str, Buffer | Window] = {
                "raw_c": Window((), raw, cfg.kv_latent, device),
                "raw_kr": Window((), raw, cfg.rope_dim, device),
            }
            if ratio:
                layer["cmp_c"] = Buffer((), max_tokens, cfg.kv_latent, device, tokens_per_entry=ratio)
                layer["cmp_kr"] = Buffer((), max_tokens, cfg.rope_dim, device, tokens_per_entry=ratio)
            if kind == "csa":
                layer["idx_k"] = Buffer((), max_tokens, cfg.indexer_dim, device, tokens_per_entry=ratio)
            layers.append(layer)
        return Cache(layers)

    @torch.no_grad()
    def decode_step(self, token, cache):
        """Generate with a KV cache: process one token (shape (1,)), return its logits."""
        pos = cache.pos
        cos, sin = rope_at(pos, self.cfg.rope_dim, token.device)
        streams = self.embed(token).unsqueeze(1).expand(1, self.cfg.n_streams, -1)
        for layer, layer_cache in zip(self.layers, cache.layers):
            streams = cast(Block, layer).decode(streams, layer_cache, pos, cos, sin, token)
        cache.pos += 1
        h = (self.head_mix.softmax(0)[:, None] * streams).sum(1)
        return self.lm_head(self.norm(h))[0]

    def kv_cache_floats(self, context):
        """Floats a streaming implementation would cache per sequence for `context` tokens:
        latent + RoPE key per entry; uncompressed entries only for the last max(window,
        ratio) tokens; compressed entries for all completed blocks; indexer keys in CSA."""
        cfg = self.cfg
        per_entry = cfg.kv_latent + cfg.rope_dim
        total = 0
        for kind in cfg.layer_types:
            ratio = {"swa": 0, "csa": cfg.csa_ratio, "hca": cfg.hca_ratio}[kind]
            raw = min(context, max(cfg.window, ratio))  # same as new_cache
            total += raw * per_entry
            if ratio:
                total += (context // ratio) * per_entry
            if kind == "csa":
                total += (context // ratio) * cfg.indexer_dim
        return total
