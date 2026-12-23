"""Causal CNN/U-Net language-model experiment for Apple silicon.

This is a separate architecture from MiniMind-Flash, intended to test whether a
multiscale convolutional encoder/decoder is competitive at the same vocabulary
size and roughly the same parameter budget.

The U-Net is strictly causal:

  * encoder/decoder convolutions only see the current and previous positions;
  * downsampling pairs adjacent tokens (kernel=2, stride=2);
  * upsampling repeats a coarse token twice and shifts it right by one position,
    so a coarse token summarizing [2j, 2j+1] is never visible at input position 2j.

`generate()` uses a streaming state: encoder/decoder convolutions keep their
last k-1 inputs, four downsampling levels keep one pending half-pair, and the
decoder advances only when the corresponding coarse encoder token is complete.
"""

import math
import json
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@dataclass
class ConvUNetConfig:
    vocab_size: int = 8192
    d_model: int = 224
    channels: tuple = (224, 320, 416, 544)
    bottleneck: int = 832
    kernel_size: int = 3
    stem_kernel: int = 5
    max_position: int = 2048
    rms_norm_eps: float = 1e-6

    def to_dict(self):
        return {
            "arch": "conv-unet",
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "channels": list(self.channels),
            "bottleneck": self.bottleneck,
            "kernel_size": self.kernel_size,
            "stem_kernel": self.stem_kernel,
            "max_position": self.max_position,
            "rms_norm_eps": self.rms_norm_eps,
        }


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight.astype(x.dtype), self.eps)


class CausalConvBlock(nn.Module):
    """Two pre-norm causal convolutions with a pointwise residual path."""

    def __init__(self, in_channels, out_channels, kernel_size=3, eps=1e-6):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = RMSNorm(in_channels, eps)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False)
        self.norm2 = RMSNorm(out_channels, eps)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=0, bias=False)
        if in_channels != out_channels:
            self.proj = nn.Conv1d(in_channels, out_channels, 1, stride=1, padding=0, bias=False)
        else:
            self.proj = None

    @staticmethod
    def _causal_conv(conv, x):
        k = int(conv.weight.shape[1])
        if k > 1:
            x = mx.pad(x, [(0, 0), (k - 1, 0), (0, 0)])
        return mx.conv1d(x, conv.weight, stride=1, padding=0)

    def __call__(self, x):
        y = self._causal_conv(self.conv1, self.norm1(x))
        y = nn.silu(y)
        y = self._causal_conv(self.conv2, self.norm2(y))
        residual = x if self.proj is None else mx.conv1d(x, self.proj.weight, stride=1, padding=0)
        return residual + y

    def step(self, x, state):
        if state is None:
            state = StreamBlockState()
        y, state.h1 = _causal_conv_step(self.conv1, self.norm1(x), state.h1)
        y = nn.silu(y)
        y, state.h2 = _causal_conv_step(self.conv2, self.norm2(y), state.h2)
        residual = x if self.proj is None else mx.conv1d(x, self.proj.weight, stride=1, padding=0)
        return residual + y, state


class StreamBlockState:
    __slots__ = ("h1", "h2")

    def __init__(self):
        self.h1 = None
        self.h2 = None


class StreamState:
    """Per-conversation state for one-token-at-a-time U-Net inference."""

    __slots__ = (
        "enc_states",
        "down_pending",
        "skips",
        "dec_states",
        "dec_state",
        "dec_count",
        "pos",
    )

    def __init__(self, model):
        levels = len(model.channels)
        self.enc_states = [StreamBlockState() for _ in range(levels + 1)]
        self.down_pending = [None] * levels
        self.skips = [None] * (levels + 1)
        self.dec_states = [StreamBlockState() for _ in range(levels)]
        self.dec_state = [None] * (levels + 1)
        self.dec_count = [0] * levels
        self.pos = 0


def _causal_conv_step(conv, x, history):
    """One NLC token through a causal Conv1d, returning output and updated history."""
    k = int(conv.weight.shape[1])
    if k == 1:
        return mx.conv1d(x, conv.weight, stride=1, padding=0), history
    if history is None:
        history = mx.zeros((x.shape[0], k - 1, x.shape[2]), dtype=x.dtype)
    seq = mx.concatenate([history, x], axis=1)
    y = mx.conv1d(seq, conv.weight, stride=1, padding=0)
    return y, seq[:, 1:, :]


def _causal_upsample(x):
    """Repeat a coarse token twice and shift right one: [0, x0, x0, x1, x1, ...]."""
    up = mx.repeat(x, 2, axis=1)
    return mx.concatenate([mx.zeros_like(up[:, :1]), up[:, :-1]], axis=1)


class ConvUNetLM(nn.Module):
    def __init__(self, cfg: ConvUNetConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.d_model = cfg.d_model
        self.channels = list(cfg.channels)
        self.bottleneck_channels = cfg.bottleneck
        self.max_position = cfg.max_position
        self.levels = len(self.channels)
        self.factor = 1 << self.levels

        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_embed = nn.Embedding(cfg.max_position, cfg.d_model)
        self.stem = CausalConvBlock(cfg.d_model, self.channels[0], cfg.stem_kernel, cfg.rms_norm_eps)
        self.encs = [
            CausalConvBlock(self.channels[i], self.channels[i], cfg.kernel_size, cfg.rms_norm_eps)
            for i in range(1, self.levels)
        ]
        next_channels = self.channels[1:] + [self.bottleneck_channels]
        self.downs = [
            nn.Conv1d(self.channels[i], next_channels[i], 2, stride=2, padding=0, bias=False)
            for i in range(self.levels)
        ]
        self.bottleneck = CausalConvBlock(
            self.bottleneck_channels, self.bottleneck_channels, cfg.kernel_size, cfg.rms_norm_eps
        )
        decs = [None] * self.levels
        up_channels = self.bottleneck_channels
        for i in range(self.levels - 1, -1, -1):
            decs[i] = CausalConvBlock(
                self.channels[i] + up_channels,
                self.channels[i],
                cfg.kernel_size,
                cfg.rms_norm_eps,
            )
            up_channels = self.channels[i]
        self.decs = decs
        self.norm = RMSNorm(self.channels[0], cfg.rms_norm_eps)

    def _position(self, pos):
        return self.pos_embed(mx.array([pos], dtype=mx.int32))[0]

    def hidden(self, input_ids):
        """Full-sequence forward; input_ids has shape (B, T)."""
        b, t = input_ids.shape
        if t > self.max_position:
            raise ValueError(f"sequence length {t} exceeds max_position={self.max_position}")
        x = self.embed(input_ids)
        x = x + self.pos_embed(mx.arange(t, dtype=mx.int32))
        pad = (-t) % self.factor
        if pad:
            x = mx.pad(x, [(0, 0), (0, pad), (0, 0)])

        e0 = self.stem(x)
        skips = [e0]
        cur = e0
        for level in range(self.levels):
            down = self.downs[level]
            cur = mx.conv1d(cur, down.weight, stride=2, padding=0)
            if level < self.levels - 1:
                cur = self.encs[level](cur)
                skips.append(cur)
            else:
                cur = self.bottleneck(cur)

        for level in range(self.levels - 1, -1, -1):
            up = _causal_upsample(cur)
            cur = self.decs[level](mx.concatenate([skips[level], up], axis=-1))
        return cur[:, :t]

    def logits(self, input_ids):
        h = self.norm(self.hidden(input_ids))
        return self.embed.as_linear(h)

    def __call__(self, input_ids):
        return self.logits(input_ids)

    def new_state(self):
        return StreamState(self)

    def step(self, token_ids, state):
        """Feed one token per batch item and return logits for the next token."""
        if state.pos >= self.max_position:
            raise ValueError("position exceeds max_position")
        if token_ids.ndim == 1:
            token_ids = token_ids.reshape(-1)
        x = self.embed(token_ids)[:, None, :] + self._position(state.pos)
        b = x.shape[0]
        new = [False] * (self.levels + 1)

        cur, state.enc_states[0] = self.stem.step(x, state.enc_states[0])
        state.skips[0] = cur
        new[0] = True

        for level in range(self.levels):
            pending = state.down_pending[level]
            down = self.downs[level]
            if pending is None:
                state.down_pending[level] = cur
                break
            pair = mx.concatenate([pending, cur], axis=1)
            delivered = mx.conv1d(pair, down.weight, stride=2, padding=0)
            state.down_pending[level] = None
            if level < self.levels - 1:
                cur, state.enc_states[level + 1] = self.encs[level].step(delivered, state.enc_states[level + 1])
            else:
                cur, state.enc_states[level + 1] = self.bottleneck.step(delivered, state.enc_states[level + 1])
            state.skips[level + 1] = cur
            new[level + 1] = True

        if new[self.levels]:
            state.dec_state[self.levels] = state.skips[self.levels]

        for level in range(self.levels - 1, -1, -1):
            if not new[level]:
                continue
            up = state.dec_state[level + 1]
            if up is None:
                up = mx.zeros((b, 1, self._up_channels(level)), dtype=x.dtype)
            fused = mx.concatenate([state.skips[level], up], axis=-1)
            out, state.dec_states[level] = self.decs[level].step(fused, state.dec_states[level])
            state.dec_state[level] = out
            state.dec_count[level] += 1

        state.pos += 1
        h = self.norm(state.dec_state[0])
        return self.embed.as_linear(h)[:, 0, :]

    def _up_channels(self, level):
        return self.bottleneck_channels if level == self.levels - 1 else self.channels[level + 1]

    def _sample(self, logits, seen, temperature, top_p, top_k, repetition_penalty):
        if temperature <= 0:
            return int(mx.argmax(logits).item())
        l = logits.astype(mx.float32)
        if repetition_penalty != 1.0:
            l = mx.where(seen, mx.where(l > 0, l / repetition_penalty, l * repetition_penalty), l)
        k = min(int(top_k or 0), l.shape[-1])
        if k > 0:
            idx = mx.argpartition(-l, k - 1)[:k]
            vals = l[idx] / temperature
        else:
            idx = mx.arange(l.shape[-1])
            vals = l / temperature
        order = mx.argsort(-vals)
        idx, vals = idx[order], vals[order]
        if top_p < 1:
            p = mx.softmax(vals)
            vals = mx.where(mx.cumsum(p) - p > top_p, -mx.inf, vals)
        return int(idx[mx.random.categorical(vals)].item())

    def generate(
        self,
        prompt_ids,
        max_new_tokens=160,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.1,
        eos_token_id=None,
        stream=None,
    ):
        ids = [int(x) for x in np.asarray(prompt_ids).reshape(-1)]
        if not ids:
            raise ValueError("prompt_ids must not be empty")
        state = self.new_state()
        seen = np.zeros(self.vocab_size, dtype=bool)
        logits = None
        for token in ids:
            logits = self.step(mx.array([token], dtype=mx.int32), state)
            mx.eval(logits)
            seen[token] = True

        generated = list(ids)
        for _ in range(max_new_tokens):
            seen_mx = mx.array(seen)
            token = self._sample(logits[0], seen_mx, temperature, top_p, top_k, repetition_penalty)
            generated.append(token)
            if stream:
                stream(token)
            if eos_token_id is not None and token == eos_token_id:
                break
            seen[token] = True
            if len(generated) >= self.max_position:
                break
            logits = self.step(mx.array([token], dtype=mx.int32), state)
            mx.eval(logits)
        return generated


def parameter_count(model: ConvUNetLM):
    from mlx.utils import tree_flatten

    total = sum(int(v.size) for _, v in tree_flatten(model.parameters()))
    core = total - int(model.embed.weight.size) - int(model.pos_embed.weight.size)
    return total, core


def load_conv_unet(path):
    """Load a safetensors checkpoint written by trainer/train_conv_unet_mlx.py."""
    weights, metadata = mx.load(path, return_metadata=True)
    cfg_dict = json.loads(metadata["config"])
    cfg_dict.pop("arch", None)
    cfg_dict["channels"] = tuple(cfg_dict["channels"])
    cfg = ConvUNetConfig(**cfg_dict)
    model = ConvUNetLM(cfg)
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()
    return model
