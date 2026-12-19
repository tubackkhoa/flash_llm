"""
Key/value cache storage for token-by-token generation.

Entries are stored along the second-to-last axis, so a per-head cache has shape
(heads, length, dim) and attention can read it as a matrix without copying.

    Buffer  grows up to a preallocated capacity and is written in place, so
            adding a token never copies what's already cached. A compressed
            cache stores one entry per `tokens_per_entry` tokens.
    Window  keeps only the most recent `size` entries (sliding-window layers)
    State   a fixed-size recurrent state (Mamba-3 layers), replaced every step
"""

import torch


def attend(att, values):
    """att @ values, where att: (..., m, S) holds attention weights over S cached entries and
    values: (..., S, d). Computed one row of att at a time: CPU math libraries have a fast
    vector-times-matrix path, but are slow for a few rows times a very long S."""
    return torch.cat([att[..., i : i + 1, :] @ values for i in range(att.shape[-2])], dim=-2)


class Buffer:
    def __init__(self, lead, max_tokens, dim, device, tokens_per_entry=1):
        self.data = torch.zeros(*lead, max_tokens // tokens_per_entry + 1, dim, device=device)
        self.tokens_per_entry, self.len = tokens_per_entry, 0

    def append(self, x):  # x: (*lead, n, dim)
        n = x.shape[-2]
        assert self.len + n <= self.data.shape[-2], "cache is full: allocate it for more tokens"
        self.data[..., self.len : self.len + n, :] = x
        self.len += n

    def view(self):
        return self.data[..., : self.len, :]

    def fill_random(self, n_tokens):
        self.len = n_tokens // self.tokens_per_entry
        self.data[..., : self.len, :].normal_()

    def floats(self):
        return self.view().numel()


class Window:
    def __init__(self, lead, size, dim, device):
        self.data = torch.zeros(*lead, size, dim, device=device)
        self.size, self.len = size, 0

    def append(self, x):  # x: (*lead, 1, dim); the oldest entry drops out
        self.data = torch.cat([self.data[..., 1:, :], x], dim=-2)
        self.len = min(self.len + 1, self.size)

    def view(self):
        return self.data[..., self.size - self.len :, :]

    def fill_random(self, n_tokens):
        self.len = min(n_tokens, self.size)
        self.data.normal_()

    def floats(self):
        return self.view().numel()


class State:
    """A fixed-size recurrent state (state-space layers such as Mamba-3): the same size at
    every context length, overwritten each step."""

    def __init__(self, shape, device):
        self.data = torch.zeros(*shape, device=device)

    def fill_random(self, n_tokens):
        self.data.normal_()

    def floats(self):
        return self.data.numel()


class Cache:
    """One dict of Buffers / Windows per layer, plus the position of the next token."""

    def __init__(self, layers):
        self.layers, self.pos = layers, 0

    def stores(self):
        return [s for layer in self.layers for s in layer.values()]

    def fill_random(self, n):
        """Pretend `n` tokens have been processed: random contents of the right size."""
        for s in self.stores():
            s.fill_random(n)
        self.pos = n

    def floats(self):
        return sum(s.floats() for s in self.stores())
