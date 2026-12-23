"""Dora on Apple silicon with the project's own engine (engine/dora.cpp): the same API as
dora_runtime.Dora, several times faster than onnxruntime or MLX, without onnxruntime.

    python scripts/dora_native.py out/dora_edge          # chat in the terminal

It reads the training checkpoint itself (the "source" of config.json, in the folder or next to it) and
quantizes it to int8 while loading: nothing to export.

The library is compiled on first use (needs the Xcode command line tools).
"""

import copy
import ctypes as C
import json
import os
import platform
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dora_runtime import Dora  # noqa: E402

ENGINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine")
CHUNK = 8  # tokens per call after the first one (about 2 ms): each call returns text to show
_lib = None


def checkpoint(folder):
    """The folder's checkpoint, or None."""
    with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
        src = json.load(f).get("source", "")
    return next((p for p in (os.path.join(folder, src), os.path.join(folder, "..", src)) if src and os.path.isfile(p)), None)


def available(folder):
    """True if this machine and this folder can run the engine."""
    return platform.system() == "Darwin" and platform.machine() == "arm64" and checkpoint(folder) is not None


def library():
    global _lib
    if _lib is None:
        so = os.path.join(ENGINE, "libdora.dylib")
        if not os.path.exists(so) or os.path.getmtime(so) < max(os.path.getmtime(os.path.join(ENGINE, f)) for f in ("dora.cpp", "dora.h", "checkpoint.h")):
            subprocess.run([os.path.join(ENGINE, "build.sh"), "lib"], check=True)
        _lib = lib = C.CDLL(so)
        p, i, f, ip = C.c_void_p, C.c_int, C.c_float, C.POINTER(C.c_int)
        for name, res, args in (
                ("dora_load", p, [C.c_char_p, i, i]), ("dora_new", p, [p, i, C.c_uint64]), ("dora_free", None, [p]),
                ("dora_copy", None, [p, p, p]), ("dora_pos", i, [p]), ("dora_session_bytes", C.c_size_t, [p, p]), ("dora_stats", None, [p, C.POINTER(C.c_long)]),
                ("dora_generate", i, [p, p, ip, i, i, ip, i, ip, i, f, f, i, f, i, ip, C.POINTER(f)])):
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = res, args
    return _lib


class Session:
    """Owns one conversation state of the engine."""

    def __init__(self, engine, cap, seed):
        self.ptr = library().dora_new(engine, cap, seed)

    def __del__(self):
        if getattr(self, "ptr", None):
            library().dora_free(self.ptr)
            self.ptr = None


class NativeDora(Dora):
    """model: a checkpoint path (default: the folder's); spec: MTP drafting (same output distribution, faster);
    bits: 8 = every matrix int8, 4 = some of them in 4 bits (faster, +0.005 nats)."""

    def __init__(self, folder, model=None, threads=None, system=None, max_ctx=1024, seed=None, spec=True, bits=4, **gen):
        self.cfg = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
        self.threads = threads or min(4, os.cpu_count() or 1)
        path = model or checkpoint(folder)
        if not path:
            raise FileNotFoundError(f"no checkpoint (.pth) in or next to {folder}")
        self.engine = library().dora_load(path.encode(), self.threads, bits)
        if not self.engine:
            raise RuntimeError(f"cannot load {path}")
        self.model_name = f"{'int8/int4' if bits == 4 else 'int8'}, engine C++ NEON, {self.threads} threads" + (" + MTP" if spec else "")
        self.tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        if not hasattr(self.tok, "encode"):
            self.tok = self.tok.compile()
        self.spec = bool(spec)
        self.eos = self.cfg["eos_token_id"]
        self.newline = self.tok.encode("\n", add_special_tokens=False).ids
        ban = list(self.cfg.get("ban_tokens", []))
        self.ban = (C.c_int * max(len(ban), 1))(*ban), len(ban)
        self.gen = dict(self.cfg["generation"], **{k: v for k, v in gen.items() if v is not None})
        self.max_ctx = min(max_ctx, self.cfg["max_ctx"])
        self.rng = np.random.default_rng(seed)
        self.system = system
        self.reset()

    # -- state --------------------------------------------------------------
    @property
    def pos(self):
        return library().dora_pos(self.sess.ptr)

    @property
    def kv_bytes(self):
        """Memory of this conversation: the filled part of the latent cache and the SSM states."""
        return library().dora_session_bytes(self.engine, self.sess.ptr)

    def _new(self, src=None):
        s = Session(self.engine, self.max_ctx, int(self.rng.integers(1, 2 ** 63)))
        if src is not None:
            library().dora_copy(self.engine, s.ptr, src.ptr)
        return s

    def _generate(self, ids, n):
        """Feed ids, then draw up to n tokens. Returns them and whether the reply ended."""
        g, out, end = self.gen, (C.c_int * max(n, 1))(), C.c_int()
        k = library().dora_generate(self.engine, self.sess.ptr, (C.c_int * max(len(ids), 1))(*ids), len(ids), n, out, self.eos,
                                    self.ban[0], self.ban[1], g["temperature"], g["top_p"], g.get("top_k") or 0,
                                    g["repetition_penalty"], self.spec, C.byref(end), None)
        return out[:k], bool(end.value)

    def reset(self, system=None):
        if system is not None:
            self.system = system
        self.sess = self._new()
        self.history, self.pending = [], []
        if self.system:
            self._generate(self._encode_turn("system", self.system), 0)
        self.base_pos, self.snapshot = self.pos, self.sess
        self.sess = self._new(self.snapshot)

    def _refit(self, needed):
        keep = list(self.history)
        turn = lambda u, a: self._encode_turn("user", u) + self._encode_turn("assistant", a)
        while keep:
            keep.pop(0)
            if self.base_pos + sum(len(turn(u, a)) for u, a in keep) + needed <= self.max_ctx:
                break
        self.sess = self._new(self.snapshot)
        self.history, self.pending = keep, []
        ids = [t for u, a in keep for t in turn(u, a)]
        if ids:
            self._generate(ids, 0)

    def fork(self, seed=None):
        d = copy.copy(self)
        d.rng = np.random.default_rng(seed)
        d.sess = d._new(self.snapshot)
        d.history, d.pending = [], []
        return d

    # -- chat ---------------------------------------------------------------
    def _texts(self, user):
        make = lambda: self.pending + self._encode_turn("user", user) + self.tok.encode(
            "<|im_start|>assistant\n", add_special_tokens=False).ids
        prompt, max_new = make(), self.gen["max_new_tokens"]
        if self.pos + len(prompt) + max_new > self.max_ctx:
            self._refit(len(self._encode_turn("user", user)) + 4 + max_new)
            prompt = make()
        out, end = [], False
        try:
            while not end and len(out) < max_new:
                new, end = self._generate(prompt, min(CHUNK if out else 1, max_new - len(out)))
                prompt = []
                out += new
                if not new:
                    break
                text = self.tok.decode(out)
                if not text.endswith("\ufffd"):
                    yield text
        finally:  # also when the caller stops early
            self.pending = [self.eos] + self.newline
            text = self.tok.decode(out).strip()
            self.history.append((user, text))
            self.last_reply, self.last_tokens = text, len(out)


if __name__ == "__main__":
    import time
    d = NativeDora(sys.argv[1] if len(sys.argv) > 1 else "out/dora_edge")
    print(d.model_name + ". Empty line = new conversation.")
    while True:
        try:
            u = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u:
            d.reset()
            continue
        t = time.perf_counter()
        r = d.reply(u)
        s = time.perf_counter() - t
        print(f"{r}   [{d.last_tokens} tokens, {1000 * s:.0f} ms, {d.last_tokens / s:.0f} tok/s]")
