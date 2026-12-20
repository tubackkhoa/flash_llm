"""Dora on a CPU with onnxruntime: the runtime for a robot's voice loop (STT -> Dora -> TTS).
Needs only onnxruntime, numpy and tokenizers (pip install onnxruntime numpy tokenizers; 0.2x and
1.x both work) and the folder written by scripts/export_flash.py (model_int4.onnx /
model_int8.onnx, tokenizer.json, config.json).

    python scripts/dora_runtime.py out/dora_edge                 # chat in the terminal
    python scripts/dora_runtime.py out/dora_edge --bench         # speed: prefill, decode, first sentence

In code:
    dora = Dora("out/dora_edge", threads=4)
    for sentence in dora.chat("hôm nay mình hơi mệt"):   # yields whole sentences: hand each to TTS
        tts.say(sentence)
    dora.reset()                                          # new conversation

Why it is fast on a weak CPU:
  * the model state is kept between turns: a new turn feeds only its own ~20 tokens, never
    the whole history again (Mamba-3 layers hold a fixed-size state; the two attention layers
    a small latent cache of Dc + Dr floats per token);
  * the system prompt is fed once and its state snapshotted, so reset() costs nothing;
  * replies stream sentence by sentence, so TTS starts after the first sentence, not the reply;
  * when the context nears max_ctx (the training length, 1024), the oldest turns are dropped
    and the rest re-fed once.
"""

import argparse
import copy
import json
import os
import re
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

SENTENCE_END = re.compile(r"[.!?…]+[\"'”)]*\s")


class Dora:
    def __init__(self, folder, model=None, threads=None, system=None, max_ctx=1024, seed=None, **gen):
        self.cfg = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
        if model is None:
            model = next(m for m in ("model_int4.onnx", "model_int8.onnx", "model.onnx")
                         if os.path.exists(os.path.join(folder, m)))
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = threads or min(4, os.cpu_count() or 1)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(os.path.join(folder, model), so, providers=["CPUExecutionProvider"])
        # single-token graph (export_flash.py writes <model>_decode.onnx): far fewer nodes per token
        dec = os.path.join(folder, model.replace(".onnx", "_decode.onnx"))
        self.dec = ort.InferenceSession(dec, so, providers=["CPUExecutionProvider"]) if os.path.exists(dec) else None
        self.model_name = model + (" + decode graph" if self.dec else "")
        self.tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        if not hasattr(self.tok, "encode"):  # tokenizers >= 1.0: encode/decode live on the compiled form
            self.tok = self.tok.compile()
        self.names = [s["name"] for s in self.cfg["states"]]
        self.shapes = [[0 if d == "S" else d for d in s["shape"]] for s in self.cfg["states"]]
        self.eos = self.cfg["eos_token_id"]
        self.newline = self.tok.encode("\n", add_special_tokens=False).ids
        self.ban = list(self.cfg.get("ban_tokens", []))
        self.gen = dict(self.cfg["generation"], **{k: v for k, v in gen.items() if v is not None})
        self.max_ctx = min(max_ctx, self.cfg["max_ctx"])
        self.rng = np.random.default_rng(seed)
        self.system = system
        self.reset()

    # -- state --------------------------------------------------------------
    def _fresh(self):
        return [np.zeros(s, dtype=np.float32) for s in self.shapes], 0

    def _feed(self, ids):
        """Run new tokens through the model; returns the logits after the last one."""
        sess = self.dec if (self.dec is not None and len(ids) == 1 and self.pos > 0) else self.sess
        out = sess.run(None, dict(zip(self.names, self.states), input_ids=np.array([ids], dtype=np.int64),
                                  pos=np.array(self.pos, dtype=np.int64)))
        self.states, self.pos = out[1:], self.pos + len(ids)
        return out[0][0]

    def _encode_turn(self, role, content):
        return self.tok.encode(f"<|im_start|>{role}\n{content}<|im_end|>\n", add_special_tokens=False).ids

    def reset(self, system=None):
        """Start a new conversation (optionally with a new system prompt)."""
        if system is not None:
            self.system = system
        self.states, self.pos = self._fresh()
        self.history = []  # (user, reply) pairs of this conversation
        self.pending = []  # tokens decided but not yet fed (end of the last reply)
        if self.system:
            self._feed(self._encode_turn("system", self.system))
        self.snapshot = ([s.copy() for s in self.states], self.pos)

    def _refit(self, needed):
        """Drop the oldest turns until the context fits, then re-feed the rest once."""
        keep = list(self.history)
        while keep:
            keep.pop(0)
            n = self.snapshot[1] + sum(len(self._encode_turn("user", u)) + len(self._encode_turn("assistant", a))
                                       for u, a in keep)
            if n + needed <= self.max_ctx:
                break
        self.states, self.pos = [s.copy() for s in self.snapshot[0]], self.snapshot[1]
        self.history, self.pending = keep, []
        ids = [t for u, a in keep for t in self._encode_turn("user", u) + self._encode_turn("assistant", a)]
        if ids:
            self._feed(ids)

    # -- sampling -----------------------------------------------------------
    def _sample(self, logits, recent):
        g = self.gen
        logits = logits.astype(np.float32).copy()
        if self.ban:
            logits[self.ban] = -np.inf
        rp = g["repetition_penalty"]
        if rp != 1.0 and recent:
            idx = np.unique(np.array(recent))
            v = logits[idx]
            logits[idx] = np.where(v > 0, v / rp, v * rp)
        t = g["temperature"]
        if t <= 0:
            return int(np.argmax(logits))
        logits /= t
        k = g.get("top_k") or 0
        if 0 < k < logits.size:
            cand = np.argpartition(-logits, k)[:k]
        else:
            cand = np.arange(logits.size)
        cand = cand[np.argsort(-logits[cand])]
        p = np.exp(logits[cand] - logits[cand[0]])
        p /= p.sum()
        cut = int(np.searchsorted(np.cumsum(p), g["top_p"])) + 1
        p = p[:cut] / p[:cut].sum()
        return int(cand[self.rng.choice(cut, p=p)])

    # -- chat ---------------------------------------------------------------
    def _texts(self, user):
        """Generates the reply; yields the decoded text so far after each token (whole
        characters only) and closes the turn when done."""
        prompt = self.pending + self._encode_turn("user", user) + self.tok.encode(
            "<|im_start|>assistant\n", add_special_tokens=False).ids
        max_new = self.gen["max_new_tokens"]
        if self.pos + len(prompt) + max_new > self.max_ctx:
            self._refit(len(self._encode_turn("user", user)) + 4 + max_new)
            prompt = self.pending + self._encode_turn("user", user) + self.tok.encode(
                "<|im_start|>assistant\n", add_special_tokens=False).ids
        logits = self._feed(prompt)
        out, recent, text = [], prompt[-64:], ""
        try:
            for _ in range(max_new):
                t = self._sample(logits, recent)
                if t == self.eos:
                    break
                out.append(t)
                recent = (recent + [t])[-64:]
                logits = self._feed([t])
                cur = self.tok.decode(out)
                if not cur.endswith("\ufffd"):
                    text = cur
                    yield text
        finally:  # also when the caller stops early: the turn is closed and remembered
            text = self.tok.decode(out).strip()
            self.pending = [self.eos] + self.newline  # closes this reply in the next turn's feed
            self.history.append((user, text))
            self.last_reply, self.last_tokens = text, len(out)

    def chat(self, user, stream_sentences=True):
        """Generator: yields the reply sentence by sentence (or the whole reply at the end)."""
        said = 0
        for text in self._texts(user):
            if stream_sentences:
                m = None
                for m in SENTENCE_END.finditer(text, said):
                    pass
                if m:
                    yield text[said:m.end()].strip()
                    said = m.end()
        rest = self.last_reply[said:].strip() if stream_sentences else self.last_reply
        if rest:
            yield rest

    def deltas(self, user):
        """Generator: yields the reply piece by piece as it is generated (for a chat UI)."""
        sent = 0
        for text in self._texts(user):
            if len(text) > sent:
                yield text[sent:]
                sent = len(text)

    def fork(self, seed=None):
        """A new conversation that shares this one's model and tokenizer (one per web user)."""
        d = copy.copy(self)
        d.rng = np.random.default_rng(seed)
        d.states, d.pos = [s.copy() for s in self.snapshot[0]], self.snapshot[1]
        d.history, d.pending = [], []
        return d

    def reply(self, user):
        return " ".join(self.chat(user))


def bench(folder, models, threads_list, n_new=128):
    prompt_turns = ["chào bạn", "hôm nay mình hơi mệt vì công việc nhiều quá", "bạn có lời khuyên nào không"]
    for model in models:
        if not os.path.exists(os.path.join(folder, model)):
            continue
        for th in threads_list:
            d = Dora(folder, model=model, threads=th, seed=0)
            d.reply("chào bạn")  # warm-up
            d.reset()
            # prefill: one 100-token call
            ids = d.tok.encode("hôm nay " * 50, add_special_tokens=False).ids[:100]
            t = time.perf_counter(); d._feed(ids); pre = time.perf_counter() - t
            # decode: n_new single tokens
            t = time.perf_counter()
            for i in range(n_new):
                d._feed([ids[i % len(ids)]])
            dec = (time.perf_counter() - t) / n_new
            # time to the first spoken sentence, over a 3-turn chat
            d.reset()
            firsts = []
            for u in prompt_turns:
                t = time.perf_counter()
                for i, _ in enumerate(d.chat(u)):  # the whole reply is generated (it is the next turn's context)
                    if i == 0:
                        firsts.append(time.perf_counter() - t)
            print(f"{model:18s} {th} thread(s): decode {1 / dec:6.0f} tok/s | prefill {100 / pre:6.0f} tok/s | "
                  f"first sentence {1000 * np.median(firsts):5.0f} ms (median of {len(firsts)} turns)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--model", default=None, help="model_int4.onnx (default), model_int8.onnx or model.onnx")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--system", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    if args.bench:
        bench(args.folder, [args.model] if args.model else ["model.onnx", "model_int8.onnx", "model_int4.onnx"],
              [args.threads] if args.threads else [1, 2, 4])
        return
    d = Dora(args.folder, model=args.model, threads=args.threads, system=args.system, temperature=args.temperature)
    print(f"{d.model_name}, {d.sess.get_session_options().intra_op_num_threads} threads. Empty line = new conversation.")
    while True:
        try:
            u = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u:
            d.reset()
            print("(new conversation)")
            continue
        t = time.perf_counter()
        for i, s in enumerate(d.chat(u)):
            print(("" if i == 0 else " ") + s, end="", flush=True)
        print(f"   [{time.perf_counter() - t:.2f}s]")


if __name__ == "__main__":
    main()
