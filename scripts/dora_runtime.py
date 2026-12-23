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
from tokenizers import Tokenizer

SENTENCE_END = re.compile(r"[.!?…]+[\"'”)]*\s")


class Dora:
    def __init__(self, folder, model=None, threads=None, system=None, max_ctx=1024, seed=None, spec=False, **gen):
        self.cfg = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
        if model is None:
            model = next(m for m in ("model_int4.onnx", "model_int8.onnx", "model.onnx")
                         if os.path.exists(os.path.join(folder, m)))
        import onnxruntime as ort  # here: scripts/dora_native.py uses this module without it
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = threads or min(4, os.cpu_count() or 1)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(os.path.join(folder, model), so, providers=["CPUExecutionProvider"])
        # single-token graph (export_flash.py writes <model>_decode.onnx): far fewer nodes per token
        dec = os.path.join(folder, model.replace(".onnx", "_decode.onnx"))
        self.dec = ort.InferenceSession(dec, so, providers=["CPUExecutionProvider"]) if os.path.exists(dec) else None
        # spec=True: two tokens per call (<model>_spec.onnx), MTP drafts the next token and the model
        # checks it (same output distribution). Measured on a 1-vCPU x86 server: int4 +12%, int8 +0%
        # (a 2-token call costs ~1.4-1.55x a 1-token call, ~65% of drafts accepted); slower on an M1.
        sp = os.path.join(folder, model.replace(".onnx", "_spec.onnx"))
        self.spec = ort.InferenceSession(sp, so, providers=["CPUExecutionProvider"]) if spec and os.path.exists(sp) else None
        self.model_name = model + (" + MTP speculative" if self.spec else " + decode graph" if self.dec else "")
        self.tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        if not hasattr(self.tok, "encode"):  # tokenizers >= 1.0: encode/decode live on the compiled form
            self.tok = self.tok.compile()
        self.names = [s["name"] for s in self.cfg["states"]]
        self.mamba_names = [n for n in self.names if n.startswith("m")]
        self.drafts = self.accepted = 0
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

    def _run(self, sess, **feeds):
        feeds.update(zip(self.names, self.states))
        return dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))

    def _feed(self, ids):
        """Run new tokens through the model; returns the logits after the last one."""
        sess = self.dec if (self.dec is not None and len(ids) == 1 and self.pos > 0) else self.sess
        r = self._run(sess, input_ids=np.array([ids], dtype=np.int64), pos=np.array(self.pos, dtype=np.int64))
        self.states, self.pos = [r[f"new_{n}"] for n in self.names], self.pos + len(ids)
        self.hidden = r["hidden"].reshape(-1, r["hidden"].shape[-1])[-1:]  # (1, d): the MTP draft starts from it
        return r["logits"][-1]

    def _encode_turn(self, role, content):
        return self.tok.encode(f"<|im_start|>{role}\n{content}<|im_end|>\n", add_special_tokens=False).ids

    def reset(self, system=None):
        """Start a new conversation (optionally with a new system prompt)."""
        if system is not None:
            self.system = system
        self.states, self.pos = self._fresh()
        self.hidden = None
        self.history = []  # (user, reply) pairs of this conversation
        self.pending = []  # tokens decided but not yet fed (end of the last reply)
        if self.system:
            self._feed(self._encode_turn("system", self.system))
        self.snapshot = ([s.copy() for s in self.states], self.pos, self.hidden)

    def _refit(self, needed):
        """Drop the oldest turns until the context fits, then re-feed the rest once."""
        keep = list(self.history)
        while keep:
            keep.pop(0)
            n = self.snapshot[1] + sum(len(self._encode_turn("user", u)) + len(self._encode_turn("assistant", a))
                                       for u, a in keep)
            if n + needed <= self.max_ctx:
                break
        self.states, self.pos, self.hidden = [s.copy() for s in self.snapshot[0]], self.snapshot[1], self.snapshot[2]
        self.history, self.pending = keep, []
        ids = [t for u, a in keep for t in self._encode_turn("user", u) + self._encode_turn("assistant", a)]
        if ids:
            self._feed(ids)

    # -- sampling -----------------------------------------------------------
    def _dist(self, logits, recent):
        """Candidate token ids and their probabilities after the ban list, repetition penalty,
        temperature, top-k and top-p (greedy: the argmax with probability 1)."""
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
            return np.array([int(np.argmax(logits))]), np.ones(1)
        logits /= t
        k = g.get("top_k") or 0
        cand = np.argpartition(-logits, k)[:k] if 0 < k < logits.size else np.arange(logits.size)
        cand = cand[np.argsort(-logits[cand])]
        p = np.exp(logits[cand] - logits[cand[0]])
        p /= p.sum()
        cut = int(np.searchsorted(np.cumsum(p), g["top_p"])) + 1
        return cand[:cut], p[:cut] / p[:cut].sum()

    def _sample(self, logits, recent):
        cand, p = self._dist(logits, recent)
        return int(cand[self.rng.choice(len(cand), p=p)])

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
        out, recent = [], prompt[-64:]
        unfed, eos_fed = None, False  # the last emitted token if not yet in the state; eos already fed
        text = ""

        def emit(t):
            nonlocal recent, text
            out.append(t)
            recent = (recent + [t])[-64:]
            cur = self.tok.decode(out)
            if not cur.endswith("\ufffd"):
                text = cur
                return True
            return False

        try:
            tok = self._sample(logits, recent)
            while tok != self.eos:
                unfed = tok
                if emit(tok):
                    yield text
                if len(out) >= max_new:
                    break
                if self.spec is None or self.hidden is None:
                    tok = self._sample(self._feed([tok]), recent)
                    unfed = None
                    continue
                # speculative step: feed tok, MTP drafts d, the model scores both positions
                r = self._run(self.spec, input_ids=np.array([[tok]], dtype=np.int64), h_prev=self.hidden,
                              pos=np.array(self.pos, dtype=np.int64))
                unfed, d, L = None, int(r["draft"][0]), r["logits"]
                cand, p = self._dist(L[0], recent)
                self.drafts += 1
                if self.rng.random() < p[cand == d].sum():  # accept d with the model's own probability of it
                    self.accepted += 1
                    self.states, self.pos = [r[f"new_{n}"] for n in self.names], self.pos + 2
                    self.hidden = r["hidden"][1:2]
                    if d == self.eos:
                        eos_fed = True
                        break
                    if emit(d):
                        yield text
                    if len(out) >= max_new:
                        break
                    tok = self._sample(L[1], recent)
                else:  # keep the state after tok only; sample from the model's distribution without d
                    s1 = {n: r[f"s1_{n}"] for n in self.mamba_names}
                    self.states = [s1[n] if n in s1 else r[f"new_{n}"][:, :-1] for n in self.names]
                    self.pos += 1
                    self.hidden = r["hidden"][0:1]
                    keep = cand != d
                    tok = int(cand[keep][self.rng.choice(int(keep.sum()), p=p[keep] / p[keep].sum())]) if keep.any() else int(cand[0])
        finally:  # also when the caller stops early: the turn is closed and remembered
            text = self.tok.decode(out).strip()
            # what the next turn must feed first to close this reply
            self.pending = self.newline if eos_fed else ([unfed] if unfed is not None else []) + [self.eos] + self.newline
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
        d.states, d.pos, d.hidden = [s.copy() for s in self.snapshot[0]], self.snapshot[1], self.snapshot[2]
        d.history, d.pending = [], []
        d.drafts = d.accepted = 0
        return d

    def reply(self, user):
        return " ".join(self.chat(user))


def bench(folder, models, threads_list):
    """Whole replies over a short conversation, with and without MTP speculative decoding:
    generated tokens per second (prompt feeding included), time to the first sentence, and how
    many drafts were accepted."""
    turns = ["chào bạn", "hôm nay mình hơi mệt vì công việc nhiều quá", "bạn có lời khuyên nào không",
             "mình hay bị mất ngủ nữa", "kể cho mình nghe chuyện gì vui đi", "cảm ơn bạn nhé"]
    for model in models:
        if not os.path.exists(os.path.join(folder, model)):
            continue
        for th in threads_list:
            for spec in (False, True):
                d = Dora(folder, model=model, threads=th, seed=0, spec=spec)
                if spec and d.spec is None:
                    continue
                d.reply("chào bạn")  # warm-up
                d.reset()
                d.drafts = d.accepted = 0
                n_tok, total, firsts = 0, 0.0, []
                for rep in range(3):
                    d.reset()
                    for u in turns:
                        t = time.perf_counter()
                        for i, _ in enumerate(d.chat(u)):  # whole reply (it is the next turn's context)
                            if i == 0:
                                firsts.append(time.perf_counter() - t)
                        total += time.perf_counter() - t
                        n_tok += d.last_tokens
                acc = f", {100 * d.accepted / max(d.drafts, 1):.0f}% drafts accepted" if spec else ""
                print(f"{model:16s} {th} thread(s) {'MTP spec' if spec else 'plain   '}: {n_tok / total:5.0f} tok/s, "
                      f"first sentence {1000 * np.median(firsts):4.0f} ms{acc}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--model", default=None, help="model_int4.onnx (default), model_int8.onnx or model.onnx")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--system", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--spec", action="store_true", help="MTP speculative decoding (if <model>_spec.onnx exists)")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    if args.bench:
        bench(args.folder, [args.model] if args.model else ["model.onnx", "model_int8.onnx", "model_int4.onnx"],
              [args.threads] if args.threads else [1, 2, 4])
        return
    d = Dora(args.folder, model=args.model, threads=args.threads, system=args.system, temperature=args.temperature,
             spec=args.spec)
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
