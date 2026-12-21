"""Dora on Qwen3-0.6B (LoRA fine-tuned) on a CPU with onnxruntime-genai: same interface as
scripts/dora_runtime.py (chat / deltas / reset / fork / reply), so dora_web.py can serve it.
Needs onnxruntime-genai, numpy and the folder written by scripts/export_qwen.py.

    python scripts/qwen_runtime.py out/qwen_edge/dora_int4            # chat in the terminal
    python scripts/qwen_runtime.py out/qwen_edge/dora_int4 --bench    # speed

What makes it fast on a weak CPU:
  * int4 weights (MatMulNBits, int8 dot products: accuracy_level 4), GroupQueryAttention with a
    preallocated KV cache that is written in place (no copy of the cache per token);
  * the KV cache is kept between turns: a new turn feeds only its own tokens;
  * prefill computes the lm_head for the last token only;
  * optional trimmed output vocabulary (vocab_map.npy): the lm_head only scores the ~tokens
    seen in Vietnamese text instead of all 151,936, about a quarter of the per-token work;
  * replies stream sentence by sentence, so TTS can start after the first sentence.
Unlike the Flash model, the KV cache grows with the conversation: ~224 KB per token here
(28 layers x 2 x 8 heads x 128, fp32), preallocated for max_ctx tokens per conversation.
"""

import argparse
import copy
import json
import os
import re
import time

import numpy as np
import onnxruntime_genai as og

SENTENCE_END = re.compile(r"[.!?…]+[\"'”)]*\s")
SYSTEM = ('Bạn là Dora, một người bạn đồng hành AI thân thiện, ấm áp và tinh tế. '
          'Dora trò chuyện bằng tiếng Việt tự nhiên, xưng "mình" và gọi người dùng '
          'là "bạn", biết lắng nghe, quan tâm đến cảm xúc của người dùng và trả lời '
          'ngắn gọn, chân thành.')
GEN = {"temperature": 0.7, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.1, "max_new_tokens": 160}


class QwenDora:
    def __init__(self, folder, threads=None, system=None, max_ctx=1024, seed=None, **gen):
        self.cfg_model = json.load(open(os.path.join(folder, "genai_config.json")))["model"]["decoder"]
        cfg = og.Config(folder)
        cfg.overlay(json.dumps({"model": {"decoder": {"session_options": {
            "intra_op_num_threads": threads or min(4, os.cpu_count() or 1), "inter_op_num_threads": 1}}}}))
        cfg.clear_providers()
        self.model = og.Model(cfg)
        self.tokenizer = og.Tokenizer(self.model)
        self.threads = threads
        self.model_name = os.path.basename(os.path.normpath(folder))
        vm = os.path.join(folder, "vocab_map.npy")
        self.vocab_map = np.load(vm) if os.path.exists(vm) else None  # logits index -> token id
        if self.vocab_map is not None:
            self.inv = {int(t): i for i, t in enumerate(self.vocab_map)}
            self.model_name += f" (lm_head trimmed to {len(self.vocab_map)} tokens)"
        self.eos = self._enc("<|im_end|>")[0]
        self.newline = self._enc("\n")
        self.ban = [t for t in (self._enc("<think>") + self._enc("</think>")) if t != self.eos]
        self.gen = dict(GEN, **{k: v for k, v in gen.items() if v is not None})
        self.max_ctx = max_ctx
        L, H, D = (self.cfg_model.get(k) for k in ("num_hidden_layers", "num_key_value_heads", "head_size"))
        self.kv_bytes = 2 * L * H * D * 4 * max_ctx  # per conversation, fp32, preallocated
        self.rng = np.random.default_rng(seed)
        self.system = system or SYSTEM
        self.gen_obj = None
        self.reset()

    def _enc(self, text):
        return [int(t) for t in self.tokenizer.encode(text)]

    def _dec(self, ids):
        return self.tokenizer.decode(np.array(ids, dtype=np.int32))

    def _encode_turn(self, role, content):
        return self._enc(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    # -- state --------------------------------------------------------------
    def _new_generator(self):
        p = og.GeneratorParams(self.model)
        p.set_search_options(max_length=self.max_ctx, batch_size=1)
        return og.Generator(self.model, p)

    def _feed(self, ids):
        """Run new tokens through the model; returns the logits after the last one."""
        self.gen_obj.append_tokens(np.array(ids, dtype=np.int32))
        self.pos += len(ids)
        return self.gen_obj.get_logits().reshape(-1)

    def reset(self, system=None):
        """Start a new conversation (optionally with a new system prompt)."""
        if system is not None and system != self.system:
            self.system = system
            self.gen_obj = None
        self.history, self.pending = [], []
        if self.gen_obj is not None and self.n_sys:
            self.gen_obj.rewind_to(self.n_sys)  # keep the system prompt's cache
            self.pos = self.n_sys
            return
        self.gen_obj, self.pos = self._new_generator(), 0
        self._feed(self._encode_turn("system", self.system))
        self.n_sys = self.pos

    def _refit(self, needed):
        """Drop the oldest turns until the context fits, then re-feed the rest once."""
        keep = list(self.history)
        while keep:
            keep.pop(0)
            n = self.n_sys + sum(len(self._encode_turn("user", u)) + len(self._encode_turn("assistant", a))
                                 for u, a in keep)
            if n + needed <= self.max_ctx:
                break
        self.gen_obj.rewind_to(self.n_sys)
        self.pos, self.history, self.pending = self.n_sys, keep, []
        ids = [t for u, a in keep for t in self._encode_turn("user", u) + self._encode_turn("assistant", a)]
        if ids:
            self._feed(ids)

    # -- sampling -----------------------------------------------------------
    def _sample(self, logits, recent):
        g = self.gen
        logits = logits.astype(np.float32).copy()
        vm = self.vocab_map
        idx = (lambda ids: [self.inv[t] for t in ids if t in self.inv]) if vm is not None else (lambda ids: ids)
        if self.ban:
            logits[idx(self.ban)] = -np.inf
        rp = g["repetition_penalty"]
        if rp != 1.0 and recent:
            r = np.unique(np.array(idx(recent), dtype=np.int64))
            v = logits[r]
            logits[r] = np.where(v > 0, v / rp, v * rp)
        t = g["temperature"]
        if t <= 0:
            i = int(np.argmax(logits))
        else:
            logits /= t
            k = g.get("top_k") or 0
            cand = np.argpartition(-logits, k)[:k] if 0 < k < logits.size else np.arange(logits.size)
            cand = cand[np.argsort(-logits[cand])]
            p = np.exp(logits[cand] - logits[cand[0]])
            p /= p.sum()
            cut = int(np.searchsorted(np.cumsum(p), g["top_p"])) + 1
            i = int(cand[self.rng.choice(cut, p=p[:cut] / p[:cut].sum())])
        return int(vm[i]) if vm is not None else i

    # -- chat ---------------------------------------------------------------
    def _texts(self, user):
        head = self._enc("<|im_start|>assistant\n")
        prompt = self.pending + self._encode_turn("user", user) + head
        max_new = self.gen["max_new_tokens"]
        if self.pos + len(prompt) + max_new > self.max_ctx:
            self._refit(len(self._encode_turn("user", user)) + len(head) + max_new + 2)
            prompt = self.pending + self._encode_turn("user", user) + head
        logits = self._feed(prompt)
        out, recent, text, unfed = [], prompt[-64:], "", None
        try:
            tok = self._sample(logits, recent)
            while tok != self.eos:
                unfed = tok
                out.append(tok)
                recent = (recent + [tok])[-64:]
                cur = self._dec(out)
                if not cur.endswith("�"):
                    text = cur
                    yield text
                if len(out) >= max_new:
                    break
                tok = self._sample(self._feed([tok]), recent)
                unfed = None
        finally:  # also when the caller stops early: the turn is closed and remembered
            text = self._dec(out).strip()
            self.pending = ([unfed] if unfed is not None else []) + [self.eos] + self.newline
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
        """A new conversation sharing the model (its own KV cache: max_ctx x ~224 KB)."""
        d = copy.copy(self)
        d.rng = np.random.default_rng(seed)
        d.gen_obj = None
        d.reset()
        return d

    def reply(self, user):
        return " ".join(self.chat(user))


def bench(folder, threads_list, max_ctx):
    turns = ["chào bạn", "hôm nay mình hơi mệt vì công việc nhiều quá", "bạn có lời khuyên nào không",
             "mình hay bị mất ngủ nữa", "kể cho mình nghe chuyện gì vui đi", "cảm ơn bạn nhé"]
    for th in threads_list:
        d = QwenDora(folder, threads=th, seed=0, max_ctx=max_ctx)
        d.reply("chào bạn")
        n_tok, total, firsts, pre = 0, 0.0, [], []
        for rep in range(2):
            d.reset()
            for u in turns:
                t = time.perf_counter()
                for i, _ in enumerate(d.chat(u)):
                    if i == 0:
                        firsts.append(time.perf_counter() - t)
                total += time.perf_counter() - t
                n_tok += d.last_tokens
        print(f"{d.model_name} {th} thread(s): {n_tok / total:5.1f} tok/s, first sentence "
              f"{1000 * np.median(firsts):4.0f} ms, {n_tok / 12:.0f} tokens/reply", flush=True)
        if th == threads_list[-1]:
            print("sample:", d.history[-3:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--system", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max_ctx", type=int, default=1024)
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()
    if args.bench:
        bench(args.folder, [args.threads] if args.threads else [1, 2, 4], args.max_ctx)
        return
    d = QwenDora(args.folder, threads=args.threads, system=args.system, temperature=args.temperature,
                 max_ctx=args.max_ctx)
    print(f"{d.model_name}. Empty line = new conversation.")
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
