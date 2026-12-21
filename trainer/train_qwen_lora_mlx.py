"""LoRA fine-tune of a Qwen3 chat model on the Dora conversation data with MLX.

Every assistant turn is a training target (not only the last one), the format is
plain ChatML without a <think> block (the runtime bans <think>), and the loss is
taken only on assistant tokens, which also skips most of the 151k-wide lm_head.

    python trainer/train_qwen_lora_mlx.py --model out/qwen3-0.6b \
        --data dataset/vi/distill/sft.jsonl --out out/qwen3_dora_lora --minutes 60
    python -m mlx_lm fuse --model out/qwen3-0.6b \
        --adapter-path out/qwen3_dora_lora --save-path out/qwen3_dora
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

DORA_SYSTEM = ('Bạn là Dora, một người bạn đồng hành AI thân thiện, ấm áp và tinh tế. '
               'Dora trò chuyện bằng tiếng Việt tự nhiên, xưng "mình" và gọi người dùng '
               'là "bạn", biết lắng nghe, quan tâm đến cảm xúc của người dùng và trả lời '
               'ngắn gọn, chân thành.')


def encode(tok, msgs, max_len):
    """ChatML ids and a 0/1 mask marking the assistant reply tokens (+ <|im_end|>)."""
    if not msgs or msgs[0]["role"] != "system":
        msgs = [{"role": "system", "content": DORA_SYSTEM}] + msgs
    ids, mask = [], []

    def add(text, train):
        t = tok.encode(text, add_special_tokens=False)
        ids.extend(t)
        mask.extend([train] * len(t))

    for m in msgs:
        if m["role"] == "assistant":
            add("<|im_start|>assistant\n", 0)
            add(m["content"].strip() + "<|im_end|>", 1)
            add("\n", 0)
        else:
            add(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n", 0)
    ids, mask = ids[:max_len], mask[:max_len]
    return ids, mask


def batches(rows, budget, shuffle=True, seq=1024):
    """Fixed-shape batches (budget // seq rows of seq tokens): conversations are packed whole
    into rows, one after another (a new row when the next one does not fit). One shape for
    every step keeps MLX fast; with a new shape per batch it ran about 3x slower."""
    order = list(range(len(rows)))
    if shuffle:
        random.shuffle(order)
    packed, cur, cur_m = [], [], []
    for i in order:
        ids, mask = rows[i]
        if cur and len(cur) + len(ids) > seq:
            packed.append((cur, cur_m))
            cur, cur_m = [], []
        cur, cur_m = cur + ids, cur_m + mask
    if cur:
        packed.append((cur, cur_m))
    B = max(1, budget // seq)
    for s in range(0, len(packed), B):
        chunk = packed[s:s + B]
        x = np.zeros((B, seq), np.int32)
        w = np.zeros((B, seq), np.float32)
        for j, (ids, mask) in enumerate(chunk):
            x[j, :len(ids)] = ids
            w[j, :len(ids) - 1] = mask[1:]
        pos = np.nonzero(w.reshape(-1))[0].astype(np.int32)  # positions whose next token is a target
        n = len(pos)
        P = -(-n // 512) * 512  # few distinct shapes for the lm_head too
        wt = np.zeros(P, np.float32)
        wt[:n] = 1
        pos = np.concatenate([pos, np.zeros(P - n, np.int32)])
        yield x, pos, wt


def loss_fn(model, x, pos, wt):
    h = model.model(x)                                    # (B, L, D), final norm applied
    B, L, D = h.shape
    h = h.reshape(B * L, D)[pos]
    y = x.reshape(-1)
    tgt = mx.take(y, pos + 1)                             # next token of each position
    logits = model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings \
        else model.lm_head(h)
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), tgt)
    return (ce * wt).sum() / wt.sum()


def evaluate(model, rows, budget):
    tot, n = 0.0, 0
    for x, pos, wt in batches(rows, budget, shuffle=False):
        l = loss_fn(model, mx.array(x), mx.array(pos), mx.array(wt))
        tot += l.item() * wt.sum()
        n += wt.sum()
    return tot / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="out/qwen3-0.6b")
    p.add_argument("--data", default="dataset/vi/distill/sft.jsonl")
    p.add_argument("--out", default="out/qwen3_dora_lora")
    p.add_argument("--minutes", type=float, default=60)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--scale", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--budget", type=int, default=4096, help="tokens per batch")
    p.add_argument("--max_len", type=int, default=1024)
    p.add_argument("--val", type=int, default=400)
    p.add_argument("--est_tok_s", type=float, default=1000, help="for the LR schedule length")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)

    model, tok = load(a.model)
    model.freeze()
    linear_to_lora_layers(model, len(model.layers),
                          {"rank": a.rank, "scale": a.scale, "dropout": 0.0})
    n_train = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"lora params {n_train / 1e6:.2f}M")

    lines = open(a.data).read().splitlines()
    random.shuffle(lines)
    rows = []
    for l in lines:
        d = json.loads(l)
        ids, mask = encode(tok, d.get("conversations") or d["messages"], a.max_len)
        if sum(mask):
            rows.append((ids, mask))
    val, train = rows[:a.val], rows[a.val:]
    ntok = sum(len(r[0]) for r in train)
    print(f"train {len(train)} convs {ntok / 1e6:.2f}M tokens, val {len(val)}")

    total_steps = int(a.minutes * 60 * a.est_tok_s / a.budget)
    warm = 30
    sched = optim.join_schedules(
        [optim.linear_schedule(1e-7, a.lr, warm),
         optim.cosine_decay(a.lr, max(total_steps - warm, 1), a.lr * 0.1)], [warm])
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.0)
    lg = nn.value_and_grad(model, loss_fn)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def save():
        mx.save_safetensors(str(out / "adapters.safetensors"),
                            dict(tree_flatten(model.trainable_parameters())))
        json.dump({"fine_tune_type": "lora", "num_layers": len(model.layers),
                   "lora_parameters": {"rank": a.rank, "scale": a.scale, "dropout": 0.0}},
                  open(out / "adapter_config.json", "w"), indent=2)

    print(f"val loss start {evaluate(model, val, a.budget):.4f}", flush=True)
    t0 = time.time()
    step, seen, epoch, done = 0, 0, 0, False
    while not done:
        epoch += 1
        for x, pos, wt in batches(train, a.budget):
            model.train()
            loss, g = lg(model, mx.array(x), mx.array(pos), mx.array(wt))
            opt.update(model, g)
            mx.eval(loss, model.trainable_parameters(), opt.state)
            step += 1
            seen += x.size
            el = time.time() - t0
            if step % 20 == 0:
                print(f"ep {epoch} step {step}/{total_steps} loss {loss.item():.4f} "
                      f"lr {opt.learning_rate.item():.2e} {seen / el:.0f} tok/s "
                      f"{seen / 1e6:.2f}M tok {el / 60:.1f} min "
                      f"mem {mx.get_peak_memory() / 1e9:.1f}GB", flush=True)
            if step % 300 == 0:
                save()
            if el > a.minutes * 60 or step >= total_steps:
                done = True
                break
    save()
    print(f"val loss end {evaluate(model, val, a.budget):.4f}  steps {step} "
          f"tokens {seen / 1e6:.2f}M time {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
