"""
Long-range exact recall: can a model find a key planted far back in its context?

Task (multi-query associative recall, MQAR, as in the Zoology benchmark of
Arora et al. 2023), with a gap of random filler between what is stored and
what is asked:

    k3 v7  k9 v1  ... (8 key -> value pairs)  [gap of filler tokens]  k9 v1  k3 v7 ...
                                                                       ^      ^
                                                   scored: after each query key, predict its value

The model is scored only on the value after each query key. Random guessing
among the 32 values gets 3%; guessing among the 8 values seen gets 12.5%.
Getting it right needs the exact key-value binding from `gap` + tokens back.

Every model is trained from scratch on this task with gaps of 0..--train-gap
tokens, then evaluated at fixed gaps. Gaps beyond the training range test
whether recall holds thousands of tokens back without ever having trained at
that length. Those gaps are run with cached token-by-token decoding, the same
path real long-context generation uses.

    python bench_recall.py
    python bench_recall.py --steps 3000 --eval-gaps 16 64 256 1024 4096
"""

import argparse
import math
import time

import torch

from demo.tiny_alphasharpe import AlphaSharpeConfig, TinyAlphaSharpe
from demo.tiny_deepseek_flash import DeepSeekFlashConfig, TinyDeepSeekFlash
from demo.tiny_gpt import GPTConfig, TinyGPT
from demo.tiny_gpt_oss import GPTOSSConfig, TinyGPTOSS
from demo.tiny_mamba3 import Mamba3Config, TinyMamba3

N_KEYS, N_VALUES, N_FILLER = 32, 32, 32  # token ids: keys 0-31, values 32-63, filler 64-95
VOCAB = N_KEYS + N_VALUES + N_FILLER


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["gpt-oss", "deepseek", "mamba3", "alphasharpe"],
                   choices=["gpt2", "gpt-oss", "deepseek", "mamba3", "alphasharpe"])
    p.add_argument("--pairs", type=int, default=8, help="key-value pairs per sequence")
    p.add_argument("--train-gap", type=int, default=256, help="training gaps are drawn from 0..train-gap")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--eval-gaps", type=int, nargs="+", default=[16, 64, 256, 1024, 4096])
    p.add_argument("--eval-seqs", type=int, default=64, help="sequences per gap within the training range")
    p.add_argument("--long-eval-seqs", type=int, default=16, help="sequences per gap beyond it (decoded)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def build(name, block_size):
    return {
        "gpt2": lambda: TinyGPT(GPTConfig(VOCAB, block_size=block_size)),
        "gpt-oss": lambda: TinyGPTOSS(GPTOSSConfig(VOCAB, block_size=block_size)),
        "deepseek": lambda: TinyDeepSeekFlash(DeepSeekFlashConfig(VOCAB, block_size=block_size)),
        "mamba3": lambda: TinyMamba3(Mamba3Config(VOCAB, block_size=block_size)),
        "alphasharpe": lambda: TinyAlphaSharpe(AlphaSharpeConfig(VOCAB, block_size=block_size)),
    }[name]()


def make_batch(batch, gap, pairs, gen):
    """Returns (tokens, targets): targets are -100 except after each query key."""
    keys = torch.stack([torch.randperm(N_KEYS, generator=gen)[:pairs] for _ in range(batch)])
    values = torch.randint(N_KEYS, N_KEYS + N_VALUES, (batch, pairs), generator=gen)
    store = torch.stack([keys, values], dim=-1).flatten(1)  # k v k v ...
    filler = torch.randint(N_KEYS + N_VALUES, VOCAB, (batch, gap), generator=gen)
    order = torch.stack([torch.randperm(pairs, generator=gen) for _ in range(batch)])
    q_keys, q_values = keys.gather(1, order), values.gather(1, order)
    query = torch.stack([q_keys, q_values], dim=-1).flatten(1)
    tokens = torch.cat([store, filler, query], dim=1)
    targets = torch.full_like(tokens, -100)
    q_pos = 2 * pairs + gap + 2 * torch.arange(pairs)  # positions of the query keys
    targets[:, q_pos] = q_values
    return tokens, targets


def train(model, args):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * (0.55 + 0.45 * math.cos(math.pi * s / args.steps)))
    gen = torch.Generator().manual_seed(args.seed)  # same batches for every model
    model.train()
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        gap = int(torch.randint(0, args.train_gap + 1, (1,), generator=gen))
        x, y = make_batch(args.batch_size, gap, args.pairs, gen)
        loss, ce = model.loss(x.to(args.device), y.to(args.device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.after_step()
        if step == 1 or step % max(1, args.steps // 5) == 0:
            print(f"  step {step:5d} | recall loss {ce.item():.3f}", flush=True)
    return time.perf_counter() - start


@torch.no_grad()
def recall_accuracy(model, gap, n_seqs, args, decode):
    model.eval()
    gen = torch.Generator().manual_seed(10_000 + gap)  # same test sequences for every model
    x, y = make_batch(n_seqs, gap, args.pairs, gen)
    x, y = x.to(args.device), y.to(args.device)
    scored = y != -100
    if not decode:
        correct = sum((model(xb).argmax(-1) == yb)[sb].sum().item()
                      for xb, yb, sb in zip(x.split(8), y.split(8), scored.split(8)))
        return correct / scored.sum().item()
    correct = 0
    for i in range(n_seqs):  # token by token with the model's cache, as in real generation
        cache = model.new_cache(x.shape[1] + 1, args.device)
        for t in range(x.shape[1]):
            logits = model.decode_step(x[i, t : t + 1], cache)
            if scored[i, t]:
                correct += int(logits.argmax().item() == y[i, t].item())
    return correct / scored.sum().item()


def main():
    args = parse_args()
    train_len = 4 * args.pairs + args.train_gap
    print(f"task: {args.pairs} key-value pairs, recall after a gap of filler; training gaps 0..{args.train_gap} "
          f"(sequences up to {train_len} tokens), {args.steps} steps x batch {args.batch_size}")
    print(f"chance: {100 / N_VALUES:.1f}% (any value), {100 / args.pairs:.1f}% (a value from the sequence)")

    names, table = [], []
    for name in args.models:
        torch.manual_seed(args.seed)
        model = build(name, block_size=train_len).to(args.device)
        names.append(model.name)
        print(f"\n== {model.name} ==", flush=True)
        seconds = train(model, args)
        row = []
        for gap in args.eval_gaps:
            beyond = gap > args.train_gap
            acc = recall_accuracy(model, gap, args.long_eval_seqs if beyond else args.eval_seqs, args, decode=beyond)
            row.append(acc)
            print(f"  gap {gap:6,}: recall {100 * acc:5.1f}%{'  (beyond training length)' if beyond else ''}",
                  flush=True)
        print(f"  trained in {seconds:.0f} s")
        table.append(row)

    col = 26
    print("\nExact recall accuracy (%), by gap between the stored pairs and the queries")
    print(f"{'gap (tokens)':>14}" + "".join(f"{n:>{col}}" for n in names))
    for j, gap in enumerate(args.eval_gaps):
        values = [r[j] for r in table]
        best = max(values)
        cells = "".join(f"{100 * v:.1f}{' *' if v == best else '  '}".rjust(col) for v in values)
        note = "  beyond training" if gap > args.train_gap else ""
        print(f"{gap:>14,}{cells}{note}")
    print(f"\n* = best. Chance: {100 / N_VALUES:.1f}% (any value), {100 / args.pairs:.1f}% (a value seen in the sequence).")


if __name__ == "__main__":
    main()
