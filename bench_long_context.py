"""
Long-context generation benchmark: decoding speed and KV-cache size for the
GPT-2-style, gpt-oss-style, DeepSeek-V4-Flash-style, Mamba-3-style and
AlphaSharpe models.

For each context length L, each model starts with a KV cache that already holds
L tokens and generates --tokens more, one at a time (batch 1).

Filling a real 1M-token context first is out of reach on a laptop: GPT-2's full
attention alone would compute about 5 x 10^11 scores per head. So each cache is filled with
random values of exactly the right size. Decoding cost depends on how much is
cached, not on its values, so this measures the true per-token cost. The
weights are untrained for the same reason.

Before timing, the script checks that each model's cached decoding gives the
same logits as running the full sequence through it.

    python bench_long_context.py                     # gpt-oss, DeepSeek, Mamba-3, AlphaSharpe
    python bench_long_context.py --models gpt2 gpt-oss deepseek mamba3 alphasharpe
    python bench_long_context.py --contexts 1024 65536 1048576 --tokens 64
"""

import argparse
import gc
import time

import torch

from demo.tiny_alphasharpe import AlphaSharpeConfig, TinyAlphaSharpe
from demo.tiny_deepseek_flash import DeepSeekFlashConfig, TinyDeepSeekFlash
from demo.tiny_gpt import GPTConfig, TinyGPT
from demo.tiny_gpt_oss import GPTOSSConfig, TinyGPTOSS
from demo.tiny_mamba3 import Mamba3Config, TinyMamba3

VOCAB = 96  # same character vocabulary size as main.py

MODELS = {
    "gpt2": lambda: TinyGPT(GPTConfig(VOCAB)),
    "gpt-oss": lambda: TinyGPTOSS(GPTOSSConfig(VOCAB)),
    "deepseek": lambda: TinyDeepSeekFlash(DeepSeekFlashConfig(VOCAB)),
    "mamba3": lambda: TinyMamba3(Mamba3Config(VOCAB)),
    "alphasharpe": lambda: TinyAlphaSharpe(AlphaSharpeConfig(VOCAB)),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096, 16384, 65536, 262144, 1048576])
    p.add_argument("--tokens", type=int, default=32, help="tokens generated per measurement")
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=["gpt-oss", "deepseek", "mamba3", "alphasharpe"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def check_cached_decoding(model, device):
    x = torch.randint(0, VOCAB, (1, 64), device=device)
    full = model(x)[0]
    cache = model.new_cache(64, device)
    steps = torch.stack([model.decode_step(x[0, t : t + 1], cache) for t in range(64)])
    return (steps - full).abs().max().item()


@torch.no_grad()
def time_decoding(model, context, n_tokens, device):
    """Returns (tokens per second, median of 3 runs; cache size in MB at `context` tokens)."""
    cache = model.new_cache(context + 3 * n_tokens + 4, device)  # 2 warm-up tokens + 3 timed runs
    cache.fill_random(context)
    cache_mb = cache.floats() * 4 / 2**20
    token = torch.zeros(1, dtype=torch.long, device=device)
    for _ in range(2):  # warm up
        token = model.decode_step(token, cache).argmax().view(1)
    runs = []
    for _ in range(3):
        sync(device)
        start = time.perf_counter()
        for _ in range(n_tokens):
            token = model.decode_step(token, cache).argmax().view(1)
        sync(device)
        runs.append(n_tokens / (time.perf_counter() - start))
    tok_per_s = sorted(runs)[1]
    del cache
    gc.collect()
    return tok_per_s, cache_mb


def print_table(title, contexts, names, rows, fmt, best):
    col = 26
    print(f"\n{title}")
    print(f"{'context':>10}" + "".join(f"{n:>{col}}" for n in names))
    for ctx, values in zip(contexts, rows):
        winner = best(values)
        cells = "".join(f"{fmt(v) + (' *' if v == winner else '  '):>{col}}" for v in values)
        print(f"{ctx:>10,}{cells}")


def main():
    args = parse_args()
    torch.manual_seed(0)
    models = [MODELS[name]().to(args.device).eval() for name in args.models]
    names = [m.name for m in models]
    print(f"device: {args.device}, batch 1, {args.tokens} generated tokens per measurement")

    print("\nCached decoding vs full forward pass (max abs logit difference, 64 tokens):")
    for m in models:
        print(f"  {m.name:26s}{check_cached_decoding(m, args.device):.1e}")

    for m in models:  # warm up threads and allocator before timing anything
        time_decoding(m, 1024, 8, args.device)

    speed_rows, cache_rows = [], []
    for ctx in args.contexts:
        results = [time_decoding(m, ctx, args.tokens, args.device) for m in models]
        speed_rows.append([r[0] for r in results])
        cache_rows.append([r[1] for r in results])
        print(f"  context {ctx:>9,}: " + ", ".join(f"{n} {s:,.0f} tok/s" for n, (s, _) in zip(names, results)))

    print_table("Generation speed (tokens/s, higher is better)", args.contexts, names, speed_rows,
                lambda v: f"{v:,.0f}", max)
    print_table("KV cache / recurrent state size (MB, lower is better)", args.contexts, names, cache_rows,
                lambda v: f"{v:,.2f}" if v < 10 else f"{v:,.0f}", min)
    print("\n* = best. GPT-2 caches K and V for every token in every layer; gpt-oss only for its full-")
    print("attention layers (sliding layers keep 16 tokens) and with 2 shared K/V heads; DeepSeek keeps a")
    print("small latent per entry, and only for compressed blocks beyond a 16-token window. Mamba-3 keeps")
    print("a fixed-size state; AlphaSharpe keeps 3 such states plus one latent per 16 tokens in one layer.")


if __name__ == "__main__":
    main()
