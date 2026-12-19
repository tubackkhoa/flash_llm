"""
Benchmark: five language-model designs with the same parameter budget (~217K),
trained the same way on the same text:

    GPT-2 style              the classic 2019 design: dense, full attention
    gpt-oss style            the latest public GPT design (OpenAI, 2025): MoE,
                             GQA, sliding/full attention, attention sinks
    DeepSeek-V4-Flash style  MLA, SWA/CSA/HCA compressed attention, mHC, MoE,
                             multi-token prediction
    Mamba-3 style            not a Transformer: a state-space model with a
                             fixed-size state instead of a KV cache
    AlphaSharpe              hybrid built for fast generation: Mamba-3 layers,
                             one compressed latent-attention layer, MoE

    python main.py                   # train gpt-oss, DeepSeek, Mamba-3, AlphaSharpe
    python main.py --models gpt2 gpt-oss deepseek mamba3 alphasharpe
    python main.py --steps 3000      # train longer
    python main.py --device mps      # cpu | mps | cuda (default: cuda if available)

Code:
    demo/gluon_ops.py             Triton Gluon kernels: LayerNorm, RMSNorm,
                                  masked softmax (+ sinks), GELU, SwiGLU variants
    demo/tiny_gpt.py              GPT-2 style
    demo/tiny_gpt_oss.py          gpt-oss style
    demo/tiny_deepseek_flash.py   DeepSeek-V4-Flash style: MLA, SWA/CSA/HCA
                                  attention, mHC, MoE, multi-token prediction
    demo/tiny_mamba3.py           Mamba-3 style: trapezoidal, complex-valued SSM
    demo/tiny_alphasharpe.py      AlphaSharpe

Gluon kernels run only on an NVIDIA GPU, at inference time. On a GPU the script
also checks each model's Gluon output against its PyTorch output.
"""

import argparse
import math
import string
import time
from pathlib import Path

import torch

from demo import gluon_ops
from demo.tiny_alphasharpe import AlphaSharpeConfig, TinyAlphaSharpe
from demo.tiny_deepseek_flash import DeepSeekFlashConfig, TinyDeepSeekFlash
from demo.tiny_gpt import GPTConfig, TinyGPT
from demo.tiny_gpt_oss import GPTOSSConfig, TinyGPTOSS
from demo.tiny_mamba3 import Mamba3Config, TinyMamba3

BLOCK_SIZE = 64


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--eval-batches", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--models", nargs="+", choices=["gpt2", "gpt-oss", "deepseek", "mamba3", "alphasharpe"],
                   default=["gpt-oss", "deepseek", "mamba3", "alphasharpe"])
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data: the English README as a character-level corpus. Every 10th chunk of
# 1,000 characters is held out for validation, so both splits mix prose,
# code and tables in the same way.
# ---------------------------------------------------------------------------
def load_corpus():
    text = (Path(__file__).parent / "README_en.md").read_text(encoding="utf-8")
    allowed = set(string.printable) - set("\r\x0b\x0c")
    text = "".join(c for c in text if c in allowed)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    chunks = data.split(1000)
    train = torch.cat([c for i, c in enumerate(chunks) if i % 10 != 9])
    val = torch.cat([c for i, c in enumerate(chunks) if i % 10 == 9])
    return train, val, chars


def get_batch(data, batch_size, gen, device):
    ix = torch.randint(len(data) - BLOCK_SIZE - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i : i + BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i + 1 : i + BLOCK_SIZE + 1] for i in ix])  # next character
    return x.to(device), y.to(device)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


# ---------------------------------------------------------------------------
# Train / evaluate / time
# ---------------------------------------------------------------------------
def train(model, data, args):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * (0.55 + 0.45 * math.cos(math.pi * s / args.steps))
    )
    gen = torch.Generator().manual_seed(args.seed)  # same batches for both models
    model.train()
    sync(args.device)
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        x, y = get_batch(data, args.batch_size, gen, args.device)
        loss, ce = model.loss(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.after_step()
        if step == 1 or step % max(1, args.steps // 5) == 0:
            print(f"  step {step:5d} | next-char loss {ce.item():.4f}")
    sync(args.device)
    return args.steps * args.batch_size * BLOCK_SIZE / (time.perf_counter() - start)


@torch.no_grad()
def evaluate(model, data, args):
    model.eval()
    gen = torch.Generator().manual_seed(1234)  # same validation batches for both
    losses, correct = [], 0
    for _ in range(args.eval_batches):
        x, y = get_batch(data, args.batch_size, gen, args.device)
        logits = model(x)
        losses.append(torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()).item())
        correct += (logits.argmax(-1) == y).sum().item()
    accuracy = correct / (args.eval_batches * args.batch_size * BLOCK_SIZE)
    return sum(losses) / len(losses), accuracy


@torch.no_grad()
def time_it(fn, device, repeats):
    fn()  # warm up (and compile kernels on the GPU)
    sync(device)
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    sync(device)
    return (time.perf_counter() - start) / repeats


@torch.no_grad()
def generate(model, idx, n):
    """Sample one character at a time. No KV cache: the context is recomputed each step."""
    for _ in range(n):
        logits = model(idx[:, -BLOCK_SIZE:])
        probs = torch.softmax(logits[:, -1] / 0.8, dim=-1)
        idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    return idx


@torch.no_grad()
def check_gluon(model, data, args):
    x, _ = get_batch(data, 8, torch.Generator().manual_seed(7), args.device)
    out_gluon = model(x)
    with gluon_ops.pytorch_ops():
        out_torch = model(x)
    diff = (out_gluon - out_torch).abs().max().item()
    print(f"  Gluon vs PyTorch logits, max abs difference: {diff:.2e}")
    assert diff < 1e-3, "Gluon kernels disagree with PyTorch"


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    train_data, val_data, chars = load_corpus()
    vocab = len(chars)
    print(f"corpus: README_en.md, {len(train_data):,} train / {len(val_data):,} val chars, vocab {vocab}")
    print(f"device: {args.device}, {args.steps} steps x batch {args.batch_size} x context {BLOCK_SIZE}")
    use_gluon = gluon_ops.HAS_GPU and args.device == "cuda"
    if not use_gluon:
        print("No NVIDIA GPU in use: Gluon kernels skipped, PyTorch ops used instead.")

    all_builders = {
        "gpt2": lambda: TinyGPT(GPTConfig(vocab, block_size=BLOCK_SIZE)),
        "gpt-oss": lambda: TinyGPTOSS(GPTOSSConfig(vocab, block_size=BLOCK_SIZE)),
        "deepseek": lambda: TinyDeepSeekFlash(DeepSeekFlashConfig(vocab, block_size=BLOCK_SIZE)),
        "mamba3": lambda: TinyMamba3(Mamba3Config(vocab, block_size=BLOCK_SIZE)),
        "alphasharpe": lambda: TinyAlphaSharpe(AlphaSharpeConfig(vocab, block_size=BLOCK_SIZE)),
    }
    builders = [all_builders[name] for name in args.models]
    names, results, samples = [], [], []
    for build in builders:
        torch.manual_seed(args.seed)
        model = build().to(args.device)
        names.append(model.name)
        print(f"\n== {model.name} ==")
        tok_per_s = train(model, train_data, args)
        model.eval()
        if use_gluon:
            check_gluon(model, val_data, args)

        train_loss, _ = evaluate(model, train_data, args)
        val_loss, val_acc = evaluate(model, val_data, args)
        one = torch.zeros(1, BLOCK_SIZE, dtype=torch.long, device=args.device)
        batch = torch.zeros(args.batch_size, BLOCK_SIZE, dtype=torch.long, device=args.device)
        prompt = torch.tensor([[chars.index(c) for c in "The model "]], device=args.device)
        n_gen = 100
        total, active = model.param_counts()
        results.append({
            "parameters (total)": (total, None),
            "parameters used per token": (active, "low"),
            "training-set loss (nats/char)": (train_loss, None),
            "validation loss (nats/char)": (val_loss, "low"),
            "validation perplexity": (math.exp(val_loss), "low"),
            "validation accuracy (next char, %)": (100 * val_acc, "high"),
            "training speed (tokens/s)": (tok_per_s, "high"),
            "forward latency, 1 x 64 (ms)": (1000 * time_it(lambda: model(one), args.device, 30), "low"),
            f"forward throughput, {args.batch_size} x 64 (tokens/s)": (
                batch.numel() / time_it(lambda: model(batch), args.device, 10), "high"),
            "generation speed (tokens/s)": (
                n_gen / time_it(lambda: generate(model, prompt, n_gen), args.device, 1), "high"),
            "KV cache / state at 64 tokens (floats)": (model.kv_cache_floats(BLOCK_SIZE), "low"),
            "KV cache / state at 1M tokens (floats)": (model.kv_cache_floats(2**20), "low"),
        })
        torch.manual_seed(args.seed)
        samples.append((model.name, "".join(chars[i] for i in generate(model, prompt, 200)[0].tolist())))

    # Results table; * marks the best value in each row
    width, col = max(len(k) for k in results[0]) + 2, 26
    rule_line = "=" * (width + col * len(names))
    print("\n" + rule_line)
    print(f"{'':{width}}" + "".join(f"{n:>{col}}" for n in names))
    for key in results[0]:
        values = [r[key][0] for r in results]
        rule = results[0][key][1]
        best = (min if rule == "low" else max)(values) if rule else None
        cells = []
        for v in values:
            text = f"{v:,.0f}" if v >= 100 else f"{v:.3f}"
            mark = " *" if rule and v == best and values.count(best) == 1 else "  "
            cells.append(f"{text + mark:>{col}}")
        print(f"{key:{width}}" + "".join(cells))
    print(rule_line)
    print("* = best. Validation loss is the quality measure; lower means better next-character prediction.")
    print("Speeds come from small PyTorch models where the DeepSeek attention is computed densely with")
    print("masks, so they show overhead, not the gains of a real sparse-attention kernel. Generation here")
    print("recomputes the 64-token context for every token; bench_long_context.py measures cached decoding.")

    for name, text in samples:
        print(f"\n--- {name} sample ---\n{text}")


if __name__ == "__main__":
    main()
