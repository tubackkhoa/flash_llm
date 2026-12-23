"""Train the causal CNN/U-Net language-model experiment on the Vietnamese data.

    python trainer/train_conv_unet_mlx.py --mode pretrain --minutes 30
    python trainer/train_conv_unet_mlx.py --mode sft --init out/conv_unet_pretrain.safetensors --minutes 15

The model class is model/model_conv_unet_mlx.py. This trainer reuses the packed
PretrainData/SFTData streams and the wall-clock LR schedule from train_flash.py.
"""

import argparse
import json
import os
import sys
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "trainer"))

from model.model_conv_unet_mlx import ConvUNetConfig, ConvUNetLM, load_conv_unet, parameter_count
from train_flash import PretrainData, SFTData, lr_at


def build(args, tok):
    if args.init:
        model = load_conv_unet(args.init)
        if model.vocab_size != len(tok):
            raise ValueError(f"checkpoint vocab {model.vocab_size} != tokenizer vocab {len(tok)}")
        return model, model.cfg
    channels = tuple(int(x) for x in args.channels.split(","))
    cfg = ConvUNetConfig(
        vocab_size=len(tok),
        d_model=args.d_model,
        channels=channels,
        bottleneck=args.bottleneck,
        max_position=args.max_position,
        rms_norm_eps=args.rms_norm_eps,
    )
    model = ConvUNetLM(cfg)
    mx.eval(model.parameters())
    return model, cfg


def loss_fn(model, x, y):
    """x: (B,T), y: (B,T); logits at t use x[0..t] and predict y[t+1]."""
    logits = model(x[:, :-1])
    target = y[:, 1:]
    mask = target != -100
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), mx.where(mask, target, 0))
    return (ce * mask).sum() / mx.maximum(mask.sum(), 1)


def save(model, cfg, path, step, tokens):
    params = dict(tree_flatten(model.parameters()))
    tmp = path + ".tmp.safetensors"
    mx.save_safetensors(tmp, params, metadata={"config": json.dumps(cfg.to_dict())})
    os.replace(tmp, path)


def evaluate(model, data, batch_size, n=20):
    vals = []
    for x, y in data.val_batches(batch_size, n):
        vals.append(float(loss_fn(model, mx.array(x.numpy()), mx.array(y.numpy())).item()))
    return sum(vals) / max(len(vals), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=512, help="pretraining window")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--init", default=None, help="safetensors checkpoint from a previous run")
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "dataset", "vi"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "model_vi"))
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "out"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--save_minutes", type=float, default=10)
    ap.add_argument("--d_model", type=int, default=224)
    ap.add_argument("--channels", default="224,320,416,544")
    ap.add_argument("--bottleneck", type=int, default=832)
    ap.add_argument("--max_position", type=int, default=2048)
    ap.add_argument("--rms_norm_eps", type=float, default=1e-6)
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    lr_peak = args.lr or (1e-3 if args.mode == "pretrain" else 3e-4)
    name = args.name or f"conv_unet_{args.mode}"
    path = os.path.join(args.out_dir, f"{name}.safetensors")
    mx.random.seed(args.seed)
    model, cfg = build(args, tok)
    total, core = parameter_count(model)
    print(
        f"conv-unet {cfg.channels} + bottleneck {cfg.bottleneck}: "
        f"{total / 1e6:.2f}M params ({core / 1e6:.2f}M core), mode {args.mode}, "
        f"budget {args.minutes} min, peak lr {lr_peak}",
        flush=True,
    )
    data = (
        PretrainData(os.path.join(args.data_dir, "pretrain.bin"), args.seq_len)
        if args.mode == "pretrain"
        else SFTData(args.data_dir)
    )
    if args.mode == "pretrain":
        data.rng = np.random.default_rng(args.seed)

    opt = optim.AdamW(learning_rate=lr_peak, betas=[0.9, 0.95], eps=1e-8, weight_decay=args.weight_decay)
    state = [model.state, opt.state, mx.random.state]
    grad_fn = nn.value_and_grad(model, loss_fn)

    def raw_step(x, y, lr):
        opt.learning_rate = lr
        loss, grads = grad_fn(model, x, y)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss

    step_fn = raw_step if args.no_compile else mx.compile(raw_step, inputs=state, outputs=state)
    budget = args.minutes * 60
    start = last_save = time.time()
    step = tokens = 0
    pending = []
    last_loss = None
    os.makedirs(args.out_dir, exist_ok=True)

    while True:
        elapsed = time.time() - start
        if elapsed >= budget or (args.max_steps and step >= args.max_steps):
            break
        x, y = data.batch(args.batch_size)
        loss = step_fn(
            mx.array(x.numpy()),
            mx.array(y.numpy()),
            mx.array(lr_at(min(elapsed / budget, 1.0), lr_peak)),
        )
        mx.async_eval(loss)
        pending.append(loss)
        step += 1
        tokens += x.numel()
        if step % 20 == 0:
            el = time.time() - start
            last_loss = sum(float(c.item()) for c in pending) / len(pending)
            pending = []
            extra = f", {data.epochs:.2f} epochs" if args.mode == "sft" else ""
            print(
                f"step {step} | loss {last_loss:.3f} | {tokens / 1e6:.2f}M tok, "
                f"{tokens / el:.0f} tok/s{extra} | {el / 60:.1f}/{args.minutes:.0f} min",
                flush=True,
            )
        if step % args.eval_every == 0:
            print(f"== step {step}: val loss {evaluate(model, data, args.batch_size):.3f}", flush=True)
        if time.time() - last_save > args.save_minutes * 60:
            save(model, cfg, path, step, tokens)
            last_save = time.time()

    if pending:
        last_loss = sum(float(c.item()) for c in pending) / len(pending)
    val_loss = evaluate(model, data, args.batch_size, 10)
    save(model, cfg, path, step, tokens)
    print(
        f"== done: {step} steps, {tokens / 1e6:.2f}M tokens, "
        f"train loss {last_loss if last_loss is not None else float('nan'):.3f}, val loss {val_loss:.3f}",
        flush=True,
    )
    print(f"checkpoint -> {path}", flush=True)

    # One short streaming-generation smoke test.
    prompt = (
        "Hà Nội là"
        if args.mode == "pretrain"
        else tok.apply_chat_template(
            [{"role": "user", "content": "Chào bạn, bạn là ai?"}],
            tokenize=False,
            add_generation_prompt=True,
        )
    )
    ids = tok(prompt, add_special_tokens=False).input_ids
    out = model.generate(
        ids[: min(len(ids), model.max_position - 32)],
        max_new_tokens=min(32, model.max_position - min(len(ids), model.max_position - 32)),
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.1,
        eos_token_id=tok.eos_token_id,
    )
    print("sample:", repr(tok.decode(out[len(ids):], skip_special_tokens=True).replace("\n", " ")), flush=True)


if __name__ == "__main__":
    main()
