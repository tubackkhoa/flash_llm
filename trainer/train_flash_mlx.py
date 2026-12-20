"""
Train MiniMind-Flash with MLX on Apple silicon: the same model, data, schedule and checkpoint
format as trainer/train_flash.py (PyTorch), so every other script (eval_llm.py, judge_vi.py,
model_flash_mlx.load_flash_mlx) reads the result unchanged.

    python trainer/train_flash_mlx.py --mode pretrain --minutes 60
    python trainer/train_flash_mlx.py --mode sft --minutes 20 --init out/flash_pretrain_small.pth

--optim muon trains the 2-D hidden matrices with Muon (orthogonalised momentum) and the
embedding, norms and biases with AdamW.
"""

import argparse
import math
import os
import sys
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import torch
from mlx.utils import tree_flatten, tree_map

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "trainer"))
from model.model_flash import FlashConfig, MiniMindFlash  # noqa: E402
from model.model_flash_mlx import FlashMLX, load_flash_mlx  # noqa: E402
from train_flash import PRESETS, PretrainData, SFTData, lr_at  # noqa: E402


def build(args, tok):
    """MLX model initialised exactly like the PyTorch one (or from a checkpoint) + its config."""
    if args.init:
        ck = torch.load(args.init, map_location="cpu")
        cfg, sd = dict(ck["config"]), ck["model"]
    else:
        torch.manual_seed(args.seed)
        preset = dict(PRESETS[args.preset])
        preset.update({k: v for k, v in (("layer_pattern", args.pattern), ("hidden_size", args.hidden),
                                         ("intermediate_size", args.intermediate)) if v})
        fc = FlashConfig(**preset, vocab_size=len(tok), bos_token_id=tok.bos_token_id,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        cfg, sd = fc.to_dict(), MiniMindFlash(fc).state_dict()
    cfg["mtp_weight"] = args.mtp_weight
    model = FlashMLX(cfg)
    model.load_weights([(k, mx.array(v.float().numpy())) for k, v in sd.items() if k != "lm_head.weight"])
    mx.eval(model.parameters())
    return model, cfg


def loss_fn(model, x, y, mtp_weight):
    h, _ = model(x, 0, [None] * len(model.layers))

    def ce(logits, t):
        m = t != -100
        l = nn.losses.cross_entropy(logits.astype(mx.float32), mx.where(m, t, 0))
        return (l * m).sum() / mx.maximum(m.sum(), 1)

    main = ce(model.logits(h[:, :-1]), y[:, 1:])
    if model.mtp is None or mtp_weight <= 0:
        return main, main
    m = model.mtp(h[:, :-2], model.embed_tokens(x[:, 1:-1]))
    return main + mtp_weight * ce(model.lm_head(m), y[:, 2:]), main


def make_optimizer(args, model, lr):
    no_decay = lambda path, p: p.ndim < 2
    adamw = optim.AdamW(learning_rate=lr, betas=[0.9, 0.95], eps=1e-8, weight_decay=args.weight_decay)
    plain = optim.AdamW(learning_rate=lr, betas=[0.9, 0.95], eps=1e-8, weight_decay=0.0)
    if args.optim == "adamw":
        return optim.MultiOptimizer([plain, adamw], [no_decay]), [plain, adamw], [1.0, 1.0]
    # Muon for the hidden matrices; the embedding (also the output layer) and 1-D params stay on AdamW
    # no weight decay here: mlx's Muon adds it to the gradient before orthogonalising, where it swamps the signal
    muon = optim.Muon(learning_rate=lr * args.muon_lr_mult, momentum=0.95, weight_decay=0.0)
    hidden = lambda path, p: p.ndim == 2 and "embed_tokens" not in path
    return (optim.MultiOptimizer([muon, plain, adamw], [hidden, no_decay]), [muon, plain, adamw],
            [args.muon_lr_mult, 1.0, 1.0])


def save(model, cfg, path, step, tokens, val_loss):
    sd = {k: torch.from_numpy(np.array(v.astype(mx.float32))).half() for k, v in tree_flatten(model.parameters())}
    sd["lm_head.weight"] = sd["embed_tokens.weight"]  # tied, as in the PyTorch state dict
    torch.save({"config": cfg, "model": sd, "step": step, "tokens": tokens, "val_loss": val_loss, "arch": "flash"},
               path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--preset", choices=list(PRESETS), default="small")
    ap.add_argument("--pattern", default=None, help="override the preset's layer pattern, e.g. MAMAMAMA")
    ap.add_argument("--hidden", type=int, default=None, help="override the preset's hidden size")
    ap.add_argument("--intermediate", type=int, default=None, help="override the preset's MLP size")
    ap.add_argument("--minutes", type=float, default=60, help="wall-clock training budget")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--optim", choices=["adamw", "muon"], default="adamw")
    ap.add_argument("--lr", type=float, default=None, help="peak AdamW LR (default 2e-3 pretrain, 5e-4 sft)")
    ap.add_argument("--muon_lr_mult", type=float, default=10.0, help="Muon LR = this x the AdamW LR")
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--mtp_weight", type=float, default=None, help="default 0 in pretraining, 0.3 in sft")
    ap.add_argument("--init", default=None)
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "dataset", "vi"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "model_vi"))
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "out"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--save_minutes", type=float, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    lr_peak = args.lr or (2e-3 if args.mode == "pretrain" else 5e-4)
    if args.mtp_weight is None:
        args.mtp_weight = 0.0 if args.mode == "pretrain" else 0.3
    name = args.name or f"flash_{args.mode}_{args.preset}_mlx"
    path = os.path.join(args.out_dir, f"{name}.pth")
    mx.random.seed(args.seed)

    model, cfg = build(args, tok)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters())) / 1e6
    print(f"flash {cfg['layer_pattern']} d={cfg['hidden_size']}: {n_params:.1f}M params (MLX, float32), mode {args.mode}, "
          f"budget {args.minutes} min, {args.optim} peak lr {lr_peak}, mtp_weight {args.mtp_weight}", flush=True)
    data = (PretrainData(os.path.join(args.data_dir, "pretrain.bin"), args.seq_len) if args.mode == "pretrain"
            else SFTData(args.data_dir))
    if args.mode == "pretrain":  # --seed also picks the training windows (a new seed = mostly unseen text)
        data.rng = np.random.default_rng(args.seed)
    opt, parts, mults = make_optimizer(args, model, lr_peak)

    state = [model.state, opt.state, mx.random.state]
    grad_fn = nn.value_and_grad(model, loss_fn)

    @partial(mx.compile, inputs=state, outputs=state)
    def step_fn(x, y, lr):
        for o, m in zip(parts, mults):
            o.learning_rate = lr * m
        (loss, ce), grads = grad_fn(model, x, y, args.mtp_weight)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return ce

    eval_fn = mx.compile(lambda x, y: loss_fn(model, x, y, 0.0)[1], inputs=model.state)

    def evaluate(n=20):
        ls = [eval_fn(mx.array(x.numpy()), mx.array(y.numpy())) for x, y in data.val_batches(args.batch_size, n)]
        return sum(l.item() for l in ls) / max(len(ls), 1)

    budget = args.minutes * 60
    start = last_save = time.time()
    step = tokens = 0
    val_loss = None
    pending = []
    while True:
        elapsed = time.time() - start
        if elapsed >= budget:
            break
        x, y = data.batch(args.batch_size)
        ce = step_fn(mx.array(x.numpy()), mx.array(y.numpy()), mx.array(lr_at(elapsed / budget, lr_peak)))
        mx.async_eval(ce)  # the next batch is prepared while this step runs
        pending.append(ce)
        step += 1
        tokens += x.numel()
        if step % 20 == 0:
            el = time.time() - start
            loss = sum(c.item() for c in pending) / len(pending)
            pending = []
            extra = f", {data.epochs:.2f} epochs" if args.mode == "sft" else ""
            print(f"step {step} | loss {loss:.3f} | lr {lr_at(el / budget, lr_peak):.2e} | {tokens / 1e6:.1f}M tok, "
                  f"{tokens / el:.0f} tok/s{extra} | {el / 60:.1f}/{args.minutes:.0f} min", flush=True)
        if step % args.eval_every == 0:
            val_loss = evaluate()
            print(f"== step {step}: val loss {val_loss:.3f}", flush=True)
        if time.time() - last_save > args.save_minutes * 60:
            save(model, cfg, path, step, tokens, val_loss)
            last_save = time.time()

    val_loss = evaluate(40)
    print(f"== done: {step} steps, {tokens / 1e6:.1f}M tokens in {(time.time() - start) / 60:.1f} min, "
          f"final val loss {val_loss:.3f}", flush=True)
    save(model, cfg, path, step, tokens, val_loss)
    print(f"final checkpoint -> {path}")
    m = load_flash_mlx(path, dtype="float16")
    prompt = ("Hà Nội là" if args.mode == "pretrain" else
              tok.apply_chat_template([{"role": "user", "content": "Chào bạn, bạn là ai?"}], tokenize=False,
                                      add_generation_prompt=True))
    ids = tok(prompt).input_ids
    out = m.generate(ids, max_new_tokens=60, temperature=0.7, top_p=0.9, eos_token_id=tok.eos_token_id,
                     repetition_penalty=1.1)
    out = out.tolist() if hasattr(out, "tolist") else out
    print("sample:", repr(tok.decode(list(out)[len(ids):], skip_special_tokens=True).replace("\n", " ")))


if __name__ == "__main__":
    main()
