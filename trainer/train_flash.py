"""
Train MiniMind-Flash (model/model_flash.py) on the Vietnamese data from scripts/prepare_vi_data.py,
with a wall-clock budget: the learning-rate schedule follows elapsed time, so a run given
--minutes 60 warms up, decays and finishes on time whatever the hardware.

    # pretraining (packed token stream), then chat fine-tuning (packed conversations)
    python trainer/train_flash.py --mode pretrain --minutes 60
    python trainer/train_flash.py --mode sft --minutes 25 --init out/flash_pretrain_small.pth

--arch minimind trains the original MiniMind Transformer on the same data, for comparisons.
Runs on CUDA, Apple MPS or CPU (picked automatically).
"""

import argparse
import json
import math
import os
import sys
import time
import warnings

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from model.model_flash import FlashConfig, MiniMindFlash  # noqa: E402

warnings.filterwarnings("ignore")

PRESETS = {
    # ~32M params with an 8k vocabulary: for a 1-2 hour run on a laptop
    "small": dict(hidden_size=512, intermediate_size=1344, layer_pattern="MMMAMMMA", num_heads=8),
    # ~68M params: for a GPU, or many hours on a laptop
    "base": dict(hidden_size=768, intermediate_size=2048, layer_pattern="MMMAMMMA", num_heads=8),
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class PretrainData:
    """Random windows from one long token stream; the last `val_tokens` are held out."""

    def __init__(self, path, seq_len, val_tokens=2_000_000):
        self.tok = np.memmap(path, dtype=np.uint16, mode="r")
        self.T = seq_len
        self.split = len(self.tok) - val_tokens
        self.rng = np.random.default_rng(0)

    def batch(self, B):
        starts = self.rng.integers(0, self.split - self.T - 1, B)
        x = torch.from_numpy(np.stack([self.tok[s: s + self.T].astype(np.int64) for s in starts]))
        return x, x.clone()

    def val_batches(self, B, n):
        step = (len(self.tok) - self.split - self.T) // (B * n)
        for i in range(n):
            starts = [self.split + (i * B + j) * step for j in range(B)]
            x = torch.from_numpy(np.stack([self.tok[s: s + self.T].astype(np.int64) for s in starts]))
            yield x, x.clone()


class SFTData:
    """Packed conversation rows; labels only on assistant tokens. 1% of rows held out."""

    def __init__(self, folder):
        meta = json.load(open(os.path.join(folder, "sft_meta.json")))
        T, n = meta["seq_len"], meta["rows"]
        self.ids = np.fromfile(os.path.join(folder, "sft_ids.bin"), dtype=np.uint16).reshape(n, T)
        self.mask = np.fromfile(os.path.join(folder, "sft_mask.bin"), dtype=np.uint8).reshape(n, T)
        self.n_val = max(8, n // 100)
        self.order = np.random.default_rng(0).permutation(n - self.n_val)
        self.pos = 0
        self.epochs = 0.0

    def _rows(self, rows):
        x = torch.from_numpy(self.ids[rows].astype(np.int64))
        y = x.clone()
        y[torch.from_numpy(self.mask[rows] == 0)] = -100
        return x, y

    def batch(self, B):
        if self.pos + B > len(self.order):
            self.pos = 0
        rows = np.sort(self.order[self.pos: self.pos + B])
        self.pos += B
        self.epochs += B / len(self.order)
        return self._rows(rows)

    def val_batches(self, B, n):
        start = len(self.ids) - self.n_val
        for i in range(min(n, self.n_val // B)):
            yield self._rows(np.arange(start + i * B, start + (i + 1) * B))


# ---------------------------------------------------------------------------
# Model wrappers
# ---------------------------------------------------------------------------
def build(args, vocab_size, tok):
    ids = dict(vocab_size=vocab_size, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
               pad_token_id=tok.pad_token_id)
    if args.arch == "flash":
        preset = dict(PRESETS[args.preset])
        preset.update({k: v for k, v in (("layer_pattern", args.pattern), ("hidden_size", args.hidden),
                                         ("intermediate_size", args.intermediate)) if v})
        cfg = FlashConfig(**preset, mtp_weight=args.mtp_weight, **ids)
        return MiniMindFlash(cfg), cfg.to_dict()
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    p = PRESETS[args.preset]
    cfg = MiniMindConfig(hidden_size=p["hidden_size"], num_hidden_layers=len(p["layer_pattern"]),
                         intermediate_size=p["intermediate_size"], **ids)
    return MiniMindForCausalLM(cfg), {"minimind": cfg.to_dict()}


def loss_of(model, x, y):
    out = model(x, labels=y)
    if isinstance(model, MiniMindFlash):
        return out["loss"], out["ce"]
    return out.loss + out.aux_loss, out.loss


def lr_at(progress, peak, warmup=0.03, floor=0.1):
    if progress < warmup:
        return peak * progress / warmup
    p = (progress - warmup) / (1 - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


@torch.no_grad()
def evaluate(model, data, B, ctx, device, n=20):
    model.eval()
    losses = []
    for x, y in data.val_batches(B, n):
        with ctx():
            losses.append(loss_of(model, x.to(device), y.to(device))[1].item())
    model.train()
    return sum(losses) / max(len(losses), 1)


@torch.no_grad()
def sample(model, tok, mode, device):
    if not isinstance(model, MiniMindFlash):
        return ""
    model.eval()
    if mode == "pretrain":
        prompt = "Hà Nội là"
        ids = tok(prompt, return_tensors="pt").input_ids
    else:
        prompt = tok.apply_chat_template([{"role": "user", "content": "Chào bạn, bạn là ai?"}], tokenize=False,
                                         add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").input_ids
    out = model.generate(ids.to(device), max_new_tokens=60, temperature=0.7, top_p=0.9,
                         eos_token_id=tok.eos_token_id, repetition_penalty=1.1)
    model.train()
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).replace("\n", " ")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--arch", choices=["flash", "minimind"], default="flash")
    ap.add_argument("--preset", choices=list(PRESETS), default="small")
    ap.add_argument("--pattern", default=None, help="override the preset's layer pattern, e.g. MAMAMAMA")
    ap.add_argument("--hidden", type=int, default=None, help="override the preset's hidden size")
    ap.add_argument("--intermediate", type=int, default=None, help="override the preset's MLP size")
    ap.add_argument("--optim", choices=["adamw", "muon"], default="adamw",
                    help="muon: Muon for the 2-D hidden matrices, AdamW for the embedding and 1-D params")
    ap.add_argument("--muon_lr_mult", type=float, default=10.0, help="Muon LR = this x the AdamW LR")
    ap.add_argument("--minutes", type=float, default=60, help="wall-clock training budget")
    ap.add_argument("--max_steps", type=int, default=0, help="optional step limit (0 = time only)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation steps")
    ap.add_argument("--seq_len", type=int, default=1024, help="pretraining window (SFT uses the packed row length)")
    ap.add_argument("--lr", type=float, default=None, help="peak LR (default 2e-3 pretrain, 5e-4 sft)")
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--mtp_weight", type=float, default=None,
                    help="MTP loss weight (default 0 in pretraining to save time, 0.3 in sft; 0 skips MTP)")
    ap.add_argument("--init", default=None, help="checkpoint to start from (e.g. the pretrained model for sft)")
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "dataset", "vi"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "model_vi"))
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "out"))
    ap.add_argument("--name", default=None, help="output name (default {arch}_{mode}_{preset})")
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--save_minutes", type=float, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    lr_peak = args.lr or (2e-3 if args.mode == "pretrain" else 5e-4)
    if args.mtp_weight is None:
        args.mtp_weight = 0.0 if args.mode == "pretrain" else 0.3
    name = args.name or f"{args.arch}_{args.mode}_{args.preset}"
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    model, cfg_dict = build(args, len(tok), tok)
    if args.init:
        ck = torch.load(args.init, map_location="cpu")
        if args.arch == "flash":  # continue with the checkpoint's own shape
            model = MiniMindFlash(FlashConfig(**{**ck["config"], "mtp_weight": args.mtp_weight}))
            cfg_dict = model.config.to_dict()
        missing, unexpected = model.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=False)
        print(f"init from {args.init} (missing {len(missing)}, unexpected {len(unexpected)})")
    if isinstance(model, MiniMindFlash):
        model.config.mtp_weight = args.mtp_weight
        cfg_dict["mtp_weight"] = args.mtp_weight
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{args.arch} {model.config.layer_pattern if args.arch == 'flash' else args.preset} "
          f"d={cfg_dict.get('hidden_size', '')}: {n_params:.1f}M params on {device} ({args.dtype}), mode {args.mode}, "
          f"budget {args.minutes} min, peak lr {lr_peak}, mtp_weight {args.mtp_weight}")

    data = (PretrainData(os.path.join(args.data_dir, "pretrain.bin"), args.seq_len) if args.mode == "pretrain"
            else SFTData(args.data_dir))

    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    hidden = [p for n, p in params if args.optim == "muon" and p.dim() == 2 and "embed_tokens" not in n
              and "lm_head" not in n]
    taken = {id(p) for p in hidden}
    decay = [p for n, p in params if p.dim() >= 2 and id(p) not in taken]
    no_decay = [p for n, p in params if p.dim() < 2]
    opts = [(torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                {"params": no_decay, "weight_decay": 0.0}], lr=lr_peak, betas=(0.9, 0.95), eps=1e-8,
                               fused=device == "cuda"), 1.0)]
    if hidden:  # as in train_flash_mlx.py: no weight decay on the Muon matrices
        opts.append((torch.optim.Muon(hidden, lr=lr_peak * args.muon_lr_mult, momentum=0.95, weight_decay=0.0),
                     args.muon_lr_mult))
    dtype = getattr(torch, args.dtype)
    use_amp = device != "cpu" and args.dtype != "float32"
    ctx = (lambda: torch.autocast(device, dtype=dtype)) if use_amp else (lambda: torch.autocast(device, enabled=False))
    scaler = torch.amp.GradScaler(device, enabled=use_amp and args.dtype == "float16")

    def save(final=False):
        path = os.path.join(args.out_dir, f"{name}.pth")
        sd = {k: v.detach().half().cpu() for k, v in model.state_dict().items()}
        torch.save({"config": cfg_dict, "model": sd, "step": step, "tokens": tokens,
                    "val_loss": val_loss, "arch": args.arch}, path + ".tmp")
        os.replace(path + ".tmp", path)
        print(f"{'final ' if final else ''}checkpoint -> {path}", flush=True)

    budget = args.minutes * 60
    start = last_save = time.time()
    step = tokens = 0
    val_loss = None
    log_loss = log_n = 0
    while True:
        elapsed = time.time() - start
        progress = max(elapsed / budget, step / args.max_steps if args.max_steps else 0)
        if progress >= 1:
            break
        lr = lr_at(progress, lr_peak)
        for o, mult in opts:
            for g in o.param_groups:
                g["lr"] = lr * mult
        for _ in range(args.accum):
            x, y = data.batch(args.batch_size)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with ctx():
                loss, ce = loss_of(model, x, y)
            scaler.scale(loss / args.accum).backward()
            tokens += x.numel()
            log_loss += ce.item()
            log_n += 1
        for o, _ in opts:
            scaler.unscale_(o)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o, _ in opts:
            scaler.step(o)
            o.zero_grad(set_to_none=True)
        scaler.update()
        step += 1

        if step % 20 == 0:
            el = time.time() - start
            extra = f", {data.epochs:.2f} epochs" if args.mode == "sft" else ""
            print(f"step {step} | loss {log_loss / log_n:.3f} | lr {lr:.2e} | {tokens / 1e6:.1f}M tok, "
                  f"{tokens / el:.0f} tok/s{extra} | {el / 60:.1f}/{args.minutes:.0f} min", flush=True)
            log_loss = log_n = 0
        if step % args.eval_every == 0:
            val_loss = evaluate(model, data, args.batch_size, ctx, device)
            print(f"== step {step}: val loss {val_loss:.3f} | sample: {sample(model, tok, args.mode, device)!r}",
                  flush=True)
        if time.time() - last_save > args.save_minutes * 60:
            save()
            last_save = time.time()

    val_loss = evaluate(model, data, args.batch_size, ctx, device, n=40)
    print(f"== done: {step} steps, {tokens / 1e6:.1f}M tokens in {(time.time() - start) / 60:.1f} min, "
          f"final val loss {val_loss:.3f}", flush=True)
    print(f"sample: {sample(model, tok, args.mode, device)!r}")
    save(final=True)


if __name__ == "__main__":
    main()
