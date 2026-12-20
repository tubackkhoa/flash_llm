"""
Generation speed of MiniMind-Flash on MLX (model/model_flash_mlx.py) against the PyTorch
versions of MiniMind-Flash and MiniMind (best PyTorch device for each: MPS fp16 and CPU int8).
Same prompts as bench_speed.py (held-out Vietnamese text), 200 new tokens, sampling with
temperature 0.8 / top-p 0.9, end to end (prompt processing included), median of 3 runs.

    python bench_mlx.py --flash out/flash_sft_small.pth --minimind out/minimind_sft_small.pth
"""

import argparse
import statistics
import time
import warnings

import numpy as np
import torch

from bench_speed import load_minimind
from model.model_flash import load_flash, quantize_int8
from model.model_flash_mlx import load_flash_mlx

warnings.filterwarnings("ignore")
KW = dict(eos_token_id=None, do_sample=True, temperature=0.8, top_p=0.9)


def timed(fn, runs=3):
    fn()  # warm-up (and MLX graph compilation)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        n = fn()
        times.append(n / (time.perf_counter() - t))
    return statistics.median(times)


def torch_rate(model, prompt, new, device, **kw):
    ids = torch.from_numpy(prompt)[None].to(device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)

    def go():
        out = model.generate(ids, max_new_tokens=new, **KW, **kw)
        sync()
        return out.shape[1] - ids.shape[1]
    return timed(go)


def mlx_rate(model, prompt, new, speculative):
    def go():
        return len(model.generate(prompt, max_new_tokens=new, speculative=speculative, **KW)) - len(prompt)
    rate = timed(go)
    return rate, model.last_stats.get("draft_acceptance")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flash", default="out/flash_sft_small.pth")
    ap.add_argument("--minimind", default="out/minimind_sft_small.pth")
    ap.add_argument("--data", default="dataset/vi/pretrain.bin")
    ap.add_argument("--contexts", type=int, nargs="+", default=[64, 1536])
    ap.add_argument("--new_tokens", type=int, default=200)
    ap.add_argument("--skip_torch", action="store_true", help="only the MLX rows")
    args = ap.parse_args()

    stream = np.memmap(args.data, dtype=np.uint16, mode="r")
    mlx_models = {name: load_flash_mlx(args.flash, **kw) for name, kw in
                  [("fp32", dict(dtype="float32")), ("fp16", dict(dtype="float16")),
                   ("int8", dict(dtype="float16", bits=8)), ("int4", dict(dtype="float16", bits=4))]}
    for ctx in args.contexts:
        prompt = stream[-ctx - 1000: -1000].astype(np.int64)
        print(f"\ncontext {ctx} tokens, {args.new_tokens} new tokens (tok/s, end to end)")
        if not args.skip_torch:
            torch.manual_seed(0)
            rows = [("PyTorch MiniMind  MPS fp16", load_minimind(args.minimind).to("mps").half(), "mps", {}),
                    ("PyTorch MiniMind  CPU int8", quantize_int8(load_minimind(args.minimind)), "cpu", {}),
                    ("PyTorch Flash+MTP MPS fp16", load_flash(args.flash, device="mps").half(), "mps",
                     dict(speculative=True)),
                    ("PyTorch Flash+MTP CPU int8", load_flash(args.flash, int8=True), "cpu", dict(speculative=True))]
            for name, model, dev, kw in rows:
                print(f"  {name:28s} {torch_rate(model, prompt, args.new_tokens, dev, **kw):7.1f}", flush=True)
        for name, model in mlx_models.items():
            for spec in (False, True):
                rate, acc = mlx_rate(model, prompt, args.new_tokens, spec)
                label = f"MLX Flash{'+MTP' if spec else '    '}  {name}"
                extra = f"   (draft acceptance {acc:.0%})" if spec else ""
                print(f"  {label:28s} {rate:7.1f}{extra}", flush=True)


if __name__ == "__main__":
    main()
