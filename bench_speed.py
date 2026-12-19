"""
Generation speed of trained checkpoints from trainer/train_flash.py: MiniMind-Flash vs the
original MiniMind Transformer, on CPU (fp32 and int8) and Apple MPS, with a short prompt and
with a long one (as in a long chat). Prints new tokens per second, end to end (prompt
processing included), and MiniMind-Flash's speculative-decoding acceptance.

    python bench_speed.py --flash out/flash_sft_small.pth --minimind out/minimind_sft_small.pth
"""

import argparse
import time
import warnings

import numpy as np
import torch

from model.model_flash import load_flash, quantize_int8

warnings.filterwarnings("ignore")


def load_minimind(path):
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    ck = torch.load(path, map_location="cpu")
    cfg = {k: v for k, v in ck["config"]["minimind"].items() if not k.startswith("_")}
    model = MiniMindForCausalLM(MiniMindConfig(**cfg))
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=False)
    return model.eval()


def run(model, prompt, new_tokens, device, **kw):
    ids = prompt.to(device)
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    model.generate(ids[:, :32], max_new_tokens=8, eos_token_id=None, do_sample=True, **kw)  # warm-up
    sync()
    t = time.perf_counter()
    out = model.generate(ids, max_new_tokens=new_tokens, eos_token_id=None, do_sample=True, temperature=0.8,
                         top_p=0.9, **kw)
    sync()
    return (out.shape[1] - ids.shape[1]) / (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flash", default="out/flash_sft_small.pth")
    ap.add_argument("--minimind", default="out/minimind_sft_small.pth")
    ap.add_argument("--data", default="dataset/vi/pretrain.bin", help="token stream to take prompts from")
    ap.add_argument("--contexts", type=int, nargs="+", default=[64, 1536])
    ap.add_argument("--new_tokens", type=int, default=200)
    ap.add_argument("--devices", nargs="+", default=["cpu", "cpu-int8", "mps"])
    args = ap.parse_args()

    stream = np.memmap(args.data, dtype=np.uint16, mode="r")
    rows = []
    for ctx in args.contexts:
        prompt = torch.from_numpy(stream[-ctx - 1000: -1000].astype(np.int64))[None]  # held-out tail
        for dev in args.devices:
            d = "mps" if dev == "mps" else "cpu"
            torch.manual_seed(0)
            mm = load_minimind(args.minimind)
            mm = (quantize_int8(mm) if dev == "cpu-int8" else mm.to(d))
            r_mm = run(mm, prompt, args.new_tokens, d)
            fl = load_flash(args.flash, device=d, int8=dev == "cpu-int8")
            r_fl = run(fl, prompt, args.new_tokens, d, speculative=False)
            r_sp = run(fl, prompt, args.new_tokens, d, speculative=True)
            acc = fl.last_stats.get("draft_acceptance")
            rows.append((ctx, dev, r_mm, r_fl, r_sp, acc))
            print(f"context {ctx:5d} | {dev:8s} | MiniMind {r_mm:6.1f} tok/s | Flash {r_fl:6.1f} tok/s "
                  f"({r_fl / r_mm:.2f}x) | Flash+MTP speculative {r_sp:6.1f} tok/s ({r_sp / r_mm:.2f}x, "
                  f"acceptance {'n/a, speculation off here' if acc is None else f'{acc:.0%}'})", flush=True)


if __name__ == "__main__":
    main()
