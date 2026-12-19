"""
Compare trained checkpoints on Vietnamese (MiniMind-Flash vs MiniMind, or any two from
trainer/train_flash.py):

  1. Vietnamese text: perplexity and next-token accuracy on held-out web text (the tail of
     dataset/vi/pretrain.bin, which the trainer never samples).
  2. Chat replies: loss and next-token accuracy on the assistant tokens of held-out
     conversations (the last 1% of the packed SFT rows, also never trained on).
  3. Answers to the same Vietnamese prompts, side by side (greedy decoding).

Both models use the same tokenizer, so per-token numbers are directly comparable.

    python eval_vi.py out/flash_sft_small.pth out/minimind_sft_small.pth
"""

import argparse
import json
import math
import os
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model.model_flash import FlashConfig, MiniMindFlash

warnings.filterwarnings("ignore")

PROMPTS = [
    "Bạn là ai?",
    "Tại sao bầu trời có màu xanh?",
    "Hãy viết một hàm Python tính dãy Fibonacci",
    "Giải thích quá trình cơ bản của quang hợp",
    "Nếu ngày mai trời mưa, tôi nên chuẩn bị gì khi ra ngoài?",
    "So sánh ưu và nhược điểm của mèo và chó khi nuôi làm thú cưng",
    "Hôm nay mình buồn quá, bạn nói chuyện với mình nhé.",
    "Gợi ý một số món ăn nổi tiếng của Việt Nam",
]


def load(path, device):
    ck = torch.load(path, map_location="cpu")
    if ck.get("arch", "flash") == "flash":
        model = MiniMindFlash(FlashConfig(**ck["config"]))
    else:
        from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
        cfg = {k: v for k, v in ck["config"]["minimind"].items() if not k.startswith("_")}
        model = MiniMindForCausalLM(MiniMindConfig(**cfg))
    model.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=False)
    return model.to(device).eval(), ck


def logits_of(model, x):
    out = model(x)
    return out["logits"] if isinstance(model, MiniMindFlash) else out.logits


@torch.no_grad()
def score(model, batches, device):
    """Mean cross-entropy and top-1 accuracy over target positions (label != -100)."""
    nll = correct = count = 0
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        lg = logits_of(model, x)[:, :-1].float()
        tgt = y[:, 1:]
        keep = tgt != -100
        nll += F.cross_entropy(lg[keep], tgt[keep], reduction="sum").item()
        correct += (lg.argmax(-1)[keep] == tgt[keep]).sum().item()
        count += keep.sum().item()
    return nll / count, correct / count


def text_batches(path, n=64, T=512, B=8, held_out=2_000_000):
    tok = np.memmap(path, dtype=np.uint16, mode="r")
    start = len(tok) - held_out
    step = (held_out - T) // n
    rows = [tok[start + i * step: start + i * step + T].astype(np.int64) for i in range(n)]
    for i in range(0, n, B):
        x = torch.from_numpy(np.stack(rows[i: i + B]))
        yield x, x.clone()


def chat_batches(folder, B=8, max_rows=200):
    meta = json.load(open(os.path.join(folder, "sft_meta.json")))
    T, n = meta["seq_len"], meta["rows"]
    ids = np.fromfile(os.path.join(folder, "sft_ids.bin"), dtype=np.uint16).reshape(n, T)
    mask = np.fromfile(os.path.join(folder, "sft_mask.bin"), dtype=np.uint8).reshape(n, T)
    n_val = max(8, n // 100)  # same held-out rows as trainer/train_flash.py
    rows = np.arange(n - n_val, n)[:max_rows]
    for i in range(0, len(rows), B):
        r = rows[i: i + B]
        x = torch.from_numpy(ids[r].astype(np.int64))
        y = x.clone()
        y[torch.from_numpy(mask[r] == 0)] = -100
        yield x, y


@torch.no_grad()
def answer(model, tok, prompt, device, max_new_tokens):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    kw = dict(max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=tok.eos_token_id, repetition_penalty=1.1)
    if not isinstance(model, MiniMindFlash):
        kw.update(attention_mask=torch.ones_like(ids), top_p=1.0, temperature=1.0)
    out = model.generate(ids, **kw)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--tokenizer", default="model_vi")
    ap.add_argument("--data_dir", default="dataset/vi")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--max_new_tokens", type=int, default=120)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    names, models, rows = [], [], []
    for path in args.checkpoints:
        model, ck = load(path, args.device)
        name = os.path.basename(path).replace(".pth", "")
        n_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("mtp.")) / 1e6
        t_loss, t_acc = score(model, text_batches(os.path.join(args.data_dir, "pretrain.bin")), args.device)
        c_loss, c_acc = score(model, chat_batches(args.data_dir), args.device)
        rows.append((name, n_params, ck.get("tokens", 0) / 1e6, t_loss, t_acc, c_loss, c_acc))
        names.append(name)
        models.append(model)

    print(f"\n{'checkpoint':28s} {'params':>8s} {'trained':>9s} | {'text ppl':>9s} {'text acc':>9s} | "
          f"{'chat loss':>9s} {'chat ppl':>9s} {'chat acc':>9s}")
    for name, p, t, tl, ta, cl, ca in rows:
        print(f"{name:28s} {p:7.1f}M {t:7.1f}Mt | {math.exp(tl):9.1f} {ta:9.1%} | {cl:9.3f} {math.exp(cl):9.1f} {ca:9.1%}")
    print("(text = held-out Vietnamese web text; chat = assistant tokens of held-out conversations; "
          "trained = tokens seen in the last stage; lower ppl / higher acc is better)")

    for prompt in PROMPTS:
        print(f"\n💬 {prompt}")
        for name, model in zip(names, models):
            print(f"  [{name}] {answer(model, tok, prompt, args.device, args.max_new_tokens)}")


if __name__ == "__main__":
    main()
