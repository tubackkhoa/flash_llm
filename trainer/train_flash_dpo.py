"""
DPO for MiniMind-Flash (PyTorch), with an NLL term on the chosen reply (DPO + NLL, as in RPO).

Pairs come from scripts/build_dpo_pairs.py: JSONL {"context": [messages ending with a user turn],
"chosen": str, "rejected": str}. Each sequence is the context in the same ChatML layout as the SFT
data (scripts/prepare_vi_data.py pack_sft) followed by "<|im_start|>assistant\n" + reply + "<|im_end|>";
only the reply tokens (and <|im_end|>) are scored. The reference model is a frozen copy of --init.

python trainer/train_flash_dpo.py --init out/f80_voice.pth --pairs data_sea/dpo_pairs.jsonl --name f80_dpo
"""
import argparse, json, math, os, random, sys, time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model.model_flash import FlashConfig, MiniMindFlash  # noqa: E402


def encode(tok, context, reply, max_len):
    """Token ids and score mask for context + reply; whole old messages are dropped from the front to fit."""
    nl = tok("\n", add_special_tokens=False)["input_ids"]
    msgs = []
    for m in context:
        head = tok(f"<|im_start|>{m['role']}\n", add_special_tokens=False)["input_ids"]
        body = tok(m["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        msgs.append((m["role"], head + body + nl))
    ans = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    rep = tok(reply + "<|im_end|>", add_special_tokens=False)["input_ids"]
    system = msgs[0][1] if msgs and msgs[0][0] == "system" else []
    turns = msgs[1:] if system else msgs
    budget = max_len - len(ans) - len(rep)
    while turns and len(system) + sum(len(t) for _, t in turns) > budget:
        turns = turns[1:]
    if not turns or turns[-1][0] != "user":
        return None
    if len(system) + sum(len(t) for _, t in turns) > budget:
        system = []
    ctx = system + [i for _, t in turns for i in t]
    if len(ctx) + len(ans) + len(rep) > max_len:
        return None
    ids = ctx + ans + rep
    mask = [0] * (len(ctx) + len(ans)) + [1] * len(rep)
    return ids, mask


def load_pairs(path, tok, max_len):
    out = []
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        c = encode(tok, d["context"], d["chosen"], max_len)
        r = encode(tok, d["context"], d["rejected"], max_len)
        if c and r:
            out.append((c, r))
    return out


def collate(batch, pad):
    """[chosen_1..chosen_B, rejected_1..rejected_B], right-padded."""
    seqs = [p[0] for p in batch] + [p[1] for p in batch]
    L = max(len(s[0]) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.float32)
    for i, (s, m) in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(m)] = torch.tensor(m, dtype=torch.float32)
    return ids, mask


def seq_logps(model, ids, mask):
    """Sum and count of log p(reply tokens) per sequence."""
    logits = model(ids)["logits"][:, :-1].float()
    lp = torch.gather(F.log_softmax(logits, -1), 2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    m = mask[:, 1:]
    return (lp * m).sum(1), m.sum(1)


def lr_at(progress, peak, warmup=0.05):
    if progress < warmup:
        return peak * progress / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * min((progress - warmup) / (1 - warmup), 1.0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="SFT checkpoint: the policy starts here and is also the reference")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "out"))
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "model_vi"))
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll_weight", type=float, default=0.5, help="weight of the per-token NLL on chosen replies")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=16, help="pairs per micro-batch")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_pairs", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    pad = tok.convert_tokens_to_ids("<|endoftext|>")
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)

    ck = torch.load(args.init, map_location="cpu")
    cfg = {**ck["config"], "mtp_weight": 0.0}

    def load():
        m = MiniMindFlash(FlashConfig(**cfg))
        m.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=False)
        return m.to(device)

    policy, ref = load().train(), load().eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    pairs = load_pairs(args.pairs, tok, args.max_len)
    random.Random(args.seed).shuffle(pairs)
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    n_val = max(32, len(pairs) // 100)
    val, train = pairs[:n_val], pairs[n_val:]
    # similar lengths in a batch waste less padding; batches are then shuffled
    train.sort(key=lambda p: len(p[0][0]) + len(p[1][0]))
    batches = [train[i:i + args.batch_size] for i in range(0, len(train), args.batch_size)]
    total = int(len(batches) * args.epochs) // args.accum
    print(f"{args.init}: {sum(p.numel() for p in policy.parameters()) / 1e6:.1f}M params on {device}; "
          f"{len(train)} train pairs, {n_val} val, {total} steps, beta {args.beta}, nll {args.nll_weight}, lr {args.lr}",
          flush=True)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0,
                            fused=device == "cuda")
    dtype = getattr(torch, args.dtype)
    ctx = (lambda: torch.autocast(device, dtype=dtype)) if device != "cpu" and args.dtype != "float32" \
        else (lambda: torch.autocast(device, enabled=False))

    def step_stats(batch, train_mode):
        ids, mask = collate(batch, pad)
        ids, mask = ids.to(device), mask.to(device)
        B = len(batch)
        with torch.no_grad(), ctx():
            ref_lp, _ = seq_logps(ref, ids, mask)
        with ctx(), torch.set_grad_enabled(train_mode):
            lp, n = seq_logps(policy, ids, mask)
        pi = lp[:B] - lp[B:]
        rf = ref_lp[:B] - ref_lp[B:]
        logits = args.beta * (pi - rf)
        dpo = -F.logsigmoid(logits).mean()
        nll = -(lp[:B] / n[:B]).mean()
        loss = dpo + args.nll_weight * nll
        acc = (logits > 0).float().mean()
        chosen_shift = (lp[:B] - ref_lp[:B]).mean()
        return loss, dict(dpo=dpo.item(), nll=nll.item(), acc=acc.item(), margin=(logits / args.beta).mean().item(),
                          chosen=chosen_shift.item())

    def evaluate():
        policy.eval()
        agg = {}
        for i in range(0, len(val), args.batch_size):
            _, s = step_stats(val[i:i + args.batch_size], False)
            for k, v in s.items():
                agg[k] = agg.get(k, 0) + v
        policy.train()
        k = math.ceil(len(val) / args.batch_size)
        return " ".join(f"{a} {v / k:.3f}" for a, v in agg.items())

    print("== step 0: val", evaluate(), flush=True)
    rng = random.Random(args.seed)
    order = []
    start = time.time()
    log = {}
    for step in range(1, total + 1):
        lr = lr_at(step / total, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(args.accum):
            if not order:
                order = list(range(len(batches)))
                rng.shuffle(order)
            loss, s = step_stats(batches[order.pop()], True)
            (loss / args.accum).backward()
            for k, v in s.items():
                log[k] = log.get(k, 0) + v / args.accum
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 20 == 0:
            print(f"step {step}/{total} | " + " ".join(f"{k} {v / 20:.3f}" for k, v in log.items())
                  + f" | lr {lr:.1e} | {(time.time() - start) / 60:.1f} min", flush=True)
            log = {}
        if step % 200 == 0:
            print(f"== step {step}: val", evaluate(), flush=True)

    print(f"== done: {total} steps in {(time.time() - start) / 60:.1f} min; val", evaluate(), flush=True)
    path = os.path.join(args.out_dir, f"{args.name}.pth")
    sd = {k: v.detach().half().cpu() for k, v in policy.state_dict().items()}
    torch.save({"config": {**ck["config"]}, "model": sd, "step": total, "tokens": ck.get("tokens", 0),
                "val_loss": ck.get("val_loss"), "arch": "flash"}, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"final checkpoint -> {path}", flush=True)


if __name__ == "__main__":
    main()
