"""Train Alpha-Trans on token-bucketed batches, both directions in one model. python train_mt.py --name mt40 --hours 3"""
import argparse, math, os, queue, threading, time, numpy as np, torch, torch.nn.functional as F
import sentencepiece as spm, sacrebleu
from mt_model import MT
D = os.path.expanduser("~/mt/data"); OUT = os.path.expanduser("~/mt/out"); os.makedirs(OUT, exist_ok=True)
VI_TAG, EN_TAG, BOS, EOS = 4, 5, 2, 3   # >>vi<< and >>en<< are the first user symbols after pad/unk/bos/eos

class Side:
    def __init__(s, split, lang):
        s.ids = np.fromfile(f"{D}/{split}.{lang}.ids", dtype=np.uint16); s.off = np.fromfile(f"{D}/{split}.{lang}.off", dtype=np.int64)
        s.len = np.diff(s.off)
    def get(s, i): return s.ids[s.off[i]:s.off[i + 1]]

def pad(rows, L):
    a = np.zeros((len(rows), L), dtype=np.int64)
    for i, r in enumerate(rows): a[i, :len(r)] = r
    return torch.from_numpy(a)

def batches(en, vi, max_tokens, max_len, seed, dirs="both"):
    """Endless stream of (src, tgt_in, tgt_out). Every pair is used in both directions; similar lengths share a batch."""
    rng = np.random.default_rng(seed)
    ok = np.flatnonzero((en.len <= max_len) & (vi.len <= max_len) & (en.len > 0) & (vi.len > 0))
    while True:
        ex = {"both": np.concatenate([ok * 2, ok * 2 + 1]), "envi": ok * 2, "vien": ok * 2 + 1}[dirs]; rng.shuffle(ex)           # even: en->vi, odd: vi->en
        for c in range(0, len(ex), 400_000):
            chunk = ex[c:c + 400_000]; L = np.maximum(en.len[chunk // 2], vi.len[chunk // 2]) + 2
            order = np.argsort(L, kind="stable"); chunk, L = chunk[order], L[order]
            out, i = [], 0
            while i < len(chunk):
                n = max(1, max_tokens // (2 * int(L[min(i + 8, len(chunk) - 1)]))); j = min(i + n, len(chunk))
                while j > i + 1 and (j - i) * 2 * int(L[j - 1]) > max_tokens: j -= 1
                out.append(chunk[i:j]); i = j
            for k in rng.permutation(len(out)):
                S, T = [], []
                for e in out[k]:
                    p, d = e // 2, e % 2
                    a, b = (en.get(p), vi.get(p)) if d == 0 else (vi.get(p), en.get(p))
                    S.append(np.concatenate([[VI_TAG if d == 0 else EN_TAG], a, [EOS]])); T.append(np.concatenate([[BOS], b, [EOS]]))
                t = pad(T, max(map(len, T)))
                yield pad(S, max(map(len, S))), t[:, :-1], t[:, 1:]

class Stream(torch.utils.data.IterableDataset):
    """Each worker makes its own shuffled stream (its own seed), so batch building does not hold the GPU back."""
    def __init__(s, en, vi, max_tokens, max_len, seed=0, dirs="both"): s.a = (en, vi, max_tokens, max_len); s.seed = seed; s.dirs = dirs
    def __iter__(s):
        w = torch.utils.data.get_worker_info(); return batches(*s.a, seed=s.seed * 100 + (w.id if w else 0), dirs=s.dirs)

def prefetch(en, vi, max_tokens, max_len, workers, seed=0, dirs="both"):
    return iter(torch.utils.data.DataLoader(Stream(en, vi, max_tokens, max_len, seed, dirs), batch_size=None, num_workers=workers, prefetch_factor=8, pin_memory=True))

@torch.no_grad()
def bleu(model, sp, split, n, device, bs=128):
    en = open(f"{D}/{split}.en", encoding="utf-8").read().splitlines(); vi = open(f"{D}/{split}.vi", encoding="utf-8").read().splitlines()
    idx = np.random.default_rng(0).choice(len(en), min(n, len(en)), replace=False)
    model.eval(); res = {}
    for name, src, ref, tag in (("en-vi", en, vi, VI_TAG), ("vi-en", vi, en, EN_TAG)):
        order = sorted(idx, key=lambda i: len(src[i])); hyp = {}
        for b in range(0, len(order), bs):
            ii = order[b:b + bs]; rows = [[tag] + sp.encode(src[i])[:200] + [EOS] for i in ii]
            with torch.autocast(device, dtype=torch.bfloat16):
                out = model.greedy(pad(rows, max(map(len, rows))).to(device), max_new=200)
            for i, o in zip(ii, out.tolist()):
                o = o[:o.index(EOS)] if EOS in o else o; hyp[i] = sp.decode([t for t in o if t > 3])
        h = [hyp[i] for i in idx]; r = [ref[i] for i in idx]
        res[name] = (sacrebleu.corpus_bleu(h, [r]).score, sacrebleu.corpus_chrf(h, [r]).score, h[:2])
    model.train(); return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mt40"); ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--max_tokens", type=int, default=36000); ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--warmup", type=int, default=3000)
    ap.add_argument("--enc", type=int, default=8); ap.add_argument("--dec", type=int, default=2); ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--ff", type=int, default=2048); ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--smooth", type=float, default=0.1); ap.add_argument("--eval_min", type=float, default=20)
    ap.add_argument("--compile", type=int, default=0); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--dirs", default="both", choices=["both", "envi", "vien"]); ap.add_argument("--init", default=None)
    a = ap.parse_args()
    device = "cuda"; torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    sp = spm.SentencePieceProcessor(model_file=f"{D}/spm.model")
    assert sp.piece_to_id(">>vi<<") == VI_TAG and sp.piece_to_id(">>en<<") == EN_TAG
    model = MT(vocab=sp.get_piece_size(), d=a.d, heads=a.heads, ff=a.ff, enc=a.enc, dec=a.dec, dec_ff=a.ff).to(device)
    if a.init: model.load_state_dict(torch.load(a.init, map_location="cpu")["model"])
    print(f"{a.name}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, enc {a.enc} dec {a.dec} d {a.d}", flush=True)
    en, vi = Side("train", "en"), Side("train", "vi")
    print(f"train pairs {len(en.len)}, tokens en {en.off[-1] / 1e6:.0f}M vi {vi.off[-1] / 1e6:.0f}M", flush=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]; nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": nodecay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98), eps=1e-9, fused=True)
    data = prefetch(en, vi, a.max_tokens, a.max_len, a.workers, a.seed, a.dirs)
    fwd = torch.compile(model, dynamic=True) if a.compile else model
    budget = a.hours * 3600; t0 = last_eval = time.time(); step = 0; tok = 0; ll = ln = 0.0; best = 0.0
    def save(tag=""):
        torch.save({"model": model.state_dict(), "cfg": model.cfg, "step": step}, f"{OUT}/{a.name}{tag}.pt.tmp"); os.replace(f"{OUT}/{a.name}{tag}.pt.tmp", f"{OUT}/{a.name}{tag}.pt")
    def evaluate(n=1500):
        nonlocal best
        r = bleu(model, sp, "valid", n, device); s = (r["en-vi"][0] + r["vi-en"][0]) / 2
        print(f"== step {step} {(time.time() - t0) / 60:.0f} min: valid BLEU en-vi {r['en-vi'][0]:.2f} (chrF {r['en-vi'][1]:.1f}) vi-en {r['vi-en'][0]:.2f} (chrF {r['vi-en'][1]:.1f}) | {r['en-vi'][2][0][:70]!r} | {r['vi-en'][2][0][:70]!r}", flush=True)
        save()
        if s > best: best = s; save("_best")
    while True:
        el = time.time() - t0; prog = max(el / budget, step / a.max_steps if a.max_steps else 0)
        if prog >= 1: break
        lr = a.lr * min((step + 1) / a.warmup, 1.0) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups: g["lr"] = lr
        src, tin, tout = (x.to(device, non_blocking=True) for x in next(data))
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = fwd(src, tin)
        loss = F.cross_entropy(logits.float().flatten(0, 1), tout.flatten(), ignore_index=0, label_smoothing=a.smooth)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        step += 1; tok += int((tout != 0).sum()) + int((src != 0).sum()); ll += loss.item(); ln += 1
        if step % 200 == 0:
            print(f"step {step} | loss {ll / ln:.3f} | lr {lr:.2e} | {tok / 1e6:.0f}M tok, {tok / (time.time() - t0):.0f} tok/s | {(time.time() - t0) / 60:.1f} min", flush=True); ll = ln = 0
        if time.time() - last_eval > a.eval_min * 60:
            evaluate(); last_eval = time.time()
    evaluate(3000)
    r = bleu(model, sp, "test", 3000, device)
    print(f"== TEST (3000 sentences, greedy): en-vi BLEU {r['en-vi'][0]:.2f} chrF {r['en-vi'][1]:.1f} | vi-en BLEU {r['vi-en'][0]:.2f} chrF {r['vi-en'][1]:.1f}", flush=True)
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
