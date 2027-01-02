"""Train an Alpha-Trans student on a weighted mix of one-direction parts (teacher-translated and real pairs), built by
build_student_data.py. Dialogue is what counts: checkpoints are chosen on the dialogue validation set.

  python train_student.py --name s9 --data ~/mt/student/v8k --parts kd_envi:1,kd_vien:1,real_envi:1,real_vien:1,gen_envi:1,gen_vien:1 \
      --d 256 --heads 4 --ff 1024 --enc 6 --dec 2 --max_steps 30000 --compile 1

--asr P: with probability P the source is given as a speech recogniser would write it (lower case, no punctuation); the target
stays normal text, so the model learns to restore case and punctuation."""
import argparse, math, os, re, time, numpy as np, torch, torch.nn.functional as F
import sentencepiece as spm, sacrebleu
from mt_model import MT
D = os.path.expanduser("~/mt/data"); OUT = os.path.expanduser("~/mt/out"); os.makedirs(OUT, exist_ok=True)
VI_TAG, EN_TAG, BOS, EOS = 4, 5, 2, 3
PUNC = re.compile(r"[^\w\s']|_")
def asr_form(s): return " ".join(PUNC.sub(" ", s.lower()).split())
def join_contractions(x): return re.sub(r"\s+(n't|'s|'re|'m|'ll|'ve|'d)\b", r"\1", x)

class Arr:
    def __init__(s, path):
        s.ids = np.fromfile(path + ".ids", dtype=np.uint16); s.off = np.fromfile(path + ".off", dtype=np.int64); s.len = np.diff(s.off)
    def get(s, i): return s.ids[s.off[i]:s.off[i + 1]]

class Part:
    """One direction of one data source: src -> tgt, with the ASR-style form of the source alongside."""
    def __init__(s, folder, name, max_len):
        s.name = name; s.src, s.tgt = Arr(f"{folder}/{name}.src"), Arr(f"{folder}/{name}.tgt")
        s.srca = Arr(f"{folder}/{name}.srca") if os.path.exists(f"{folder}/{name}.srca.ids") else None
        s.tag = {"vi": VI_TAG, "en": EN_TAG}[open(f"{folder}/{name}.tag").read().strip()]
        s.L = np.maximum(s.src.len, s.tgt.len) + 2
        s.ok = np.flatnonzero((s.src.len <= max_len) & (s.tgt.len <= max_len) & (s.src.len > 0) & (s.tgt.len > 0))

def pad(rows, L):
    a = np.zeros((len(rows), L), dtype=np.int64)
    for i, r in enumerate(rows): a[i, :len(r)] = r
    return torch.from_numpy(a)

def batches(parts, weights, max_tokens, seed, asr):
    """Endless stream of (src, tgt_in, tgt_out). Each pass takes weight x size examples from every part; similar lengths share a batch."""
    rng = np.random.default_rng(seed); base = np.cumsum([0] + [len(p.L) for p in parts]); L_all = np.concatenate([p.L for p in parts])
    while True:
        ex = []
        for k, (p, w) in enumerate(zip(parts, weights)):
            n = int(round(w * len(p.ok))); ex.append((p.ok if n == len(p.ok) else rng.choice(p.ok, n, replace=n > len(p.ok))) + base[k])
        ex = np.concatenate(ex); rng.shuffle(ex)
        for c in range(0, len(ex), 400_000):
            chunk = ex[c:c + 400_000]; L = L_all[chunk]; order = np.argsort(L, kind="stable"); chunk, L = chunk[order], L[order]
            out, i = [], 0
            while i < len(chunk):
                n = max(1, max_tokens // (2 * int(L[min(i + 8, len(chunk) - 1)]))); j = min(i + n, len(chunk))
                while j > i + 1 and (j - i) * 2 * int(L[j - 1]) > max_tokens: j -= 1
                out.append(chunk[i:j]); i = j
            for b in rng.permutation(len(out)):
                S, T = [], []; ks = np.searchsorted(base, out[b], side="right") - 1
                for e, k in zip(out[b], ks):
                    p = parts[k]; i = e - base[k]
                    a = p.srca.get(i) if (p.srca is not None and asr > 0 and rng.random() < asr and p.srca.len[i] > 0) else p.src.get(i)
                    S.append(np.concatenate([[p.tag], a, [EOS]])); T.append(np.concatenate([[BOS], p.tgt.get(i), [EOS]]))
                t = pad(T, max(map(len, T)))
                yield pad(S, max(map(len, S))), t[:, :-1], t[:, 1:]

QGROUP = 32
def fq_w(w, bits=8):
    """Weights rounded the way they are stored, the gradient passing straight through. 8 bit: int8 with one scale per output row
    (export_engine.py). 4, 3 or 2 bit: integers -L..L (L = 7, 3, 1) with one scale per row and group of QGROUP inputs."""
    if bits == 8:
        s = w.detach().abs().amax(1, keepdim=True).clamp(min=1e-8) / 127; return w + ((w / s).round().clamp(-127, 127) * s - w).detach()
    L = 2 ** (bits - 1) - 1; g = w.reshape(w.shape[0], -1, QGROUP); s = g.detach().abs().amax(-1, keepdim=True).clamp(min=1e-8) / L
    return w + (((g / s).round().clamp(-L, L) * s).reshape(w.shape) - w).detach()
def fq_x(x):
    """A layer's input rounded to int8 with one scale per token, as the engine does at run time."""
    s = x.detach().abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127; return x + ((x / s).round().clamp(-127, 127) * s - x).detach()
class QLinear(torch.nn.Linear):
    def forward(s, x): return F.linear(fq_x(x), fq_w(s.weight, s.bits), s.bias)
def make_qat(m, bits=8, enc_bits=0):
    """Switch a model to quantization-aware training: all linear layers, the embedding and the output layer (which shares it).
    enc_bits: another width for the encoder's matrices (0 = the same)."""
    enc = {id(x) for x in m.enc.modules()}
    for x in m.modules():
        if type(x) is torch.nn.Linear: x.__class__ = QLinear; x.bits = enc_bits if enc_bits and id(x) in enc else bits
    def embed(ids, start=0): return m.drop(F.embedding(ids, fq_w(m.emb.weight, bits), padding_idx=0) * m.scale + m.pe[start:start + ids.shape[1]])
    def decode(tgt_in, mem, mask):
        x = m.embed(tgt_in)
        for l in m.dec: x = l(x, mem, mask, m.drop)
        return F.linear(fq_x(m.dec_norm(x)), fq_w(m.emb.weight, bits), m.out_bias)
    m.embed, m.decode = embed, decode

class Stream(torch.utils.data.IterableDataset):
    def __init__(s, *a, seed=0): s.a = a; s.seed = seed
    def __iter__(s):
        w = torch.utils.data.get_worker_info(); return batches(*s.a[:3], seed=s.seed * 100 + (w.id if w else 0), asr=s.a[3])

@torch.no_grad()
def bleu(model, sp, split, n, device, asr=False, bs=128):
    """BLEU/chrF with greedy decoding. Dialogue sets (*_conv) join split English contractions on both sides, as ct2_mt.py does."""
    en = open(f"{D}/{split}.en", encoding="utf-8").read().splitlines(); vi = open(f"{D}/{split}.vi", encoding="utf-8").read().splitlines()
    idx = np.arange(len(en)) if split.endswith("_conv") else np.random.default_rng(0).choice(len(en), min(n, len(en)), replace=False)
    idx = idx[:n]; fix = join_contractions if split.endswith("_conv") else (lambda x: x); model.eval(); res = {}
    for name, src, ref, tag in (("en-vi", en, vi, VI_TAG), ("vi-en", vi, en, EN_TAG)):
        order = sorted(idx, key=lambda i: len(src[i])); hyp = {}
        for b in range(0, len(order), bs):
            ii = order[b:b + bs]; rows = [[tag] + sp.encode(asr_form(src[i]) if asr else src[i])[:200] + [EOS] for i in ii]
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model.greedy(pad(rows, max(map(len, rows))).to(device), max_new=200)
            for i, o in zip(ii, out.tolist()):
                o = o[:o.index(EOS)] if EOS in o else o; hyp[i] = sp.decode([t for t in o if t > 5])
        h = [hyp[i] for i in idx]; r = [ref[i] for i in idx]
        if name == "vi-en": h, r = [fix(x) for x in h], [fix(x) for x in r]
        res[name] = (sacrebleu.corpus_bleu(h, [r]).score, sacrebleu.corpus_chrf(h, [r]).score, h[:2])
    model.train(); return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--data", required=True); ap.add_argument("--parts", required=True)
    ap.add_argument("--asr", type=float, default=0.25); ap.add_argument("--valid", default="valid_conv"); ap.add_argument("--eval_n", type=int, default=1500); ap.add_argument("--test_n", type=int, default=3000)
    ap.add_argument("--hours", type=float, default=6.0); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=36000); ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--warmup", type=int, default=3000)
    ap.add_argument("--enc", type=int, default=6); ap.add_argument("--dec", type=int, default=2); ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--ff", type=int, default=1024); ap.add_argument("--dec_ff", type=int, default=0, help="decoder FFN width, 0 = the same as --ff"); ap.add_argument("--heads", type=int, default=4); ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--smooth", type=float, default=0.1); ap.add_argument("--eval_min", type=float, default=10)
    ap.add_argument("--compile", type=int, default=0); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--qat", type=int, default=0, help="1 = quantization-aware training: every matrix and its input pass through int8 the way the engine rounds them; 4, 3, 2 = weights in that many bits")
    ap.add_argument("--qat_enc", type=int, default=0, help="with --qat: another width for the encoder's matrices")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--init", default=None); ap.add_argument("--device", default="cuda")
    a = ap.parse_args(); device = a.device; torch.manual_seed(0); folder = os.path.expanduser(a.data)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    sp = spm.SentencePieceProcessor(model_file=f"{folder}/spm.model")
    assert sp.piece_to_id(">>vi<<") == VI_TAG and sp.piece_to_id(">>en<<") == EN_TAG
    model = MT(vocab=sp.get_piece_size(), d=a.d, heads=a.heads, ff=a.ff, enc=a.enc, dec=a.dec, dec_ff=a.dec_ff or a.ff, dropout=a.dropout).to(device)
    if a.init: model.load_state_dict(torch.load(a.init, map_location="cpu")["model"])
    if a.qat: make_qat(model, a.qat if a.qat in (2, 3, 4) else 8, a.qat_enc)
    print(f"{a.name}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, enc {a.enc} dec {a.dec} d {a.d}, vocab {sp.get_piece_size()}", flush=True)
    names, weights = zip(*[(x.split(":")[0], float(x.split(":")[1])) for x in a.parts.split(",")]); parts = [Part(folder, n, a.max_len) for n in names]
    for p, w in zip(parts, weights): print(f"  part {p.name}: {len(p.ok)} pairs x {w} -> {'vi' if p.tag == VI_TAG else 'en'}", flush=True)
    per_pass = sum(int(round(w * len(p.ok))) for p, w in zip(parts, weights)); print(f"  examples per pass: {per_pass}", flush=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]; nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": nodecay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98), eps=1e-9, fused=device == "cuda")
    data = iter(torch.utils.data.DataLoader(Stream(parts, weights, a.max_tokens, a.asr, seed=a.seed), batch_size=None, num_workers=a.workers, prefetch_factor=8 if a.workers else None, pin_memory=device == "cuda"))
    fwd = torch.compile(model, dynamic=True) if a.compile else model
    budget = a.hours * 3600; t0 = last_eval = time.time(); step = 0; tok = 0; ll = ln = 0.0; best = 0.0
    def save(tag=""):
        torch.save({"model": model.state_dict(), "cfg": model.cfg, "step": step, "spm": os.path.basename(folder)}, f"{OUT}/{a.name}{tag}.pt.tmp"); os.replace(f"{OUT}/{a.name}{tag}.pt.tmp", f"{OUT}/{a.name}{tag}.pt")
    def evaluate(n=a.eval_n):
        nonlocal best
        r = bleu(model, sp, a.valid, n, device); s = (r["en-vi"][0] + r["vi-en"][0]) / 2
        print(f"== step {step} {(time.time() - t0) / 60:.0f} min: {a.valid} BLEU en-vi {r['en-vi'][0]:.2f} (chrF {r['en-vi'][1]:.1f}) vi-en {r['vi-en'][0]:.2f} (chrF {r['vi-en'][1]:.1f}) | {r['en-vi'][2][0][:60]!r} | {r['vi-en'][2][0][:60]!r}", flush=True)
        save()
        if s > best: best = s; save("_best")
    while True:
        el = time.time() - t0; prog = max(el / budget, step / a.max_steps if a.max_steps else 0)
        if prog >= 1: break
        lr = a.lr * min((step + 1) / a.warmup, 1.0) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups: g["lr"] = lr
        src, tin, tout = (x.to(device, non_blocking=True) for x in next(data))
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = fwd(src, tin)
        loss = F.cross_entropy(logits.float().flatten(0, 1), tout.flatten(), ignore_index=0, label_smoothing=a.smooth)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        step += 1; tok += int((tout != 0).sum()) + int((src != 0).sum()); ll += loss.item(); ln += 1
        if step % 200 == 0:
            print(f"step {step} | loss {ll / ln:.3f} | lr {lr:.2e} | {tok / 1e6:.0f}M tok, {tok / (time.time() - t0):.0f} tok/s | {(time.time() - t0) / 60:.1f} min", flush=True); ll = ln = 0
        if time.time() - last_eval > a.eval_min * 60:
            evaluate(); last_eval = time.time()
    evaluate()
    best_path = f"{OUT}/{a.name}_best.pt"
    if os.path.exists(best_path): model.load_state_dict(torch.load(best_path, map_location="cpu")["model"])      # report the checkpoint that will be shipped
    for split, asr, label in (("test_conv", False, "dialogue"), ("test_conv", True, "dialogue, ASR-style input"), ("test", False, "PhoMT all domains")):
        r = bleu(model, sp, split, a.test_n, device, asr=asr)
        print(f"== TEST {label}: en-vi BLEU {r['en-vi'][0]:.2f} chrF {r['en-vi'][1]:.1f} | vi-en BLEU {r['vi-en'][0]:.2f} chrF {r['vi-en'][1]:.1f}", flush=True)
    print("TRAIN_DONE", flush=True)

if __name__ == "__main__":
    main()
