"""Checkpoints scored in PyTorch with the rounding of a given weight format, for formats the engine does not run yet (4 bit).
Greedy both ways, the scoring of bench_engine.py.   bench_torch.py TOK_DIR CKPT:BITS [CKPT:BITS ...] -- NAME=EN_FILE,VI_FILE [...]
BITS: 32 = float, 8 = int8 as the engine, 4 / 3 / 2 = weights in that many bits (groups of 32) with int8 inputs, 4/3 = encoder in 3 bit."""
import unicodedata, os, re, sys, torch, sacrebleu, sentencepiece as spm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); argv = sys.argv; sys.argv = argv[:1]
import train_student as T; from mt_model import MT
key = lambda s: " ".join(re.sub(r"[^\w\s']", " ", re.sub(r"\s+(n't|'s|'re|'m|'ll|'ve|'d)\b", r"\1", s).lower()).split())
sp = spm.SentencePieceProcessor(model_file=f"{argv[1]}/spm.model"); k = argv.index("--"); dev = "cuda" if torch.cuda.is_available() else "cpu"
sets = [(a.split("=")[0], *(unicodedata.normalize("NFC", open(os.path.expanduser(p), encoding="utf-8").read()).splitlines() for p in a.split("=")[1].split(","))) for a in argv[k + 1:]]
def run(m, S, tag, bs=128):
    order = sorted(range(len(S)), key=lambda i: len(S[i])); H = [""] * len(S)
    for a in range(0, len(S), bs):
        ii = order[a:a + bs]; rows = [[tag] + sp.encode(S[i])[:200] + [3] for i in ii]; L = max(map(len, rows))
        x = torch.tensor([r + [0] * (L - len(r)) for r in rows], device=dev)
        with torch.no_grad(): out = m.greedy(x, max_new=min(200, L * 2 + 10)).tolist()
        for i, o in zip(ii, out): o = o[:o.index(3)] if 3 in o else o; H[i] = sp.decode([t for t in o if t > 5])
    return H
for spec in argv[2:k]:
    path, bits = spec.rsplit(":", 1); ck = torch.load(os.path.expanduser(path), map_location="cpu"); m = MT(**ck["cfg"]); m.load_state_dict(ck["model"]); m.to(dev).eval()
    if bits != "32": b, _, e = bits.partition("/"); T.make_qat(m, int(b), int(e or 0))       # 4/3: 4 bit, encoder 3 bit
    n = sum(p.numel() for p in m.parameters()); mb = sum(p.numel() * (4 if bits == "32" else 1 if getattr(x, "bits", int(bits.split("/")[0])) == 8 else (getattr(x, "bits", int(bits.split("/")[0])) + 0.5) / 8)
                                                             for x in m.modules() for p in x.parameters(recurse=False) if p.dim() == 2) / 1e6
    line = f"{os.path.basename(path)} {bits} bit ({n / 1e6:.1f}M params, about {mb:.1f} MB)"
    for name, en, vi in sets:
        e, v = run(m, en, 4), run(m, vi, 5)
        line += f" | {name} {sacrebleu.corpus_bleu([key(h) for h in e], [[key(r) for r in vi]]).score:.2f} / {sacrebleu.corpus_bleu([key(h) for h in v], [[key(r) for r in en]]).score:.2f}"
    print(line, flush=True)
