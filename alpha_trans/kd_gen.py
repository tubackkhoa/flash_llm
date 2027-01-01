"""Teacher translations of the dialogue training sentences, for distillation (GPU, resumable).
  python kd_gen.py envit5 envi            # teacher: envit5 | alpha:<CTranslate2 folder of one of our own models>; direction: envi | vien
  LIMIT=20000 BEAM=1 python kd_gen.py envit5 vien     # a speed test on the first 20000
Writes ~/mt/kd/<teacher>/<direction>.src (unique source sentences) and .hyp (the teacher's translation of each line)."""
import os, sys, time, numpy as np, ctranslate2, sentencepiece as spm
D = os.path.expanduser("~/mt/data"); B = os.path.expanduser("~/mt/base")
teacher, direction = sys.argv[1:3]; name = teacher.split(":")[0] if ":" not in teacher else os.path.basename(teacher.split(":")[1].rstrip("/"))
name = os.environ.get("KD_NAME", name)     # KD_NAME=envit5x: another set of sources (more_dialogue.py), its .src files already there
K = os.path.expanduser(f"~/mt/kd/{name}"); os.makedirs(K, exist_ok=True)
lang = "en" if direction == "envi" else "vi"; beam = int(os.environ.get("BEAM", "4")); limit = int(os.environ.get("LIMIT", "0"))
srcf, hypf = f"{K}/{direction}.src", f"{K}/{direction}.hyp" + (".test" if limit else "")
if not os.path.exists(srcf):
    conv = np.loadtxt(f"{D}/train.conv", dtype=np.int8); seen = set(); out = []
    for c, line in zip(conv, open(f"{D}/train.{lang}", encoding="utf-8")):
        s = line.rstrip("\n")
        if c and s not in seen: seen.add(s); out.append(s)
    open(srcf + ".tmp", "w", encoding="utf-8").write("\n".join(out) + "\n"); os.replace(srcf + ".tmp", srcf)
src = open(srcf, encoding="utf-8").read().splitlines(); src = src[:limit] if limit else src
dev = os.environ.get("DEVICE", "cuda")
if teacher == "envit5":
    sp = spm.SentencePieceProcessor(model_file=f"{B}/hf/envit5-translation/spiece.model"); pre, post = ("en: ", "vi: ") if direction == "envi" else ("vi: ", "en: ")
    tr = ctranslate2.Translator(f"{B}/ct2/envit5", device=dev, compute_type="float16" if dev == "cuda" else "int8_float32")
    enc = lambda x: sp.encode(pre + x, out_type=str)[:128] + ["</s>"]
    def dec(p): x = sp.decode_pieces(p); return x[len(post):] if x.startswith(post) else x
else:
    folder = os.path.expanduser(teacher.split(":")[1]); sp = spm.SentencePieceProcessor(model_file=f"{folder}/spm.model"); P = [sp.id_to_piece(i) for i in range(6)]
    tr = ctranslate2.Translator(folder, device=dev, compute_type="float16" if dev == "cuda" else "int8_float32")
    enc = lambda x: [P[4] if direction == "envi" else P[5]] + sp.encode(x, out_type=str)[:128] + [P[3]]
    dec = lambda p: sp.decode_pieces([q for q in p if q not in P])
done = sum(1 for _ in open(hypf, encoding="utf-8")) if os.path.exists(hypf) and not limit else 0
print(f"kd {name} {direction}: {len(src)} unique sources, {done} done, beam {beam}, {dev}", flush=True)
t0 = time.time(); C = 100_000; ntok = 0
with open(hypf, "a" if done else "w", encoding="utf-8") as f:
    for i in range(done, len(src), C):
        R = tr.translate_batch([enc(x) for x in src[i:i + C]], beam_size=beam, max_batch_size=int(os.environ.get("BATCH_TOKENS", "12000")), batch_type="tokens", max_decoding_length=128)
        H = [dec(r.hypotheses[0]).replace("\n", " ").strip() for r in R]; ntok += sum(len(r.hypotheses[0]) for r in R)
        f.write("\n".join(H) + "\n"); f.flush(); n = min(i + C, len(src)) - done
        print(f"  {min(i + C, len(src))}/{len(src)} | {n / (time.time() - t0):.0f} sent/s, {ntok / (time.time() - t0):.0f} tok/s | {src[i][:50]!r} -> {H[0][:50]!r}", flush=True)
print("KD_DONE", name, direction, flush=True)
