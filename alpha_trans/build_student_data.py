"""Tokenised training parts for an Alpha-Trans student (train_student.py reads them).
  python build_student_data.py 8k envit5     # vocabulary: 8k | 16k; teacher folder under ~/mt/kd
Parts, each one direction (src -> tgt):  kd_envi / kd_vien   dialogue sources with the teacher's translation
                                         real_envi / real_vien dialogue pairs as they are (subtitles, Tatoeba)
                                         gen_envi / gen_vien   about 1M pairs of other text, to keep general vocabulary"""
import os, re, sys, shutil, random, numpy as np, sentencepiece as spm
D = os.path.expanduser("~/mt/data"); vocab, teacher = sys.argv[1:3]
K = os.path.expanduser(f"~/mt/kd/{teacher}"); O = os.path.expanduser(f"~/mt/student/v{vocab}_{teacher}"); os.makedirs(O, exist_ok=True)
shutil.copy(f"{D}/spm8k.model" if vocab == "8k" else f"{D}/spm.model", f"{O}/spm.model"); sp = spm.SentencePieceProcessor(model_file=f"{O}/spm.model")
PUNC = re.compile(r"[^\w\s']|_")
def asr_form(s): return " ".join(PUNC.sub(" ", s.lower()).split())
VI = re.compile(r"[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]", re.I)
def write(name, pairs, tag):
    for suffix, rows in (("src", [a for a, b in pairs]), ("srca", [asr_form(a) for a, b in pairs]), ("tgt", [b for a, b in pairs])):
        ids, off = [], [0]
        for c in range(0, len(rows), 500_000):
            for x in sp.encode(rows[c:c + 500_000], num_threads=16): ids.append(np.asarray(x, dtype=np.uint16)); off.append(off[-1] + len(x))
        np.concatenate(ids).tofile(f"{O}/{name}.{suffix}.ids"); np.asarray(off, dtype=np.int64).tofile(f"{O}/{name}.{suffix}.off")
    open(f"{O}/{name}.tag", "w").write(tag); print(f"{name}: {len(pairs)} pairs -> {tag} | {pairs[0][0][:50]!r} -> {pairs[0][1][:50]!r}", flush=True)
def good(s, h, tgt):
    ns, nh = len(s.split()), len(h.split())
    if nh == 0 or h == s: return False
    r = nh / ns
    if tgt == "vi": return 0.5 <= r <= 3.5 and (nh < 4 or bool(VI.search(h)))
    return 0.3 <= r <= 2.2 and not VI.search(h)
if len(sys.argv) > 3 and sys.argv[3].startswith("extra:"):
    # build_student_data.py 8k envit5 extra:envit5x   adds the parts of another teacher-translated source set (more_dialogue.py) to the same folder:
    #   kd2_envi / kd2_vien  source -> the teacher's translation;   bt_vien / bt_envi  the teacher's translation -> the source (a natural target)
    xn, _, xt = sys.argv[3][6:].partition(":"); xt = xt or "2"; X = os.path.expanduser(f"~/mt/kd/{xn}")      # extra:deepseek:3 -> kd3_*, bt3_* (with 2: kd2_*, bt_*)
    for d, tgt, back, btag in (("envi", "vi", "bt_vien" if xt == "2" else f"bt{xt}_vien", "en"), ("vien", "en", "bt_envi" if xt == "2" else f"bt{xt}_envi", "vi")):
        S = open(f"{X}/{d}.src", encoding="utf-8").read().splitlines(); H = open(f"{X}/{d}.hyp", encoding="utf-8").read().splitlines()
        skip = set(open(os.path.expanduser(f"~/mt/kd/{os.environ['EXCLUDE']}/{d}.src"), encoding="utf-8").read().splitlines()) if os.environ.get("EXCLUDE") else ()   # EXCLUDE=deepseek: leave out the sources another teacher set covers
        P = [(s, h) for s, h in zip(S, H) if good(s, h, tgt) and s not in skip]; print(f"extra {d}: {len(S)} sources, {len(H)} translated, {len(P)} kept", flush=True)
        write(f"kd{xt}_{d}", P, tgt); write(back, [(h, s) for s, h in P], btag)
    print("EXTRA_DONE", O, flush=True); sys.exit()
en = open(f"{D}/train.en", encoding="utf-8").read().splitlines(); vi = open(f"{D}/train.vi", encoding="utf-8").read().splitlines()
conv = np.loadtxt(f"{D}/train.conv", dtype=np.int8); src = open(f"{D}/train.src").read().splitlines(); c = np.flatnonzero(conv == 1)
write("real_envi", [(en[i], vi[i]) for i in c], "vi"); write("real_vien", [(vi[i], en[i]) for i in c], "en")
for d, tgt in (("envi", "vi"), ("vien", "en")):
    S = open(f"{K}/{d}.src", encoding="utf-8").read().splitlines(); H = open(f"{K}/{d}.hyp", encoding="utf-8").read().splitlines()
    P = [(s, h) for s, h in zip(S, H) if good(s, h, tgt)]       # zip: a teacher run still in progress gives a shorter .hyp
    print(f"kd {d}: {len(S)} sources, {len(H)} translated, {len(P)} kept ({100 * len(P) / max(1, len(H)):.1f}%)", flush=True)
    write(f"kd_{d}", P, tgt)
rng = random.Random(0); o = {}
for i in np.flatnonzero(conv == 0): o.setdefault(src[i], []).append(i)
g = rng.sample(o["PhoMT"], 400_000) + rng.sample(o["TED2020"] + o["QED"], 200_000) + o["CCMatrix"][:400_000]      # CCMatrix is sorted best-first
write("gen_envi", [(en[i], vi[i]) for i in g], "vi"); write("gen_vien", [(vi[i], en[i]) for i in g], "en")
print("BUILD_DONE", O, flush=True)
