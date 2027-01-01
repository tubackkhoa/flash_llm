"""More everyday-speech sources for distillation, beyond film subtitles (the students lose most on everyday requests outside that domain).
English: SODA (everyday social dialogues, CC BY 4.0) and the Schema-Guided Dialogue set (booking, travel, restaurants, CC BY-SA 4.0).
Vietnamese: the companion-chat conversations of this project (jsonl with "conversations": [{"content": ...}]).
Writes ~/mt/kd/envit5x/envi.src (English sentences) and vien.src (Vietnamese sentences), unique, none of them a valid/test sentence.
  KD_NAME=envit5x python kd_gen.py envit5 envi     then the same for vien; build_student_data.py 8k envit5 extra:envit5x
  python more_dialogue.py SODA_TRAIN.parquet SGD_FOLDER VI_JSONL [VI_JSONL ...]        (EN_MAX / VI_MAX: sentence caps, default 2,500,000)"""
import glob, json, os, random, re, sys
D = os.path.expanduser("~/mt/data"); K = os.path.expanduser("~/mt/kd/envit5x"); os.makedirs(K, exist_ok=True)
key = lambda s: " ".join(re.sub(r"[^\w\s']|_", " ", s.lower()).split())
held = set()
for f in ("valid", "test", "valid_conv", "test_conv", "test_massive"):
    for l in ("en", "vi"):
        p = f"{D}/{f}.{l}"
        if os.path.exists(p): held.update(key(x) for x in open(p, encoding="utf-8"))
old = {l: set(open(os.path.expanduser(f"~/mt/kd/envit5/{d}.src"), encoding="utf-8").read().splitlines()) for l, d in (("en", "envi"), ("vi", "vien"))}
SPLIT = re.compile(r"(?<=[.!?…])\s+"); OK = re.compile(r"^[\w\s.,!?'\"’:;()%$&/+\-–…]+$"); VI = re.compile(r"[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]", re.I)
def sentences(texts, lang, cap):
    seen, out = set(), []
    for t in texts:
        for s in SPLIT.split(" ".join(t.replace("’", "'").split())):
            n = len(s.split())
            if not 1 <= n <= 28 or len(s) < 3 or not OK.match(s) or s in seen or s in old[lang] or key(s) in held: continue
            if (lang == "vi") != bool(VI.search(s)) and (lang == "en" or n > 3): continue       # the wrong language
            seen.add(s); out.append(s)
    random.Random(0).shuffle(out); print(f"{lang}: {len(out)} unique sentences, {min(cap, len(out))} kept | {out[:3]}", flush=True); return out[:cap]
def english(soda, sgd):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(soda)
    for b in f.iter_batches(batch_size=50_000, columns=["dialogue"]):
        for d in b.column(0).to_pylist(): yield from d
    for p in sorted(glob.glob(f"{sgd}/**/dialogues_*.json", recursive=True)):
        for d in json.load(open(p, encoding="utf-8")):
            for t in d["turns"]: yield t["utterance"]
def vietnamese(files):
    for p in files:
        for line in open(p, encoding="utf-8"):
            try: c = json.loads(line)["conversations"]
            except (ValueError, KeyError): continue
            for m in c:
                if m.get("role") != "system": yield m["content"]
soda, sgd, vis = sys.argv[1], sys.argv[2], sys.argv[3:]
for lang, d, it, cap in (("en", "envi", english(soda, sgd), int(os.environ.get("EN_MAX", "2500000"))), ("vi", "vien", vietnamese(vis), int(os.environ.get("VI_MAX", "2500000")))):
    open(f"{K}/{d}.src", "w", encoding="utf-8").write("\n".join(sentences(it, lang, cap)) + "\n")
print("MORE_DONE", flush=True)
