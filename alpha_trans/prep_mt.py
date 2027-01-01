"""Filter EN-VI parallel data for a short-sentence (conversation) translator and train a joint SentencePiece vocab.
Output in ~/mt/data: train.en / train.vi / train.src (corpus name), valid/test from PhoMT, spm.model (16k)."""
import csv, os, re, sys, unicodedata, random, collections
R = os.path.expanduser("~/mt/raw"); D = os.path.expanduser("~/mt/data"); os.makedirs(D, exist_ok=True)
VI = re.compile(r"[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]", re.I)
BAD = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\u0400-\u04ff\u0600-\u06ff\uac00-\ud7af]|https?://|www\.|[<>{}|\\]")
WS = re.compile(r"\s+")
def clean(s):
    s = unicodedata.normalize("NFC", s).replace("\u200b", "").replace("\ufeff", "")
    s = re.sub(r"^[-–•♪#]+\s*", "", WS.sub(" ", s).strip())
    return s.strip()
def ok(en, vi, maxw):
    ne, nv = len(en.split()), len(vi.split())
    if not (1 <= ne <= maxw and 1 <= nv <= maxw * 1.6): return False
    if nv / ne > 3.2 or ne / nv > 2.2: return False          # Vietnamese has more (shorter) words
    if BAD.search(en) or BAD.search(vi): return False
    if VI.search(en): return False                            # Vietnamese on the English side
    if nv >= 4 and not VI.search(vi): return False            # untranslated target
    if en.lower() == vi.lower() and ne > 2: return False
    if sum(c.isalpha() for c in en) < 0.5 * len(en.replace(" ", "")): return False
    return True
def key(s): return re.sub(r"\W+", "", s.lower())
held = set()
def pho(name):
    return [(clean(r["en"]), clean(r["vi"])) for r in csv.DictReader(open(f"{R}/PhoMT_{name}.csv", encoding="utf-8"))]
for name in ("validation", "test"):
    P = pho(name)
    for e, v in P: held.add(key(e)); held.add(key(v))
    n = "valid" if name == "validation" else "test"
    open(f"{D}/{n}.en", "w").write("\n".join(e for e, v in P) + "\n"); open(f"{D}/{n}.vi", "w").write("\n".join(v for e, v in P) + "\n")
    print(name, len(P), flush=True)
def opus(name, limit=None):
    with open(f"{R}/{name}.en", encoding="utf-8", errors="ignore") as fe, open(f"{R}/{name}.vi", encoding="utf-8", errors="ignore") as fv:
        for i, (e, v) in enumerate(zip(fe, fv)):
            if limit and i >= limit: break
            yield e, v
def phomt_train():
    for r in csv.DictReader(open(f"{R}/PhoMT_training.csv", encoding="utf-8")): yield r["en"], r["vi"]
# corpus, max words, cap on kept pairs. CCMatrix is sorted by mining score: keep only the best part, short sentences.
SRC = [("Tatoeba", opus("Tatoeba"), 40, None), ("PhoMT", phomt_train(), 64, None), ("OpenSubtitles", opus("OpenSubtitles"), 40, None),
       ("TED2020", opus("TED2020"), 64, None), ("QED", opus("QED"), 48, None), ("CCMatrix", opus("CCMatrix", 14_000_000), 32, 5_000_000)]
seen = set(); stat = collections.Counter(); words = 0
fe, fv, fs = open(f"{D}/train.en", "w"), open(f"{D}/train.vi", "w"), open(f"{D}/train.src", "w")
for name, it, maxw, cap in SRC:
    for e, v in it:
        e, v = clean(e), clean(v); stat[name + " read"] += 1
        if not ok(e, v, maxw): continue
        ke, kv = key(e), key(v)
        if ke in held or kv in held: stat[name + " heldout"] += 1; continue
        h = hash((ke, kv))
        if h in seen: continue
        seen.add(h); fe.write(e + "\n"); fv.write(v + "\n"); fs.write(name + "\n"); stat[name + " kept"] += 1; words += len(e.split())
        if cap and stat[name + " kept"] >= cap: break
    print(name, stat[name + " read"], "->", stat[name + " kept"], "held out", stat[name + " heldout"], flush=True)
fe.close(); fv.close(); fs.close()
print("total pairs", sum(v for k, v in stat.items() if k.endswith("kept")), "en words", words, flush=True)
import sentencepiece as spm
random.seed(0)
with open(f"{D}/spm_in.txt", "w") as f:
    for a, b in zip(open(f"{D}/train.en"), open(f"{D}/train.vi")):
        if random.random() < 0.25: f.write(a); f.write(b)
spm.SentencePieceTrainer.train(input=f"{D}/spm_in.txt", model_prefix=f"{D}/spm", vocab_size=16000, model_type="unigram",
    character_coverage=1.0, input_sentence_size=6_000_000, shuffle_input_sentence=True, num_threads=20,
    pad_id=0, unk_id=1, bos_id=2, eos_id=3, user_defined_symbols=[">>vi<<", ">>en<<"], normalization_rule_name="nfkc")
os.remove(f"{D}/spm_in.txt")
sp = spm.SentencePieceProcessor(model_file=f"{D}/spm.model")
for s in ["how are you doing today?", "hôm nay bạn thế nào rồi?"]: print(sp.encode(s, out_type=str))
print("PREP_DONE", flush=True)
