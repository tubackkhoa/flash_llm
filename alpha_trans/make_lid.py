"""A tiny word-frequency language guesser (Vietnamese or English) for short spoken sentences, from the dialogue training data.
Writes data/lid.json: for each language the 12000 most frequent words with log10 probabilities. Used by web.py to choose the
translation direction, including for Vietnamese sentences that happen to have no accented letter ("con ma", "anh em ta")."""
import os, re, json, math, collections, numpy as np
D = os.path.expanduser("~/mt/data"); PUNC = re.compile(r"[^\w\s']|_")
def words(s): return PUNC.sub(" ", s.lower()).split()
conv = np.loadtxt(f"{D}/train.conv", dtype=np.int8); M = {}
for l in ("en", "vi"):
    c = collections.Counter()
    for k, line in zip(conv, open(f"{D}/train.{l}", encoding="utf-8")):
        if k: c.update(words(line))
    n = sum(c.values()); top = c.most_common(12000)
    M[l] = {"words": {w: round(math.log10(v / n), 3) for w, v in top}, "floor": round(math.log10(0.5 * top[-1][1] / n), 3)}
    print(l, "tokens", n, "types", len(c), "coverage of top 12000: %.1f%%" % (100 * sum(v for w, v in top) / n))
json.dump(M, open(f"{D}/lid.json", "w", encoding="utf-8"), ensure_ascii=False)
def guess(s):
    d = sum(M["vi"]["words"].get(w, M["vi"]["floor"]) - M["en"]["words"].get(w, M["en"]["floor"]) for w in words(s))
    return "vi" if d > 0 else "en"
VI = set("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")
for l in ("en", "vi"):
    T = open(f"{D}/test_conv.{l}", encoding="utf-8").read().splitlines()
    ok = sum(guess(t) == l for t in T); old = sum(("vi" if any(ch in VI for ch in t.lower()) else "en") == l for t in T)
    plain = [t for t in T if not any(ch in VI for ch in t.lower())]
    print(f"held-out dialogue {l}: word guesser {100 * ok / len(T):.2f}% right, accent rule {100 * old / len(T):.2f}% | sentences with no accented letter: {len(plain)}, word guesser right on {100 * sum(guess(t) == l for t in plain) / max(1, len(plain)):.1f}%")
    if l == "vi": print("   misses:", [t for t in T if guess(t) != l][:8])
    else: print("   misses:", [t for t in T if guess(t) != l][:8])
print(os.path.getsize(f"{D}/lid.json") // 1024, "KB")
