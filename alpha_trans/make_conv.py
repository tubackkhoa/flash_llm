"""Conversational held-out sets: the subtitle (film dialogue) block of the PhoMT valid/test files, which prep_mt.py already
kept out of the training data. Writes data/{test,valid}_conv.{en,vi}, and data/crit.{en,vi} for crit.py."""
import os, numpy as np
D = os.path.expanduser("~/mt/data"); crit = []
for split, n in (("test", 3000), ("valid", 1500)):
    en = open(f"{D}/{split}.en", encoding="utf-8").read().splitlines(); vi = open(f"{D}/{split}.vi", encoding="utf-8").read().splitlines()
    w = np.array([len(x.split()) for x in en], dtype=float); W = 300
    roll = np.convolve(w, np.ones(W) / W, mode="valid")                      # documents are contiguous; dialogue lines are short
    short = np.concatenate([[0], (roll < 10).astype(int), [0]]); d = np.diff(short); st, ed = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    k = int(np.argmax(ed - st)); lo, hi = int(st[k]) + W // 2, int(ed[k]) + W // 2      # the longest run of short-sentence windows
    print(split, "dialogue block", lo, "-", hi, "lines", hi - lo + 1, "| avg words inside", w[lo:hi + 1].mean().round(1), "outside", np.concatenate([w[:lo], w[hi + 1:]]).mean().round(1))
    ok = [i for i in range(lo, hi + 1) if 2 <= len(en[i].split()) <= 25 and 2 <= len(vi[i].split()) <= 40]
    pick = sorted(np.random.default_rng(0).choice(ok, n, replace=False))
    for l, src in (("en", en), ("vi", vi)):
        open(f"{D}/{split}_conv.{l}", "w", encoding="utf-8").write("\n".join(src[i] for i in pick) + "\n")
    print("  kept", len(ok), "-> wrote", n, "| avg words", np.mean([len(en[i].split()) for i in pick]).round(1))
    for i in pick[:6]: print("   ", en[i][:70], "|", vi[i][:70])
    crit += [(en[i], vi[i]) for i in (ok if split == "test" else sorted(set(ok) - set(pick)))]      # not the lines used to choose checkpoints
open(f"{D}/crit.en", "w", encoding="utf-8").write("\n".join(e for e, v in crit) + "\n"); open(f"{D}/crit.vi", "w", encoding="utf-8").write("\n".join(v for e, v in crit) + "\n")
print("meaning-check pool (crit.en / crit.vi):", len(crit), "held-out dialogue pairs")
