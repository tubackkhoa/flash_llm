"""Mark the dialogue part of the training data and train a small (8k) vocabulary weighted towards dialogue.
Writes data/train.conv (1 = dialogue line, 0 = other) and data/spm8k.model.
Dialogue = Tatoeba, OpenSubtitles, and the film-subtitle documents inside PhoMT (runs of short sentences; PhoMT keeps documents together)."""
import os, random, collections, numpy as np, sentencepiece as spm
D = os.path.expanduser("~/mt/data")
en = open(f"{D}/train.en", encoding="utf-8").read().splitlines(); vi = open(f"{D}/train.vi", encoding="utf-8").read().splitlines()
src = open(f"{D}/train.src").read().splitlines(); n = len(en); conv = np.zeros(n, dtype=np.int8)
for i, s in enumerate(src):
    if s in ("Tatoeba", "OpenSubtitles"): conv[i] = 1
ph = np.array([i for i, s in enumerate(src) if s == "PhoMT"]); w = np.array([len(en[i].split()) for i in ph], dtype=float); W = 300
roll = np.convolve(w, np.ones(W) / W, mode="valid"); hit = np.zeros(len(ph) + 1)
for a in np.flatnonzero(roll < 10): hit[a] += 1; hit[min(a + W, len(ph))] -= 1           # every line inside a short-sentence window
inside = np.cumsum(hit)[:-1] > 0; conv[ph[inside]] = 1
open(f"{D}/train.conv", "w").write("\n".join(map(str, conv)) + "\n")
c = collections.Counter((s, int(k)) for s, k in zip(src, conv))
for (s, k), v in sorted(c.items()): print(f"{s:14s} {'dialogue' if k else 'other   '} {v:9d}")
d = np.flatnonzero(conv == 1); o = np.flatnonzero(conv == 0)
print("dialogue pairs", len(d), "avg en words %.1f" % np.mean([len(en[i].split()) for i in d[::50]]), "| other pairs", len(o), "avg en words %.1f" % np.mean([len(en[i].split()) for i in o[::50]]))
rng = random.Random(0)
for i in rng.sample(list(ph[inside]), 5): print("  PhoMT dialogue:", en[i][:60], "|", vi[i][:60])
for i in rng.sample(list(ph[~inside]), 3): print("  PhoMT other   :", en[i][:60], "|", vi[i][:60])
with open(f"{D}/spm8k_in.txt", "w", encoding="utf-8") as f:                               # all-dialogue sample + a smaller slice of the rest
    for i in rng.sample(list(d), 1_500_000): f.write(en[i] + "\n" + vi[i] + "\n")
    for i in rng.sample(list(o), 500_000): f.write(en[i] + "\n" + vi[i] + "\n")
spm.SentencePieceTrainer.train(input=f"{D}/spm8k_in.txt", model_prefix=f"{D}/spm8k", vocab_size=8000, model_type="unigram",
    character_coverage=1.0, input_sentence_size=4_000_000, shuffle_input_sentence=True, num_threads=16,
    pad_id=0, unk_id=1, bos_id=2, eos_id=3, user_defined_symbols=[">>vi<<", ">>en<<"], normalization_rule_name="nfkc")
os.remove(f"{D}/spm8k_in.txt")
a = spm.SentencePieceProcessor(model_file=f"{D}/spm.model"); b = spm.SentencePieceProcessor(model_file=f"{D}/spm8k.model")
te = open(f"{D}/test_conv.en", encoding="utf-8").read().splitlines(); tv = open(f"{D}/test_conv.vi", encoding="utf-8").read().splitlines()
for name, t in (("en", te), ("vi", tv)):
    la = sum(len(x) for x in a.encode(t)); lb = sum(len(x) for x in b.encode(t)); ub = sum(x.count(1) for x in b.encode(t))
    print(f"dialogue test {name}: tokens/sentence 16k {la / len(t):.1f}, 8k {lb / len(t):.1f} (+{100 * (lb / la - 1):.0f}%), unknown tokens in 8k {ub}")
for s in ["Can you remind me to call my mom at seven tonight?", "Anh ơi, cho em hỏi đường ra bến xe với ạ."]: print(b.encode(s, out_type=str))
print("CONV_PREP_DONE")
