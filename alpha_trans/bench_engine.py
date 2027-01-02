"""One Alpha-Trans engine model on several test sets, as the page runs it: greedy for en->vi, beam 4 for vi->en (and greedy for both).
  bench_engine.py ENGINE_DIR TOK_DIR NAME=EN_FILE,VI_FILE [NAME=EN_FILE,VI_FILE ...]
BLEU on lower-cased words without punctuation, English contractions joined, so that subtitle-style, speech-style and normal text compare alike."""
import os, re, sys, time, unicodedata, sacrebleu, sentencepiece as spm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from export_engine import Engine
E = Engine(f"{sys.argv[1]}/model.atm"); sp = spm.SentencePieceProcessor(model_file=f"{sys.argv[2]}/spm.model")
key = lambda s: " ".join(re.sub(r"[^\w\s']", " ", re.sub(r"\s+(n't|'s|'re|'m|'ll|'ve|'d)\b", r"\1", s).lower()).split())
def run(S, tag, beam):
    t = time.perf_counter(); H = [sp.decode([q for q in E.translate([tag] + sp.encode(x)[:200] + [3], beam) if q > 3]) for x in S]; return H, (time.perf_counter() - t) * 1000 / len(S)
bleu = lambda H, R: sacrebleu.corpus_bleu([key(h) for h in H], [[key(r) for r in R]]).score
for a in sys.argv[3:]:
    name, f = a.split("="); en, vi = (unicodedata.normalize("NFC", open(p, encoding="utf-8").read()).splitlines() for p in f.split(","))
    g1, m1 = run(en, 4, 1); g2, m2 = run(vi, 5, 1); b2, m3 = run(vi, 5, 4)
    print(f"{name} ({len(en)}): greedy en-vi {bleu(g1, vi):.2f} ({m1:.1f} ms) | greedy vi-en {bleu(g2, en):.2f} ({m2:.1f} ms) | beam 4 vi-en {bleu(b2, en):.2f} ({m3:.1f} ms) | {g1[3]!r} | {b2[3]!r}", flush=True)
