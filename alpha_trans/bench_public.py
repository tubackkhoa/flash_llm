"""Public EN<->VI models on the same test sets and with the same scoring as bench_engine.py (lower-cased words, no punctuation, contractions joined):
OPUS-MT and HPLT-v2 (CTranslate2 int8, CPU) and EnViT5, the teacher (CTranslate2, GPU). Runs on the training server.
  bench_public.py NAME=EN_FILE,VI_FILE [...]      prints greedy en-vi, greedy vi-en and beam 4 vi-en for each model and set"""
import os, re, sys, json, unicodedata, ctranslate2, sacrebleu, sentencepiece as spm
B = os.path.expanduser("~/mt/base")
key = lambda s: " ".join(re.sub(r"[^\w\s']", " ", re.sub(r"\s+(n't|'s|'re|'m|'ll|'ve|'d)\b", r"\1", s).lower()).split())
bleu = lambda H, R: sacrebleu.corpus_bleu([key(h) for h in H], [[key(r) for r in R]]).score
sets = []
for a in sys.argv[1:]:
    name, f = a.split("="); en, vi = (unicodedata.normalize("NFC", open(os.path.expanduser(p), encoding="utf-8").read()).splitlines() for p in f.split(",")); sets.append((name, en, vi))
def marian(h, ct, tag):
    s = spm.SentencePieceProcessor(model_file=f"{h}/source.spm"); t = spm.SentencePieceProcessor(model_file=f"{h}/target.spm"); tr = ctranslate2.Translator(ct, device="cpu", intra_threads=8, compute_type="int8")
    return lambda S, beam: [t.decode_pieces([q for q in r.hypotheses[0] if q != "</s>"]) for r in tr.translate_batch([tag + s.encode(x, out_type=str)[:200] + ["</s>"] for x in S], beam_size=beam, max_batch_size=32, max_decoding_length=200)]
def envit5(pre, post):
    s = spm.SentencePieceProcessor(model_file=f"{B}/hf/envit5-translation/spiece.model")
    def f(S, beam):
        H = [s.decode_pieces(r.hypotheses[0]) for r in T5.translate_batch([s.encode(pre + x, out_type=str)[:200] + ["</s>"] for x in S], beam_size=beam, max_batch_size=64, max_decoding_length=200)]
        return [x[len(post):] if x.startswith(post) else x for x in H]
    return f
T5 = ctranslate2.Translator(f"{B}/ct2/envit5", device="cuda", compute_type="float16")
M = {"OPUS-MT": (marian(f"{B}/hf/opus-mt-en-vi", f"{B}/ct2/opus-mt-en-vi", [">>vie<<"]), marian(f"{B}/hf/opus-mt-vi-en", f"{B}/ct2/opus-mt-vi-en", [])),
     "HPLT-v2": (marian(f"{B}/hf/windy-hplt-en-vi", f"{B}/hf/windy-hplt-en-vi", []), marian(f"{B}/hf/windy-hplt-vi-en", f"{B}/hf/windy-hplt-vi-en", [])),
     "EnViT5": (envit5("en: ", "vi: "), envit5("vi: ", "en: "))}
for m, (ev, ve) in M.items():
    for name, en, vi in sets:
        print(f"{m} {name} ({len(en)}): greedy en-vi {bleu(ev(en, 1), vi):.2f} | greedy vi-en {bleu(ve(vi, 1), en):.2f} | beam 4 vi-en {bleu(ve(vi, 4), en):.2f}", flush=True)
