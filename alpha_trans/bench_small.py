"""Public EN<->VI models under 100M parameters on the test sets of base_bench.py (MT_SET=conv for the 3000 film-dialogue sentences).
  bench_small.py hplt    HPLT v2 Marian base (77M per direction), the CTranslate2 int8 build published by WindyTranslate
  bench_small.py clack   CLAck/en-vi and CLAck/vi-en (Marian 82.7M, fine-tuned on ALT), PyTorch, loaded as their model cards say. Result: not usable
                         (en-vi comes out without spaces, vi-en starts with stray tokens; BLEU 0.3 / 5.2 on dialogue), so it is left out of the tables.
  bench_small.py opus    OPUS-MT (the conversion base_bench.py uses)
  bench_small.py ours    the 42M Alpha-Trans CTranslate2 build, as the speed reference on this machine
BEAM=4 for beam search. Each run also prints ms per sentence with one thread and one sentence at a time (first 300 sentences)."""
import os, re, sys, time, json, numpy as np, sentencepiece as spm, sacrebleu
D = os.path.expanduser("~/mt/data"); B = os.path.expanduser("~/mt/base"); BEAM = int(os.environ.get("BEAM", "1"))
SET = os.environ.get("MT_SET", "phomt"); f = "test_conv" if SET == "conv" else "test"
en = open(f"{D}/{f}.en", encoding="utf-8").read().splitlines(); vi = open(f"{D}/{f}.vi", encoding="utf-8").read().splitlines()
idx = np.arange(len(en)) if SET == "conv" else np.random.default_rng(0).choice(len(en), 3000, replace=False)
fix = (lambda x: re.sub(r"\s+(n't|'s|'re|'m|'ll|'ve|'d)\b", r"\1", x)) if SET == "conv" else (lambda x: x)
def score(name, d, H, note=""):
    ref = [(vi if d == "en-vi" else en)[i] for i in idx]
    if d == "vi-en": H, ref = [fix(h) for h in H], [fix(r) for r in ref]
    print(f"{name} [{SET}] beam {BEAM} {d}: BLEU {sacrebleu.corpus_bleu(H, [ref]).score:.2f} chrF {sacrebleu.corpus_chrf(H, [ref]).score:.1f} {note}| {H[0][:70]!r}", flush=True)
def ct2_run(name, d, ctdir, enc, dec):
    import ctranslate2
    src = en if d == "en-vi" else vi; S = [enc(src[i]) for i in idx]
    tr = ctranslate2.Translator(ctdir, device="cpu", intra_threads=8, compute_type="int8")
    R = tr.translate_batch(S, beam_size=BEAM, max_batch_size=32, max_decoding_length=200)
    one = ctranslate2.Translator(ctdir, device="cpu", intra_threads=1, inter_threads=1, compute_type="int8")
    for s in S[:20]: one.translate_batch([s], beam_size=BEAM, max_decoding_length=200)
    t = time.time()
    for s in S[:300]: one.translate_batch([s], beam_size=BEAM, max_decoding_length=200)
    score(name, d, [dec(r.hypotheses[0]) for r in R], f"| {(time.time() - t) / 300 * 1000:.1f} ms/sentence, 1 thread ")
def marian(name, d, h, ctdir, tag=()):
    s = spm.SentencePieceProcessor(model_file=f"{h}/source.spm"); t = spm.SentencePieceProcessor(model_file=f"{h}/target.spm")
    ct2_run(name, d, ctdir, lambda x: list(tag) + s.encode(x, out_type=str)[:200] + ["</s>"], lambda p: t.decode_pieces([q for q in p if q != "</s>"]))
which = sys.argv[1]
if which == "hplt":
    from huggingface_hub import snapshot_download
    for d in ("en-vi", "vi-en"):
        h = snapshot_download(f"WindyTranslate/translate-windy-hplt-{d}", local_dir=f"{B}/hf/windy-hplt-{d}"); marian("HPLT-v2", d, h, h)
elif which == "opus":
    for d in ("en-vi", "vi-en"): marian("OPUS-MT", d, f"{B}/hf/opus-mt-{d}", f"{B}/ct2/opus-mt-{d}", [">>vie<<"] if d == "en-vi" else [])
elif which == "ours":
    s = spm.SentencePieceProcessor(model_file=f"{D}/spm.model")
    for d, tag in (("en-vi", ">>vi<<"), ("vi-en", ">>en<<")):
        ct2_run("Alpha-Trans-42M-ct2", d, os.path.expanduser("~/mt/ct2/mt42_final"), lambda x: [tag] + s.encode(x, out_type=str)[:200] + ["</s>"], lambda p: s.decode_pieces([q for q in p if q != "</s>"]))
elif which == "clack":
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    for d in ("en-vi", "vi-en"):
        m = AutoModelForSeq2SeqLM.from_pretrained(f"CLAck/{d}").cuda().eval(); tok = AutoTokenizer.from_pretrained(f"CLAck/{d}"); tin = tok
        if d == "en-vi": tin = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-zh"); tin.add_tokens(["<2zh>", "<2vi>"], special_tokens=True)
        print(f"CLAck/{d} params {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M", flush=True)
        src = en if d == "en-vi" else vi; order = sorted(idx, key=lambda i: len(src[i])); hyp = {}
        for k in range(0, len(order), 64):
            ii = order[k:k + 64]; x = tin(["<2vi> " + src[i] for i in ii], return_tensors="pt", padding=True, truncation=True, max_length=200).to("cuda")
            with torch.no_grad(): out = m.generate(**x, max_new_tokens=200, num_beams=BEAM, do_sample=False)
            for i, o in zip(ii, out): hyp[i] = tok.decode(o, skip_special_tokens=True)
        score("CLAck", d, [hyp[i] for i in idx])
