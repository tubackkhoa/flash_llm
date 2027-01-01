"""Public EN<->VI baselines on the same 3000 PhoMT test sentences as train_mt.py's final test (greedy, CPU int8 unless noted)."""
import os, sys, time, json, numpy as np, sentencepiece as spm, sacrebleu
D = os.path.expanduser("~/mt/data"); B = os.path.expanduser("~/mt/base")
def load_test():
    """MT_SET=phomt (default): 3000 random PhoMT test sentences, all domains. MT_SET=conv: the 3000 held-out film-dialogue sentences
    (make_conv.py). For conv, English is compared after joining split contractions ("do n't" -> "don't") on both sides, so a system
    that writes normal English is not marked down against the subtitle-style references."""
    import re
    s = os.environ.get("MT_SET", "phomt"); f = "test_conv" if s == "conv" else "test"
    en = open(f"{D}/{f}.en", encoding="utf-8").read().splitlines(); vi = open(f"{D}/{f}.vi", encoding="utf-8").read().splitlines()
    idx = np.arange(len(en)) if s == "conv" else np.random.default_rng(0).choice(len(en), 3000, replace=False)
    fix = (lambda x: re.sub(r"\s+(n't|'s|'re|'m|'ll|'ve|'d)\b", r"\1", x)) if s == "conv" else (lambda x: x)
    return s, en, vi, idx, fix
SET, en, vi, idx, fix = load_test()
def score(name, d, H, dt):
    ref = [(vi if d == "en-vi" else en)[i] for i in idx]
    if d == "vi-en": H, ref = [fix(h) for h in H], [fix(r) for r in ref]
    print(f"{name} [{SET}] {d}: BLEU {sacrebleu.corpus_bleu(H, [ref]).score:.2f} chrF {sacrebleu.corpus_chrf(H, [ref]).score:.1f} | {len(H) / dt:.0f} sent/s | {H[0][:80]!r}", flush=True)
def ct2_run(name, d, ctdir, enc, dec, prefix=None, threads=8):
    import ctranslate2
    tr = ctranslate2.Translator(ctdir, device="cpu", intra_threads=threads)
    src = en if d == "en-vi" else vi; S = [enc(src[i]) for i in idx]
    t = time.time(); R = tr.translate_batch(S, beam_size=1, max_batch_size=32, max_decoding_length=200, target_prefix=[prefix] * len(S) if prefix else None)
    score(name, d, [dec(r.hypotheses[0][len(prefix or []):]) for r in R], time.time() - t)
which = sys.argv[1]
if which == "opus":
    for d in ("en-vi", "vi-en"):
        h = f"{B}/hf/opus-mt-{d}"; s = spm.SentencePieceProcessor(model_file=f"{h}/source.spm"); t = spm.SentencePieceProcessor(model_file=f"{h}/target.spm")
        print("opus", d, "language tags in vocab:", [k for k in json.load(open(f"{h}/vocab.json")) if k.startswith(">>")][:8])
        ct2_run("OPUS-MT", d, f"{B}/ct2/opus-mt-{d}", lambda x: ([">>vie<<"] if d == "en-vi" else []) + s.encode(x, out_type=str)[:200] + ["</s>"], lambda p: t.decode_pieces([q for q in p if q != "</s>"]))
elif which == "nllb":
    s = spm.SentencePieceProcessor(model_file=f"{B}/hf/nllb-200-distilled-600M/sentencepiece.bpe.model")
    for d, a, b in (("en-vi", "eng_Latn", "vie_Latn"), ("vi-en", "vie_Latn", "eng_Latn")):
        ct2_run("NLLB-600M", d, f"{B}/ct2/nllb-200-distilled-600M", lambda x: [a] + s.encode(x, out_type=str)[:200] + ["</s>"], lambda p: s.decode_pieces([q for q in p if q != "</s>"]), prefix=[b])
elif which == "envit5":   # the tokenizer does not load in this transformers version: sentencepiece ids directly, PyTorch on GPU
    import torch, transformers
    h = f"{B}/hf/envit5-translation"; s = spm.SentencePieceProcessor(model_file=f"{h}/spiece.model")
    dev = os.environ.get("DEVICE", "cuda"); m = transformers.T5ForConditionalGeneration.from_pretrained(h, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    print("envit5 params %.0fM" % (sum(p.numel() for p in m.parameters()) / 1e6))
    for d, a, b in (("en-vi", "en: ", "vi: "), ("vi-en", "vi: ", "en: ")):
        src = en if d == "en-vi" else vi; order = sorted(idx, key=lambda i: len(src[i])); hyp = {}; t = time.time()
        for k in range(0, len(order), 32):
            ii = order[k:k + 32]; rows = [s.encode(a + src[i])[:200] + [1] for i in ii]; L = max(map(len, rows))
            x = torch.tensor([r + [0] * (L - len(r)) for r in rows]).to(dev)
            with torch.no_grad(): out = m.generate(input_ids=x, attention_mask=(x != 0).long(), max_new_tokens=200, num_beams=1, do_sample=False)
            for i, o in zip(ii, out.tolist()):
                o = [q for q in o if q > 1 and q < s.get_piece_size()]; txt = s.decode(o); hyp[i] = txt[len(b):] if txt.startswith(b) else txt
        score("EnViT5", d, [hyp[i] for i in idx], time.time() - t)
elif which == "envit5ct2":   # the CTranslate2 conversion from conv_envit5.py; DEVICE=cuda for the GPU
    import ctranslate2
    s = spm.SentencePieceProcessor(model_file=f"{B}/hf/envit5-translation/spiece.model"); dev = os.environ.get("DEVICE", "cpu")
    tr = ctranslate2.Translator(f"{B}/ct2/envit5", device=dev, intra_threads=8, compute_type="float16" if dev == "cuda" else "int8_float32")
    for d, a, b in (("en-vi", "en: ", "vi: "), ("vi-en", "vi: ", "en: ")):
        src = en if d == "en-vi" else vi; S = [s.encode(a + src[i], out_type=str)[:200] + ["</s>"] for i in idx]
        t = time.time(); R = tr.translate_batch(S, beam_size=1, max_batch_size=int(os.environ.get("BATCH", "32")), max_decoding_length=200); dt = time.time() - t
        H = [s.decode_pieces(r.hypotheses[0]) for r in R]
        score("EnViT5-ct2-" + dev, d, [x[len(b):] if x.startswith(b) else x for x in H], dt)
