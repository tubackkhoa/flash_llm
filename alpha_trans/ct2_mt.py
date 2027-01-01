"""Alpha-Trans on CPU through CTranslate2.
  ct2_mt.py convert CKPT OUTDIR [int8|int8_float32|float32]   checkpoint -> CTranslate2 model directory
  ct2_mt.py bench OUTDIR [N=3000] [THREADS=4] [BEAM=1]          BLEU/chrF on the PhoMT test subset + CPU speed"""
import os, sys, time, math, shutil, numpy as np, sentencepiece as spm

D = os.path.expanduser("~/mt/data")
sp = spm.SentencePieceProcessor(model_file=f"{D}/spm.model")
PIECES = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
UNK, BOS, EOS, VI_TAG, EN_TAG = PIECES[1], PIECES[2], PIECES[3], PIECES[4], PIECES[5]

def sinusoid(n, d):
    pos = np.arange(n)[:, None]; div = np.exp(np.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = np.zeros((n, d), dtype=np.float32); pe[:, 0::2] = np.sin(pos * div); pe[:, 1::2] = np.cos(pos * div); return pe

def convert(ckpt, out, quant="int8"):
    import torch, ctranslate2
    from ctranslate2.specs import transformer_spec as ts, common_spec as cs
    ck = torch.load(ckpt, map_location="cpu"); c = ck["cfg"]
    sd = {k.replace("_orig_mod.", ""): v.float().numpy() for k, v in ck["model"].items()}
    spec = ts.TransformerSpec.from_config((c["enc"], c["dec"]), c["heads"], pre_norm=True, activation=cs.Activation.RELU)
    def lin(s, w, b): s.weight = w; s.bias = b
    def norm(s, p): s.gamma = sd[p + ".weight"]; s.beta = sd[p + ".bias"]
    def cat(p, names, kind): return np.concatenate([sd[f"{p}.{n}.{kind}"] for n in names])
    def self_att(s, p, n):
        norm(s.layer_norm, n); lin(s.linear[0], cat(p, "qkv", "weight"), cat(p, "qkv", "bias")); lin(s.linear[1], sd[p + ".o.weight"], sd[p + ".o.bias"])
    def cross_att(s, p, n):
        norm(s.layer_norm, n); lin(s.linear[0], sd[p + ".q.weight"], sd[p + ".q.bias"])
        lin(s.linear[1], cat(p, "kv", "weight"), cat(p, "kv", "bias")); lin(s.linear[2], sd[p + ".o.weight"], sd[p + ".o.bias"])
    def ffn(s, p, n):
        norm(s.layer_norm, n); lin(s.linear_0, sd[p + ".a.weight"], sd[p + ".a.bias"]); lin(s.linear_1, sd[p + ".b.weight"], sd[p + ".b.bias"])
    emb, pe = sd["emb.weight"], sinusoid(1024, c["d"])
    e = spec.encoder; e.embeddings[0].weight = emb; e.position_encodings.encodings = pe; norm(e.layer_norm, "enc_norm")
    for i, l in enumerate(e.layer):
        self_att(l.self_attention, f"enc.{i}.att", f"enc.{i}.n1"); ffn(l.ffn, f"enc.{i}.ff", f"enc.{i}.n2")
    d = spec.decoder; d.embeddings.weight = emb; d.position_encodings.encodings = pe; norm(d.layer_norm, "dec_norm")
    lin(d.projection, emb, sd["out_bias"])
    for i, l in enumerate(d.layer):
        self_att(l.self_attention, f"dec.{i}.att", f"dec.{i}.n1"); cross_att(l.attention, f"dec.{i}.cross", f"dec.{i}.n2"); ffn(l.ffn, f"dec.{i}.ff", f"dec.{i}.n3")
    spec.register_source_vocabulary(PIECES); spec.register_target_vocabulary(PIECES)
    spec.config.unk_token, spec.config.bos_token, spec.config.eos_token = UNK, BOS, EOS
    spec.config.decoder_start_token = BOS; spec.config.add_source_bos = False; spec.config.add_source_eos = False
    spec.validate(); spec.optimize(quantization=None if quant == "float32" else quant)
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out); spec.save(out); shutil.copy(f"{D}/spm.model", out)
    if os.path.exists(f"{D}/lid.json"): shutil.copy(f"{D}/lid.json", out)       # language guesser for web.py (make_lid.py)
    size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 1e6
    print(f"converted {ckpt} -> {out} ({quant}), step {ck.get('step')}, {size:.1f} MB on disk", flush=True)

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

def src_tokens(text, tag): return [tag] + sp.encode(text, out_type=str)[:200] + [EOS]
def detok(toks): return sp.decode_pieces([t for t in toks if t not in (UNK, BOS, EOS, VI_TAG, EN_TAG, PIECES[0])])

def bench(out, n=3000, threads=4, beam=1):
    import ctranslate2, sacrebleu
    name_set, en, vi, idx, fix = load_test(); idx = idx[:n]
    tr = ctranslate2.Translator(out, device="cpu", inter_threads=1, intra_threads=threads)
    print(f"{out} [{name_set}]: compute_type {tr.compute_type}, {threads} threads, beam {beam}", flush=True)
    for name, src, ref, tag in (("en-vi", en, vi, VI_TAG), ("vi-en", vi, en, EN_TAG)):
        S = [src_tokens(src[i], tag) for i in idx]
        t = time.time(); R = tr.translate_batch(S, beam_size=beam, max_batch_size=32, batch_type="examples", max_decoding_length=200); dt = time.time() - t
        H = [detok(r.hypotheses[0]) for r in R]; ntok = sum(len(r.hypotheses[0]) for r in R)
        Hs, Rs = ([fix(h) for h in H], [fix(ref[i]) for i in idx]) if name == "vi-en" else (H, [ref[i] for i in idx])
        b = sacrebleu.corpus_bleu(Hs, [Rs]).score; c = sacrebleu.corpus_chrf(Hs, [Rs]).score
        print(f"  {name}: BLEU {b:.2f} chrF {c:.1f} | batch 32: {len(S) / dt:.0f} sent/s, {ntok / dt:.0f} tok/s", flush=True)
        # one sentence at a time, as a voice device would call it
        short = [s for s in S if len(s) <= 22][:200]; lat = []
        for s in short:
            t = time.time(); tr.translate_batch([s], beam_size=beam, max_decoding_length=200); lat.append((time.time() - t) * 1000)
        lat.sort(); print(f"  {name}: single short sentence (<=20 tokens, {len(short)} samples): median {lat[len(lat) // 2]:.1f} ms, p95 {lat[int(len(lat) * .95)]:.1f} ms", flush=True)
        print(f"     e.g. {src[idx[0]][:70]!r} -> {H[0][:70]!r}", flush=True)

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "convert": convert(a[1], a[2], *(a[3:4]))
    else: bench(a[1], *(int(x) for x in a[2:5]))
