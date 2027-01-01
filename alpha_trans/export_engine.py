"""A checkpoint as one file for the Alpha-Trans engine (engine/alpha_trans.c), which runs it in the browser and on devices.

    python alpha_trans/export_engine.py CKPT.pt TOKENIZER_DIR OUT_DIR          # OUT_DIR/model.atm and OUT_DIR/vocab.json
    BITS=4 python alpha_trans/export_engine.py ...                             # 4-bit weights (for a checkpoint fine-tuned with --qat 4)
    python alpha_trans/export_engine.py check OUT_DIR CKPT.pt TOKENIZER_DIR [N]  # the native engine against PyTorch and the references

model.atm (little endian): 16 x uint32 header ("ATM1", vocab, d, heads, encoder ff, decoder ff, encoder layers, decoder
layers, max length), then the matrices in the order the engine reads them. A matrix [out, in] is stored as
float32 scale[out], float32 bias[out], int8 weights[out * in]: weight = int8 * scale of its row. With 4 bits (header word 9 = 4):
float32 bias[out], float16 scale[out * in / 32] (one per row and group of 32 inputs), then per group 16 bytes, byte k = (input k + 8)
| (input k + 16 + 8) << 4, values -7..7 (train_student.py's fq_w). The embedding is stored once (it is also the output layer, with
the output bias as its bias). Every part is padded to 4 bytes. vocab.json is for browser/tokenizer.js.
"""
import ctypes, json, os, re, struct, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mt_model import MT
HERE = os.path.dirname(os.path.abspath(__file__))

def load(ckpt):
    ck = torch.load(ckpt, map_location="cpu"); m = MT(**ck["cfg"]); m.load_state_dict(ck["model"]); return m.eval(), ck

def export(ckpt, tok_dir, out):
    import sentencepiece as spm
    os.makedirs(out, exist_ok=True); m, ck = load(ckpt); c = ck["cfg"]; sd = {k: v.float().numpy() for k, v in m.state_dict().items()}; parts = []
    bits = int(os.environ.get("BITS", "8"))
    def lin(w, b):
        if bits == 4: return lin4(w, b)
        w = w.astype(np.float32); top = np.abs(w).max(1); s = np.where(top > 0, top / 127, 1).astype(np.float32)
        q = np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8).tobytes(); parts.extend([s.tobytes(), b.astype(np.float32).tobytes(), q + b"\0" * (-len(q) % 4)])
    def lin4(w, b):
        g = w.astype(np.float32).reshape(w.shape[0], -1, 32); top = np.abs(g).max(-1); s = np.where(top > 0, top / 7, 1).astype(np.float32)
        q = (np.clip(np.rint(g / s[..., None]), -7, 7) + 8).astype(np.uint8); packed = (q[..., :16] | (q[..., 16:] << 4)).astype(np.uint8).tobytes()
        h = s.astype(np.float16).tobytes(); parts.extend([b.astype(np.float32).tobytes(), h + b"\0" * (-len(h) % 4), packed])
    def norm(p): parts.extend([sd[p + ".weight"].astype(np.float32).tobytes(), sd[p + ".bias"].astype(np.float32).tobytes()])
    def att(p):
        for n in "qkvo": lin(sd[f"{p}.{n}.weight"], sd[f"{p}.{n}.bias"])
    def ffn(p): lin(sd[p + ".a.weight"], sd[p + ".a.bias"]); lin(sd[p + ".b.weight"], sd[p + ".b.bias"])
    parts.append(struct.pack("<16I", 0x314D5441, c["vocab"], c["d"], c["heads"], c["ff"], c["dec_ff"], c["enc"], c["dec"], c["max_len"], 4 if bits == 4 else 0, *[0] * 6))
    lin(sd["emb.weight"], sd["out_bias"])
    for i in range(c["enc"]): norm(f"enc.{i}.n1"); att(f"enc.{i}.att"); norm(f"enc.{i}.n2"); ffn(f"enc.{i}.ff")
    norm("enc_norm")
    for i in range(c["dec"]): norm(f"dec.{i}.n1"); att(f"dec.{i}.att"); norm(f"dec.{i}.n2"); att(f"dec.{i}.cross"); norm(f"dec.{i}.n3"); ffn(f"dec.{i}.ff")
    norm("dec_norm")
    blob = b"".join(parts); open(f"{out}/model.atm", "wb").write(blob)
    sp = spm.SentencePieceProcessor(model_file=f"{tok_dir}/spm.model"); n = sp.get_piece_size(); assert n == c["vocab"]
    v = {"pieces": [sp.id_to_piece(i) for i in range(n)], "scores": [sp.get_score(i) for i in range(n)], "model": "model.atm", "bytes": len(blob),
         "step": ck.get("step"), "params_m": round(sum(p.numel() for p in m.parameters()) / 1e6, 1), **({"bits": 4} if bits == 4 else {})}
    old = json.load(open(f"{out}/vocab.json", encoding="utf-8")) if os.path.exists(f"{out}/vocab.json") else {}       # export_web.py's entries stay if they are of this checkpoint
    json.dump({**(old if (old.get("step"), old.get("pieces")) == (v["step"], v["pieces"]) else {}), **v}, open(f"{out}/vocab.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{out}/model.atm: {len(blob) / 1e6:.1f} MB, step {ck.get('step')}, {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M parameters")

class Engine:
    """The native build of the engine (engine/build.sh), for tests."""
    def __init__(s, model, lib=f"{HERE}/engine/build/libalpha_trans.so"):
        s.lib = ctypes.CDLL(lib); s.lib.at_alloc.restype = ctypes.c_void_p; s.lib.at_alloc.argtypes = [ctypes.c_uint32]; s.lib.at_load.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        for f in (s.lib.at_src, s.lib.at_out): f.restype = ctypes.POINTER(ctypes.c_int32)
        blob = open(model, "rb").read(); p = s.lib.at_alloc(len(blob)); ctypes.memmove(p, blob, len(blob)); r = s.lib.at_load(p, len(blob)); assert r == 0, f"at_load: {r}"
        s.src, s.out = s.lib.at_src(), s.lib.at_out()
    def translate(s, ids, beam=1):
        for i, t in enumerate(ids): s.src[i] = t
        n = s.lib.at_translate(len(ids), beam, min(200, len(ids) * 2 + 10)); assert n >= 0; return [s.out[i] for i in range(n)]

def check(out, ckpt, tok_dir, n=300):
    import sentencepiece as spm
    test = os.environ.get("TEST_DIR", "/tmp/stt"); sp = spm.SentencePieceProcessor(model_file=f"{tok_dir}/spm.model"); m, _ = load(ckpt); E = Engine(f"{out}/model.atm")
    en = open(f"{test}/test_conv.en", encoding="utf-8").read().splitlines()[:n]; vi = open(f"{test}/test_conv.vi", encoding="utf-8").read().splitlines()[:n]
    try: import sacrebleu
    except ImportError: sacrebleu = None
    join = lambda s: re.sub(r"\s+(n't|'s|'m|'re|'ve|'ll|'d)\b", r"\1", s)
    for name, tag, S, R in (("en-vi", 4, en, vi), ("vi-en", 5, vi, en)):
        ids = [[tag] + sp.encode(x)[:200] + [3] for x in S]; t = time.perf_counter(); a = [E.translate(x) for x in ids]; ms = (time.perf_counter() - t) * 1000 / len(S)
        b4 = [E.translate(x, 4) for x in ids[:100]]
        with torch.no_grad(): b = [m.greedy(torch.tensor([x]), max_new=min(200, len(x) * 2 + 10))[0].tolist() for x in ids]
        b = [x[:x.index(3)] if 3 in x else x for x in b]; line = f"{name}: engine greedy = PyTorch float32 greedy in {sum(x == y for x, y in zip(a, b))}/{len(S)} sentences | native engine {ms:.1f} ms per sentence (1 thread)"
        if sacrebleu:
            f = (lambda L: [join(sp.decode(x)) for x in L]) if name == "vi-en" else (lambda L: [sp.decode(x) for x in L]); R2 = [join(x) for x in R] if name == "vi-en" else R
            line += f" | BLEU engine {sacrebleu.corpus_bleu(f(a), [R2]).score:.2f}, PyTorch {sacrebleu.corpus_bleu(f(b), [R2]).score:.2f} | first 100: greedy {sacrebleu.corpus_bleu(f(a[:100]), [R2[:100]]).score:.2f}, beam 4 {sacrebleu.corpus_bleu(f(b4), [R2[:100]]).score:.2f}"
        print(line, flush=True)
        for x, p, q in [(x, p, q) for x, p, q in zip(S, a, b) if p != q][:2]: print("    ", x[:44], "| engine:", sp.decode(p)[:56], "| PyTorch:", sp.decode(q)[:56])

if __name__ == "__main__":
    if sys.argv[1] == "check": check(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 300)
    else: export(*sys.argv[1:4])
