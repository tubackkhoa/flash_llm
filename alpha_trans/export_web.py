"""Alpha-Trans for the browser: a checkpoint becomes two int8 ONNX graphs and the tokenizer tables, which browser/worker.js
runs on ONNX Runtime Web (WebAssembly). No server takes part in translating.

    python alpha_trans/export_web.py out/alpha_trans_42m_best.pt out/alpha_trans_42m_step79k out/alpha_trans_web/model

  encoder.onnx  src [1,S]                          -> for every decoder layer the cross-attention keys and values (made once)
  decoder.onnx  one target token, its position,
                cross keys/values, self-attention
                keys/values of the tokens so far   -> next-token scores [1,V] and the self-attention keys/values grown by one
  vocab.json    SentencePiece pieces and scores (browser/tokenizer.js does the same unigram segmentation) and the model's sizes
"""
import json, math, os, sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mt_model import MT

def heads(x, h): B, T, D = x.shape; return x.view(B, T, h, D // h).transpose(1, 2)            # [B,h,T,dh]
def attend(q, k, v):
    w = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1); y = (w @ v).transpose(1, 2)
    return y.reshape(y.shape[0], y.shape[1], -1)

class Encoder(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, src):
        m = s.m; h = m.cfg["heads"]; x = m.emb(src) * m.scale + m.pe[:src.shape[1]]
        for l in m.enc:
            y = l.n1(x); x = x + l.att.o(attend(heads(l.att.q(y), h), heads(l.att.k(y), h), heads(l.att.v(y), h))); x = x + l.ff(l.n2(x))
        mem = m.enc_norm(x); out = []
        for l in m.dec: out += [heads(l.cross.k(mem), h), heads(l.cross.v(mem), h)]
        return tuple(out)

class DecoderStep(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, tok, pos, *state):
        m = s.m; h = m.cfg["heads"]; L = len(m.dec); cross, past = state[:2 * L], state[2 * L:]; new = []
        x = m.emb(tok) * m.scale + m.pe.index_select(0, pos).unsqueeze(0)
        for i, l in enumerate(m.dec):
            y = l.n1(x); k = torch.cat([past[2 * i], heads(l.att.k(y), h)], 2); v = torch.cat([past[2 * i + 1], heads(l.att.v(y), h)], 2); new += [k, v]
            x = x + l.att.o(attend(heads(l.att.q(y), h), k, v))
            x = x + l.cross.o(attend(heads(l.cross.q(l.n2(x)), h), cross[2 * i], cross[2 * i + 1]))
            x = x + l.ff(l.n3(x))
        return (torch.nn.functional.linear(m.dec_norm(x)[:, 0], m.emb.weight, m.out_bias), *new)

def main():
    ckpt, tok_dir, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
    ck = torch.load(ckpt, map_location="cpu"); c = ck["cfg"]; m = MT(**c); m.load_state_dict(ck["model"]); m.eval()
    L, h, dh = c["dec"], c["heads"], c["d"] // c["heads"]
    E, D = Encoder(m).eval(), DecoderStep(m).eval()          # eval on the wrappers too: export restores the wrapper's mode, and a training wrapper would switch dropout back on
    src = torch.tensor([[4, 100, 200, 300, 3]]); cross = E(src); past = [torch.zeros(1, h, 0, dh)] * (2 * L)
    cn = [f"c{kv}{i}" for i in range(L) for kv in "kv"]; pn = [f"p{kv}{i}" for i in range(L) for kv in "kv"]; nn_ = [f"n{kv}{i}" for i in range(L) for kv in "kv"]
    torch.onnx.export(E, (src,), f"{out}/encoder.fp32.onnx", input_names=["src"], output_names=cn, opset_version=17, dynamo=False,
                      dynamic_axes={"src": {1: "S"}, **{n: {2: "S"} for n in cn}})
    torch.onnx.export(D, (torch.tensor([[2]]), torch.tensor([0]), *cross, *past), f"{out}/decoder.fp32.onnx", input_names=["tok", "pos"] + cn + pn,
                      output_names=["logits"] + nn_, opset_version=17, dynamo=False, dynamic_axes={**{n: {2: "S"} for n in cn}, **{n: {2: "T"} for n in pn}, **{n: {2: "T1"} for n in nn_}})
    from onnxruntime.quantization import quantize_dynamic, QuantType
    for g in ("encoder", "decoder"):
        quantize_dynamic(f"{out}/{g}.fp32.onnx", f"{out}/{g}.onnx", weight_type=QuantType.QUInt8)
        print(g, "fp32 %.1f MB -> int8 %.1f MB" % (os.path.getsize(f"{out}/{g}.fp32.onnx") / 1e6, os.path.getsize(f"{out}/{g}.onnx") / 1e6), flush=True)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=f"{tok_dir}/spm.model"); n = sp.get_piece_size()
    v = {"pieces": [sp.id_to_piece(i) for i in range(n)], "scores": [sp.get_score(i) for i in range(n)], "layers": L, "heads": h, "head_dim": dh, "max_len": c["max_len"],
         "step": ck.get("step"), "params_m": round(sum(p.numel() for p in m.parameters()) / 1e6, 1)}
    old = json.load(open(f"{out}/vocab.json", encoding="utf-8")) if os.path.exists(f"{out}/vocab.json") else {}       # export_engine.py's entries stay if they are of this checkpoint
    json.dump({**(old if (old.get("step"), old.get("pieces")) == (v["step"], v["pieces"]) else {}), **v}, open(f"{out}/vocab.json", "w", encoding="utf-8"), ensure_ascii=False)
    m.eval(); check(m, sp, out, L, h, dh)
    for g in ("encoder", "decoder"): os.remove(f"{out}/{g}.fp32.onnx")
    print("files:", {f: round(os.path.getsize(f"{out}/{f}") / 1e6, 2) for f in sorted(os.listdir(out))}, "MB")

def check(m, sp, out, L, h, dh, n=200):
    """The ONNX graphs against the PyTorch model, greedy, on dialogue sentences: fp32 must match, int8 is compared."""
    import onnxruntime as ort
    test = os.environ.get("TEST_DIR", "/tmp/stt")
    if not os.path.exists(f"{test}/test_conv.en"): print("no test sentences, check skipped"); return
    S = [(4, x) for x in open(f"{test}/test_conv.en", encoding="utf-8").read().splitlines()[:n]] + [(5, x) for x in open(f"{test}/test_conv.vi", encoding="utf-8").read().splitlines()[:n]]
    def greedy(enc, dec, ids):
        cross = enc.run(None, {"src": np.array([ids], dtype=np.int64)}); past = [np.zeros((1, h, 0, dh), dtype=np.float32)] * (2 * L); tok, res = 2, []
        for pos in range(min(200, len(ids) * 2 + 10)):
            o = dec.run(None, {"tok": np.array([[tok]], dtype=np.int64), "pos": np.array([pos], dtype=np.int64), **{f"c{kv}{i}": cross[2 * i + j] for i in range(L) for j, kv in enumerate("kv")},
                               **{f"p{kv}{i}": past[2 * i + j] for i in range(L) for j, kv in enumerate("kv")}})
            tok = int(o[0][0].argmax()); past = o[1:]
            if tok == 3: break
            res.append(tok)
        return res
    ref = []
    with torch.no_grad():
        for tag, x in S:
            ids = [tag] + sp.encode(x)[:200] + [3]; o = m.greedy(torch.tensor([ids]), max_new=min(200, len(ids) * 2 + 10))[0].tolist(); ref.append(o[:o.index(3)] if 3 in o else o)
    for kind in ("fp32.", ""):
        enc, dec = (ort.InferenceSession(f"{out}/{g}.{kind}onnx", providers=["CPUExecutionProvider"]) for g in ("encoder", "decoder"))
        hyp = [greedy(enc, dec, [tag] + sp.encode(x)[:200] + [3]) for tag, x in S]
        same = sum(a == b for a, b in zip(hyp, ref)); print(f"{'fp32' if kind else 'int8'} ONNX vs PyTorch: {same}/{len(S)} sentences identical", flush=True)
        if not kind:
            for (tag, x), a, b in [(s, a, b) for s, a, b in zip(S, hyp, ref) if a != b][:4]: print("   ", x[:50], "| int8:", sp.decode(a)[:60], "| PyTorch:", sp.decode(b)[:60])

if __name__ == "__main__":
    main()
