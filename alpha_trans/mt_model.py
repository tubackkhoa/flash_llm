"""Alpha-Trans: deep-encoder / shallow-decoder Transformer for EN<->VI (one model, target tag at the start of the source).
Pre-norm, shared embedding (source, target and output), sinusoidal positions: maps 1:1 onto a CTranslate2 TransformerSpec."""
import math, torch, torch.nn as nn, torch.nn.functional as F

class Attn(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.q = nn.Linear(d, d); s.k = nn.Linear(d, d); s.v = nn.Linear(d, d); s.o = nn.Linear(d, d)
    def forward(s, x, mem=None, mask=None, causal=False):
        B, T, D = x.shape; m = x if mem is None else mem
        f = lambda t: t.view(B, -1, s.h, D // s.h).transpose(1, 2)
        y = F.scaled_dot_product_attention(f(s.q(x)), f(s.k(m)), f(s.v(m)), attn_mask=mask, is_causal=causal and mask is None)
        return s.o(y.transpose(1, 2).reshape(B, T, D))

class FFN(nn.Module):
    def __init__(s, d, ff): super().__init__(); s.a = nn.Linear(d, ff); s.b = nn.Linear(ff, d)
    def forward(s, x): return s.b(F.relu(s.a(x)))

class EncLayer(nn.Module):
    def __init__(s, d, h, ff):
        super().__init__(); s.n1 = nn.LayerNorm(d); s.att = Attn(d, h); s.n2 = nn.LayerNorm(d); s.ff = FFN(d, ff)
    def forward(s, x, mask, drop):
        x = x + drop(s.att(s.n1(x), mask=mask)); return x + drop(s.ff(s.n2(x)))

class DecLayer(nn.Module):
    def __init__(s, d, h, ff):
        super().__init__(); s.n1 = nn.LayerNorm(d); s.att = Attn(d, h); s.n2 = nn.LayerNorm(d); s.cross = Attn(d, h)
        s.n3 = nn.LayerNorm(d); s.ff = FFN(d, ff)
    def forward(s, x, mem, mem_mask, drop):
        x = x + drop(s.att(s.n1(x), causal=True)); x = x + drop(s.cross(s.n2(x), mem=mem, mask=mem_mask))
        return x + drop(s.ff(s.n3(x)))

def sinusoid(n, d):
    pos = torch.arange(n)[:, None]; div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div); return pe

class MT(nn.Module):
    def __init__(s, vocab=16000, d=512, heads=8, ff=2048, enc=8, dec=2, dec_ff=2048, dropout=0.1, max_len=256):
        super().__init__()
        s.cfg = dict(vocab=vocab, d=d, heads=heads, ff=ff, enc=enc, dec=dec, dec_ff=dec_ff, dropout=dropout, max_len=max_len)
        s.emb = nn.Embedding(vocab, d, padding_idx=0); nn.init.normal_(s.emb.weight, std=d ** -0.5)
        s.register_buffer("pe", sinusoid(max_len, d), persistent=False); s.scale = math.sqrt(d)
        s.enc = nn.ModuleList(EncLayer(d, heads, ff) for _ in range(enc)); s.enc_norm = nn.LayerNorm(d)
        s.dec = nn.ModuleList(DecLayer(d, heads, dec_ff) for _ in range(dec)); s.dec_norm = nn.LayerNorm(d)
        s.out_bias = nn.Parameter(torch.zeros(vocab)); s.drop = nn.Dropout(dropout)
    def embed(s, ids, start=0): return s.drop(s.emb(ids) * s.scale + s.pe[start:start + ids.shape[1]])
    def encode(s, src):
        mask = (src != 0)[:, None, None, :]; x = s.embed(src)
        for l in s.enc: x = l(x, mask, s.drop)
        return s.enc_norm(x), mask
    def decode(s, tgt_in, mem, mask):
        x = s.embed(tgt_in)
        for l in s.dec: x = l(x, mem, mask, s.drop)
        return F.linear(s.dec_norm(x), s.emb.weight, s.out_bias)
    def forward(s, src, tgt_in): mem, mask = s.encode(src); return s.decode(tgt_in, mem, mask)
    @torch.no_grad()
    def greedy(s, src, max_new=128, bos=2, eos=3):
        mem, mask = s.encode(src); B = src.shape[0]
        ys = torch.full((B, 1), bos, device=src.device); done = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(max_new):
            nxt = s.decode(ys, mem, mask)[:, -1].argmax(-1); nxt[done] = 0
            ys = torch.cat([ys, nxt[:, None]], 1); done |= nxt == eos
            if done.all(): break
        return ys[:, 1:]
