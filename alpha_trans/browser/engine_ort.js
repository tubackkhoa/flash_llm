// The same model on ONNX Runtime Web (the two int8 graphs from export_web.py): kept to compare with the own engine.
import * as ort from "../ort/ort.wasm.min.mjs";
import { BOS, EOS } from "./tokenizer.js";
ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL("../ort/", import.meta.url).href;

export async function load(cfg, base, progress) {
  const res = await Promise.all(["encoder.onnx", "decoder.onnx"].map(f => fetch(base + f))); let loaded = 0, last = 0;
  for (const r of res) if (!r.ok) throw new Error(r.url + ": " + r.status);
  const total = res.reduce((s, r) => s + (+r.headers.get("Content-Length") || 0), 0);
  const [e, d] = await Promise.all(res.map(async r => { const parts = [], reader = r.body.getReader();
    for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); loaded += value.length; if (loaded - last > 1e6) { last = loaded; progress(loaded, total); } }
    const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0)); let at = 0; for (const p of parts) { out.set(p, at); at += p.length; } return out; }));
  const opt = { executionProviders: ["wasm"], graphOptimizationLevel: "all" }, enc = await ort.InferenceSession.create(e, opt), dec = await ort.InferenceSession.create(d, opt), L = cfg.layers;
  const names = p => Array.from({ length: 2 * L }, (_, i) => p + "kv"[i % 2] + (i >> 1)), cn = names("c"), pn = names("p"), nn = names("n");
  const empty = pn.map(() => new ort.Tensor("float32", new Float32Array(0), [1, cfg.heads, 0, cfg.head_dim])), int64 = (a, dims) => new ort.Tensor("int64", BigInt64Array.from(a, BigInt), dims);
  async function encode(ids) { const o = await enc.run({ src: int64(ids, [1, ids.length]) }), c = {}; for (const n of cn) c[n] = o[n]; return c; }
  async function step(token, pos, cross, past) { const feed = { tok: int64([token], [1, 1]), pos: int64([pos], [1]), ...cross }; pn.forEach((n, i) => feed[n] = past[i]);
    const o = await dec.run(feed); return { logits: o.logits.data, past: nn.map(n => o[n]) }; }
  async function greedy(ids, limit) { const cross = await encode(ids), out = []; let past = empty, token = BOS;
    for (let pos = 0; pos < limit; pos++) { const o = await step(token, pos, cross, past); past = o.past; let best = 0;
      for (let i = 1; i < o.logits.length; i++) if (o.logits[i] > o.logits[best]) best = i;
      if (best === EOS) break; out.push(token = best); }
    return out; }
  // Beam search, as in the own engine: a finished hypothesis is scored by its log probability per token; it stops when `width` have finished.
  async function beam(ids, width, limit) { const cross = await encode(ids), done = []; let live = [{ out: [], score: 0, past: empty, last: BOS }];
    for (let pos = 0; pos < limit && live.length && done.length < width; pos++) { const cand = [];
      for (const h of live) { const o = await step(h.last, pos, cross, h.past), x = o.logits; let max = -Infinity, sum = 0;
        for (let i = 0; i < x.length; i++) if (x[i] > max) max = x[i];
        for (let i = 0; i < x.length; i++) sum += Math.exp(x[i] - max);
        const norm = max + Math.log(sum), top = [];
        for (let i = 0; i < x.length; i++) if (top.length < width || x[i] > x[top[top.length - 1]]) { top.push(i); top.sort((a, b) => x[b] - x[a]); if (top.length > width) top.pop(); }
        for (const i of top) cand.push({ h, token: i, score: h.score + x[i] - norm, past: o.past }); }
      cand.sort((a, b) => b.score - a.score); live = [];
      for (const c of cand.slice(0, width)) { if (c.token === EOS) done.push({ out: c.h.out, score: c.score / (c.h.out.length + 1) }); else live.push({ out: [...c.h.out, c.token], score: c.score, past: c.past, last: c.token }); } }
    return done.length ? done.sort((a, b) => b.score - a.score)[0].out : live.length ? live[0].out : []; }
  return { name: "ONNX Runtime Web " + (ort.env.versions?.web || ""), mb: (e.length + d.length) / 1e6, run: (ids, width, limit) => width > 1 ? beam(ids, width, limit) : greedy(ids, limit) };
}
