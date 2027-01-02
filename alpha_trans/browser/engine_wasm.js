// The Alpha-Trans engine (engine/alpha_trans.c as WebAssembly, a few tens of KB) with a model.atm file from export_engine.py.
// The file is streamed straight into the engine's memory, so the model is held once.
export async function load(cfg, base, progress) {
  const bin = await (await fetch(new URL("alpha_trans.wasm", import.meta.url))).arrayBuffer(), X = (await WebAssembly.instantiate(bin, {})).instance.exports;
  const r = await fetch(base + cfg.model, { cache: "no-cache" });      // unchanged: the server says so and the stored copy is used if (!r.ok) throw new Error(cfg.model + ": " + r.status);
  const total = cfg.bytes, ptr = X.at_alloc(total) >>> 0, reader = r.body.getReader(); if (!ptr) throw new Error("không đủ bộ nhớ cho model"); let at = 0, last = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break;
    if (at + value.length > total) throw new Error("model file is larger than vocab.json says");
    new Uint8Array(X.memory.buffer, ptr + at, value.length).set(value); at += value.length; if (at - last > 1e6) { last = at; progress(at, total); } }
  if (at !== total) throw new Error("model file is incomplete"); const rc = X.at_load(ptr, total); if (rc) throw new Error("the engine cannot read this model (" + rc + ")");
  const src = X.at_src() >>> 0, out = X.at_out() >>> 0;
  return { name: "engine riêng " + Math.round(bin.byteLength / 1024) + " KB (WebAssembly)", mb: total / 1e6,
    run(ids, width, limit) {                                            // the memory may have grown: fresh views every time
      new Int32Array(X.memory.buffer, src, ids.length).set(ids); const n = X.at_translate(ids.length, width, limit);
      if (n < 0) throw new Error("engine: translation failed"); return Array.from(new Int32Array(X.memory.buffer, out, n)); } };
}
