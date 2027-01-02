// Alpha-Trans in the browser, in a worker so that the page stays responsive. Nothing leaves the device.
//   page -> worker  {type:"init",model,engine}                      worker -> page  {type:"progress",loaded,total} ... {type:"ready",info}
//   page -> worker  {type:"translate",id,text,direction,beam}       worker -> page  {type:"result",id,text,direction,ms,tokens,sentences}
// model is the address of the model's folder (vocab.json and the model file). direction is "envi" or "vien"; beam is 1
// (greedy) or the beam width. To change the model the page ends this worker and starts a new one. engine "ort" asks for ONNX Runtime Web (if the site
// has those files); otherwise the own engine runs model.atm, and ONNX Runtime is not loaded at all.
import { Tokenizer, sentences, EOS, TAG } from "./tokenizer.js";
let tok, engine;

async function init(MODEL, want) {
  const t = performance.now(), cfg = await (await fetch(MODEL + "vocab.json", { cache: "no-cache" })).json(); tok = new Tokenizer(cfg.pieces, cfg.scores);
  const ort = cfg.layers && (want === "ort" || !cfg.model), mod = await import(ort ? "./engine_ort.js" : "./engine_wasm.js");
  engine = await mod.load(cfg, MODEL, (loaded, total) => postMessage({ type: "progress", loaded, total }));
  const load = performance.now() - t; await translate("Hello.", "envi", 1);                       // first run: memory and code warm up
  postMessage({ type: "ready", info: { params_m: cfg.params_m, step: cfg.step, vocab: cfg.pieces.length, mb: engine.mb, load_ms: Math.round(load), runtime: engine.name, threads: 1 } });
}

async function translate(text, direction, width) {
  const parts = sentences(text); if (!parts.length) return { text: "", direction, ms: 0, tokens: 0, sentences: 0 };
  const t = performance.now(), out = []; let tokens = 0;
  for (const p of parts) {
    const ids = [TAG[direction], ...tok.encode(p).slice(0, 200), EOS], o = await engine.run(ids, width, Math.min(200, ids.length * 2 + 10));
    tokens += o.length + 1; out.push(tok.decode(o));
  }
  return { text: out.join(text.includes("\n") ? "\n" : " "), direction, ms: Math.round((performance.now() - t) * 10) / 10, tokens, sentences: parts.length };
}

let queue = Promise.resolve();                                           // one job at a time, in the order they arrive
onmessage = e => {
  const m = e.data;
  if (m.type === "init") queue = queue.then(() => init(m.model, m.engine)).catch(err => postMessage({ type: "error", message: String(err.message || err) }));
  if (m.type === "translate") queue = queue.then(async () => postMessage({ type: "result", id: m.id, ...(await translate(m.text, m.direction in TAG ? m.direction : "envi", m.beam > 1 ? m.beam : 1)) }))
    .catch(err => postMessage({ type: "error", id: m.id, message: String(err.message || err) }));
};
