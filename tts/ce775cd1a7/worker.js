// Runs phonemizer + model off the main thread and streams audio back.
// Everything the first sentence needs starts downloading at once.
const bytes = async (url) => {
  const res = await fetch(new URL(url, import.meta.url));
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
};
const g2p = import("./vi_g2p.js");
g2p.catch(() => {}); // boot() reports it

// Phonemes sent ahead of each piece. The text encoder looks 8 ahead (4 passes of 2) and the frame
// decoder a few more; with fewer, a piece is spoken without the context the model was trained
// with and words come out less clearly. The model skips frame work for phonemes this far ahead.
const LOOKAHEAD = 16;
let engine, vocab;
const voices = {}, models = {};
let current = 0, loaded;

// Each model has its own folder: the file and the voices made for it. Fetched when first chosen.
const loadModel = (dir) => (models[dir] ??= bytes(`./model/${dir}/model.ctts`).catch((e) => { delete models[dir]; throw e; }));
async function useModel(dir) {
  const file = await loadModel(dir);
  return () => {
    if (loaded === dir) return;
    engine.loadModel(file);
    engine.setWindows(60, 122); // the context the model was trained with
    loaded = dir;
  };
}

// A tiny module with one f32x4.relaxed_madd: valid only where the browser has relaxed SIMD, which the faster engine needs.
const RELAXED = WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 19, 1, 17, 0,
  65, 0, 253, 15, 65, 0, 253, 15, 65, 0, 253, 15, 253, 133, 2, 11]));

async function boot(dir) {
  const file = `./vendor/engine/flash_engine${RELAXED ? "_fma" : ""}`, wasm = bytes(`${file}.wasm`), model = loadModel(dir);
  const [{ default: create }, { ChotuWasm }, , v] = await Promise.all([
    import(`${file}.mjs`),
    import("./vendor/engine/chotu_wasm.js"),
    g2p.then((m) => m.loadG2p()),
    fetch(new URL("./model/vocab.json", import.meta.url)).then((r) => r.json()),
    wasm, model, // so a failed download is reported here
  ]);
  vocab = v;
  engine = await ChotuWasm.create(create, await model, null, { wasmBinary: await wasm });
  engine.setWindows(60, 122);
  loaded = dir;
}

const loadVoice = (dir, id) => (voices[`${dir}/${id}`] ??= bytes(`./model/${dir}/voices/${id}.bin`));

const spoken = (s) => /[\p{L}\p{N}]/u.test(s);
const splitVi = (t) => // 1.000 is one number
  (t.replace(/(\d)\.(?=\d)/g, "$1").match(/[^.!?…\n]+[.!?…]*/gu) ?? []).map((s) => s.trim()).filter(spoken);
// 3.14 and Dr. Smith stay in one piece.
const splitEn = (t) =>
  t.replace(/\b(Mr|Mrs|Ms|Dr|St|Jr|Sr|vs|No|Prof)\.\s+/g, "$1.\u0000").split(/(?<=[.!?…]["')”’]*)\s+|\n+/u)
    .map((s) => s.replace(/\u0000/g, " ").trim()).filter(spoken);

async function speak({ job, text, model, voice, style }) {
  const { phonesOf, isEnglishVoice, toIds } = await g2p;
  const t0 = performance.now();
  const [switchModel, vec] = await Promise.all([useModel(model), loadVoice(model, voice)]);
  let first = null, samples = 0, compute = 0;
  const phonesOut = [];
  for (const sentence of (isEnglishVoice(voice) ? splitEn : splitVi)(text)) {
    const phones = await phonesOf(sentence, voice);
    phonesOut.push(phones);
    const ids = toIds(phones, vocab);
    if (job !== current) return;
    // Set for every sentence: a newer request may have used the engine in between.
    switchModel();
    engine.loadVoice(vec);
    engine.setStyle(...style); // speed, pitch in semitones, pitch range
    engine.streamInit();
    let pos = 0, chunk = 2;
    while (pos < ids.length) {
      if (job !== current) return;
      const commit = Math.min(chunk, ids.length - pos);
      const t = performance.now();
      const audio = engine.streamStep(ids.slice(pos, pos + commit + LOOKAHEAD), commit);
      compute += performance.now() - t;
      first ??= performance.now() - t0;
      samples += audio.length;
      postMessage({ type: "audio", job, audio }, [audio.buffer]);
      pos += commit;
      chunk += 8;
      await new Promise((r) => setTimeout(r)); // let a newer request interrupt
    }
  }
  postMessage({ type: "done", job, first, compute, seconds: samples / 24000, phones: phonesOut.join(" ") });
}

// Fetch what the first sentence would otherwise wait for. A Vietnamese voice gets its English word lists on demand.
const prepare = async (model, voice) =>
  Promise.all([loadModel(model), loadVoice(model, voice), (await g2p).phonesOf(voice.startsWith("en_") ? "hello" : "xin chào", voice)]);

onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      await boot(data.model);
      postMessage({ type: "ready" });
      if (data.voice) await prepare(data.model, data.voice).catch(() => {});
    } else if (data.type === "model") {
      await prepare(data.model, data.voice);
      postMessage({ type: "model", model: data.model });
    } else if (data.type === "stop") {
      current = data.job;
    } else {
      current = data.job;
      await speak(data);
    }
  } catch (e) {
    postMessage({ type: "error", message: String(e?.message ?? e) });
  }
};
