const ORT_VERSION = "1.31.1";
const TOKENIZER_VERSION = "0.3.0";
const ORT_DIST = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const ORT_MODULE = `${ORT_DIST}ort.webgpu.min.mjs`;
const TOKENIZER_MODULE =
  `https://cdn.jsdelivr.net/npm/@huggingface/tokenizers@${TOKENIZER_VERSION}/dist/tokenizers.min.mjs`;
const CACHE_NAME = "dora-webgpu-int4-v1";

let ort = null;
let Tokenizer = null;
let engine = null;
let busy = false;
let cancelled = false;

function post(type, payload = {}) {
  self.postMessage({ type, ...payload });
}

function messageOf(error) {
  return error instanceof Error ? error.message : String(error);
}

function assetUrl(base, name) {
  return new URL(name, base).href;
}

async function fetchJson(url) {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) throw new Error(`Không tải được ${url} (${response.status})`);
  return response.json();
}

async function fetchModelBytes(url, phase) {
  let cache = null;
  if ("caches" in self) {
    try {
      cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const buffer = await hit.arrayBuffer();
        post("progress", { phase, loaded: buffer.byteLength, total: buffer.byteLength, cached: true });
        return new Uint8Array(buffer);
      }
    } catch {
      cache = null;
    }
  }

  const response = await fetch(url);
  if (!response.ok) throw new Error(`Không tải được ${url} (${response.status})`);

  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body) {
    const buffer = await response.arrayBuffer();
    post("progress", { phase, loaded: buffer.byteLength, total: buffer.byteLength });
    return new Uint8Array(buffer);
  }

  const reader = response.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastReport = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastReport > 80 || (total && loaded >= total)) {
      post("progress", { phase, loaded, total });
      lastReport = now;
    }
  }

  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  post("progress", { phase, loaded, total: total || loaded });

  if (cache) {
    try {
      await cache.put(url, new Response(bytes, {
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(bytes.byteLength),
        },
      }));
    } catch {
      // Private browsing can reject Cache Storage; inference still works.
    }
  }
  return bytes;
}

async function loadLibraries() {
  const [ortModule, tokenizerModule] = await Promise.all([
    import(ORT_MODULE),
    import(TOKENIZER_MODULE),
  ]);
  ort = ortModule;
  Tokenizer = tokenizerModule.Tokenizer;
}

function outputLocations(config) {
  const locations = { logits: "cpu", hidden: "cpu" };
  for (const state of config.states) locations[`new_${state.name}`] = "gpu-buffer";
  return locations;
}

function validateSession(session, config, label) {
  if (!session.inputNames || !session.outputNames) return;
  const stateNames = config.states.map(state => state.name);
  const expectedInputs = ["input_ids", "pos", ...stateNames];
  const expectedOutputs = ["logits", "hidden", ...stateNames.map(name => `new_${name}`)];
  const missingInputs = expectedInputs.filter(name => !session.inputNames.includes(name));
  const missingOutputs = expectedOutputs.filter(name => !session.outputNames.includes(name));
  if (missingInputs.length || missingOutputs.length) {
    throw new Error(`${label} không khớp export: thiếu input ${missingInputs.join(", ") || "-"}; ` +
                    `thiếu output ${missingOutputs.join(", ") || "-"}`);
  }
}

function tokenizerConfig(tokenizerJson) {
  return {
    add_bos_token: false,
    add_eos_token: false,
    bos_token: "<|im_start|>",
    eos_token: "<|im_end|>",
    pad_token: "<|endoftext|>",
    unk_token: "<|endoftext|>",
    additional_special_tokens: tokenizerJson.added_tokens
      .filter(token => token.special)
      .map(token => token.content),
    clean_up_tokenization_spaces: false,
  };
}

class DoraSentenceEngine {
  constructor(config, tokenizer, prefillSession, decodeSession) {
    this.config = config;
    this.tokenizer = tokenizer;
    this.prefillSession = prefillSession;
    this.decodeSession = decodeSession;
    this.names = config.states.map(state => state.name);
    this.eos = Number(config.eos_token_id);
    this.maxContext = Number(config.max_ctx);
    this.assistantPrefix = this._encodeText("<|im_start|>assistant\n");
    const generation = config.generation || {};
    this.generation = {
      temperature: Number(generation.temperature ?? 0.7),
      topP: Number(generation.top_p ?? 0.9),
      topK: Number(generation.top_k ?? 50),
      repetitionPenalty: Number(generation.repetition_penalty ?? 1.1),
      maxNewTokens: Number(generation.max_new_tokens ?? 160),
    };
    this.states = this._freshStates();
    this.pos = 0;
  }

  _stateShape(state) {
    return state.shape.map(dimension => dimension === "S" ? 0 : Number(dimension));
  }

  _freshStates() {
    return this.config.states.map(state => {
      const dims = this._stateShape(state);
      const size = dims.reduce((total, dimension) => total * dimension, 1);
      return new ort.Tensor("float32", new Float32Array(size), dims);
    });
  }

  _disposeStates(tensors) {
    for (const tensor of tensors || []) {
      if (tensor && tensor.location !== "cpu" && typeof tensor.dispose === "function") {
        try {
          tensor.dispose();
        } catch {
          // The buffer may already have been released by the runtime.
        }
      }
    }
  }

  _resetState() {
    this._disposeStates(this.states);
    this.states = this._freshStates();
    this.pos = 0;
  }

  _encodeText(text) {
    return Array.from(this.tokenizer.encode(text, { add_special_tokens: false }).ids);
  }

  _encodeTurn(role, content) {
    return this._encodeText(`<|im_start|>${role}\n${content}<|im_end|>\n`);
  }

  _decode(ids) {
    if (!ids.length) return "";
    return this.tokenizer.decode(ids, {
      skip_special_tokens: true,
      clean_up_tokenization_spaces: false,
    });
  }

  async _run(ids) {
    if (!ids.length) throw new Error("Không thể chạy model với chuỗi rỗng.");
    const decodeStep = ids.length === 1 && this.pos > 0;
    const session = decodeStep ? this.decodeSession : this.prefillSession;
    const inputIds = new ort.Tensor(
      "int64",
      BigInt64Array.from(ids, value => BigInt(value)),
      [1, ids.length],
    );
    const position = new ort.Tensor("int64", BigInt64Array.of(BigInt(this.pos)), []);
    const feeds = { input_ids: inputIds, pos: position };
    for (let i = 0; i < this.names.length; i++) feeds[this.names[i]] = this.states[i];

    const outputs = await session.run(feeds);
    const previousStates = this.states;
    const nextStates = this.names.map(name => {
      const tensor = outputs[`new_${name}`];
      if (!tensor) throw new Error(`Model không trả về state ${name}.`);
      return tensor;
    });
    this.states = nextStates;
    this.pos += ids.length;
    this._disposeStates(previousStates);
    return outputs.logits.data;
  }

  _sample(logits, recent, temperature) {
    const vocabSize = logits.length;
    const values = Float32Array.from(logits);
    for (const token of this.config.ban_tokens || []) {
      if (Number.isInteger(token) && token >= 0 && token < vocabSize) values[token] = -Infinity;
    }

    const penalty = this.generation.repetitionPenalty;
    if (penalty !== 1) {
      for (const token of new Set(recent)) {
        if (token < 0 || token >= vocabSize || !Number.isFinite(values[token])) continue;
        values[token] = values[token] > 0 ? values[token] / penalty : values[token] * penalty;
      }
    }

    if (!(temperature > 0)) {
      let best = 0;
      for (let i = 1; i < vocabSize; i++) if (values[i] > values[best]) best = i;
      return best;
    }
    for (let i = 0; i < vocabSize; i++) values[i] /= temperature;

    const topK = this.generation.topK > 0
      ? Math.min(this.generation.topK, vocabSize)
      : vocabSize;
    const indices = new Uint32Array(vocabSize);
    for (let i = 0; i < vocabSize; i++) indices[i] = i;
    indices.sort((a, b) => values[b] - values[a]);

    const probabilities = new Float64Array(topK);
    const maximum = values[indices[0]];
    let total = 0;
    for (let i = 0; i < topK; i++) {
      const probability = Math.exp(values[indices[i]] - maximum);
      probabilities[i] = probability;
      total += probability;
    }
    for (let i = 0; i < topK; i++) probabilities[i] /= total;

    const topP = this.generation.topP;
    let keep = topK;
    if (topP < 1) {
      let cumulative = 0;
      for (let i = 0; i < topK; i++) {
        cumulative += probabilities[i];
        if (cumulative >= topP) {
          keep = i + 1;
          break;
        }
      }
    }

    let mass = 0;
    for (let i = 0; i < keep; i++) mass += probabilities[i];
    let draw = Math.random() * mass;
    let cumulative = 0;
    for (let i = 0; i < keep; i++) {
      cumulative += probabilities[i];
      if (draw <= cumulative) return indices[i];
    }
    return indices[keep - 1];
  }

  _firstSentence(text) {
    const match = text.match(/^[\s\S]*?[.!?…]+[)\]"'”’]*(?=\s|$)/u);
    return match ? match[0].trim() : null;
  }

  _stateKB() {
    let bytes = 0;
    for (const state of this.config.states) {
      let elements = 1;
      for (const dimension of state.shape) {
        elements *= dimension === "S" ? this.pos : Number(dimension);
      }
      bytes += elements * 4;
    }
    return bytes / 1024;
  }

  async generateSentence(prompt, options, onUpdate, isCancelled) {
    this._resetState();
    const promptIds = [...this._encodeTurn("user", prompt), ...this.assistantPrefix];
    const recent = promptIds.slice(-64);
    const started = performance.now();
    const out = [];
    let firstTokenMs = 0;
    let finalText = "";
    let shown = "";

    try {
      let logits = await this._run(promptIds);
      let token = this._sample(logits, recent, options.temperature);
      while (token !== this.eos && out.length < options.maxNewTokens && !isCancelled()) {
        out.push(token);
        recent.push(token);
        if (recent.length > 64) recent.shift();

        const raw = this._decode(out);
        if (!raw.includes("\uFFFD")) {
          if (!firstTokenMs) firstTokenMs = performance.now() - started;
          const sentence = this._firstSentence(raw);
          const visible = sentence ?? raw.trim();
          if (visible && visible !== shown) {
            shown = visible;
            onUpdate({
              text: visible,
              tokens: out.length,
              firstTokenMs,
            });
          }
          if (sentence) {
            finalText = sentence;
            break;
          }
        }

        if (out.length >= options.maxNewTokens) break;
        logits = await this._run([token]);
        if (isCancelled()) break;
        token = this._sample(logits, recent, options.temperature);
      }

      if (!finalText) {
        const raw = this._decode(out).trim();
        finalText = this._firstSentence(raw) || raw;
      }

      const elapsed = performance.now() - started;
      const measuredFirstTokenMs = firstTokenMs || elapsed;
      const decodeMs = Math.max(elapsed - measuredFirstTokenMs, 1);
      return {
        text: finalText,
        tokens: out.length,
        firstTokenMs: measuredFirstTokenMs,
        ms: elapsed,
        tokPerSec: out.length * 1000 / Math.max(elapsed, 1),
        decodeTokPerSec: Math.max(out.length - 1, 0) * 1000 / decodeMs,
        stateKB: this._stateKB(),
        cancelled: Boolean(isCancelled()),
      };
    } finally {
      this._resetState();
    }
  }
}

async function initialize(message) {
  if (!self.isSecureContext) throw new Error("WebGPU cần trang HTTPS hoặc localhost.");
  if (!navigator.gpu) {
    throw new Error("Trình duyệt này chưa hỗ trợ WebGPU. Hãy dùng Chrome hoặc Edge mới.");
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    throw new Error("Không tìm thấy GPU WebGPU khả dụng trên thiết bị này.");
  }
  const info = adapter.info || {};
  const adapterText = [info.vendor, info.architecture, info.device, info.description]
    .filter(Boolean).join(" ") || "WebGPU";

  const base = message.assets.endsWith("/") ? message.assets : `${message.assets}/`;
  post("progress", { phase: "Đang nạp thư viện WebGPU…", loaded: 0, total: 0 });
  const [config, tokenizerJson] = await Promise.all([
    loadLibraries().then(() => fetchJson(assetUrl(base, "config.json"))),
    fetchJson(assetUrl(base, "tokenizer.json")),
  ]);

  ort.env.logLevel = "error";
  ort.env.wasm.wasmPaths = ORT_DIST;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.webgpu.adapter = adapter;

  const prefillPath = assetUrl(base, "model_int4.onnx");
  const decodePath = assetUrl(base, "model_int4_decode.onnx");
  const prefillBytes = await fetchModelBytes(prefillPath, "Đang tải model_int4.onnx…");
  const decodeBytes = await fetchModelBytes(decodePath, "Đang tải model_int4_decode.onnx…");

  post("progress", { phase: "Đang biên dịch model trên WebGPU…", loaded: 0, total: 0 });
  const locations = outputLocations(config);
  const sessionOptions = {
    executionProviders: ["webgpu"],
    graphOptimizationLevel: "all",
    preferredOutputLocation: locations,
  };
  const prefillSession = await ort.InferenceSession.create(prefillBytes, sessionOptions);
  validateSession(prefillSession, config, "model_int4.onnx");
  const decodeSession = await ort.InferenceSession.create(decodeBytes, sessionOptions);
  validateSession(decodeSession, config, "model_int4_decode.onnx");

  const tokenizer = new Tokenizer(tokenizerJson, tokenizerConfig(tokenizerJson));
  engine = new DoraSentenceEngine(config, tokenizer, prefillSession, decodeSession);
  post("ready", {
    adapter: adapterText,
    prefillBytes: prefillBytes.byteLength,
    decodeBytes: decodeBytes.byteLength,
    stateCount: config.states.length,
    maxContext: config.max_ctx,
  });
}

async function generate(message) {
  if (!engine) throw new Error("Model chưa được nạp.");
  if (busy) throw new Error("Dora đang tạo câu.");
  if (!Array.isArray(message.items) || !message.items.length) throw new Error("Không có ngữ cảnh để tạo câu.");

  busy = true;
  cancelled = false;
  const started = performance.now();
  let totalTokens = 0;
  let completed = 0;
  const temperature = Math.max(0.1, Math.min(2, Number(message.temperature) || engine.generation.temperature));
  const maxNewTokens = Math.max(8, Math.min(256, Number(message.maxNewTokens) || 64));

  try {
    for (let index = 0; index < message.items.length; index++) {
      if (cancelled) break;
      const item = message.items[index];
      post("start", { index, item });
      const result = await engine.generateSentence(
        item.prompt,
        { temperature, maxNewTokens },
        update => post("update", { index, ...update }),
        () => cancelled,
      );
      totalTokens += result.tokens;
      completed += 1;
      post("item", { index, item, result });
    }
    const elapsed = performance.now() - started;
    post("done", {
      cancelled,
      completed,
      totalTokens,
      ms: elapsed,
      tokPerSec: totalTokens * 1000 / Math.max(elapsed, 1),
    });
  } catch (error) {
    post("error", { stage: "generate", message: messageOf(error) });
  } finally {
    busy = false;
  }
}

self.onmessage = async event => {
  const message = event.data || {};
  if (message.type === "init") {
    try {
      await initialize(message);
    } catch (error) {
      engine = null;
      post("error", { stage: "init", message: messageOf(error) });
    }
  } else if (message.type === "generate") {
    try {
      await generate(message);
    } catch (error) {
      post("error", { stage: "generate", message: messageOf(error) });
    }
  } else if (message.type === "cancel") {
    cancelled = true;
  }
};
