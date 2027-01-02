// Zero-dependency ES module wrapper for Chotu-TTS v0.3 Wasm (Browser & Bun/Node).
// Usage:
//   import { ChotuWasm } from "./chotu_wasm.js";
//   const tts = await ChotuWasm.create(createChotuModule, modelBytes, voiceBytes);
//   const pcm = tts.synthesize([0, 157, 69, ...]); // Float32Array @ 24 kHz

export class ChotuWasm {
  constructor(mod) {
    this.mod = mod;
    this.sampleRate = mod._ctts_sample_rate();
  }

  static async create(moduleFactory, modelBytes, voiceBytes, opts = {}) {
    const mod = await moduleFactory(opts);
    const tts = new ChotuWasm(mod);
    tts.loadModel(modelBytes);
    if (voiceBytes) tts.loadVoice(voiceBytes);
    return tts;
  }

  _copyToWasm(u8) {
    const ptr = this.mod._ctts_alloc(u8.byteLength);
    this.mod.HEAPU8.set(u8, ptr);
    return ptr;
  }

  loadModel(bytes) {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const ptr = this._copyToWasm(u8);
    const ok = this.mod._ctts_load_model(ptr, u8.byteLength);
    this.mod._ctts_free(ptr);
    if (!ok) {
      throw new Error("ctts_load_model failed: " + this.mod.UTF8ToString(this.mod._ctts_last_error()));
    }
  }

  loadVoice(bytes) {
    const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const ptr = this._copyToWasm(u8);
    const ok = this.mod._ctts_load_voice(ptr, u8.byteLength);
    this.mod._ctts_free(ptr);
    if (!ok) {
      throw new Error("ctts_load_voice failed: " + this.mod.UTF8ToString(this.mod._ctts_last_error()));
    }
  }

  setWindows(encWindow, decWindow) {
    this.mod._ctts_set_windows(encWindow | 0, decWindow | 0);
  }

  /** speed 1 = as trained, pitch in semitones, range 1 = as trained. Kept until changed. */
  setStyle(speed = 1, semitones = 0, range = 1) {
    this.mod._ctts_set_style(speed, semitones, range);
  }

  _readAudio(n) {
    if (n <= 0) return new Float32Array(0);
    const ptr = this.mod._ctts_get_audio_ptr();
    const start = ptr >> 2;
    return this.mod.HEAPF32.slice(start, start + n);
  }

  synthesize(ids) {
    const i32 = ids instanceof Int32Array ? ids : Int32Array.from(ids);
    const ptr = this.mod._ctts_alloc(i32.byteLength);
    this.mod.HEAP32.set(i32, ptr >> 2);
    const n = this.mod._ctts_synthesize(ptr, i32.length);
    this.mod._ctts_free(ptr);
    return this._readAudio(n);
  }

  streamInit() {
    this.mod._ctts_stream_init();
  }

  streamStep(chunkIds, commitLen) {
    const i32 = chunkIds instanceof Int32Array ? chunkIds : Int32Array.from(chunkIds);
    const ptr = this.mod._ctts_alloc(i32.byteLength);
    this.mod.HEAP32.set(i32, ptr >> 2);
    const n = this.mod._ctts_stream_step(ptr, i32.length, commitLen | 0);
    this.mod._ctts_free(ptr);
    return this._readAudio(n);
  }
}
