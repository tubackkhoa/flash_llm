const $ = (id) => document.getElementById(id);
const RATE = 24000;
const LEAD = 0.12; // seconds of head start before the first sound
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let ctx, playAt = 0, job = 0, chunks = [], sources = [];

const CONTROLS = ["speed", "pitch", "range"];
const SHOW = {
  speed: (x) => `${x.toFixed(2)}x`, pitch: (x) => (x > 0 ? `+${x}` : `${x}`), range: (x) => `${Math.round(x * 100)}%`,
};
const status = (t) => ($("status").textContent = t);
const voices = await (await fetch(new URL("./model/voices.json", import.meta.url))).json();
$("voice").append(...voices.map((v) => new Option(v.label, v.id)));
$("voiceRow").hidden = voices.length < 2;
const models = await (await fetch(new URL("./model/models.json", import.meta.url))).json();
// Each language has its own models; the first one is its default.
const langOf = (m) => m.lang ?? "vi";
const LANGS = { vi: "Tiếng Việt", en: "Tiếng Anh" };
$("lang").append(...Object.keys(LANGS).filter((l) => models.some((m) => langOf(m) === l)).map((l) => new Option(LANGS[l], l)));
$("langRow").hidden = $("lang").options.length < 2;
function listModels() {
  const own = models.filter((m) => langOf(m) === $("lang").value);
  $("model").replaceChildren(...own.map((m) => new Option(`${m.label} (${Math.round(m.download / 1000)} KB)`, m.id)));
  $("modelRow").hidden = own.length < 2;
}
listModels();
const chosen = () => models.find((m) => m.id === $("model").value);
const voice = () => chosen().voice ?? $("voice").value; // a model for another language has its own voice
for (const b of document.querySelectorAll("[data-text]"))
  b.onclick = () => { $("text").value = b.dataset.text; speak(); };

function stop() {
  job++;
  worker.postMessage({ type: "stop", job });
  for (const s of sources) try { s.stop(); } catch {}
  sources = [];
  $("stop").disabled = true;
}

function speak() {
  const text = $("text").value.trim();
  if (!text || $("speak").disabled) return;
  stop();
  // iPhones treat Web Audio like a ringtone, silent when the ring switch is off, unless the page says it plays media.
  if (navigator.audioSession) navigator.audioSession.type = "playback";
  // At the model's own rate the browser does not resample each chunk, so joins are exact.
  ctx ??= new AudioContext({ sampleRate: RATE });
  ctx.resume();
  playAt = 0;
  chunks = [];
  $("download").hidden = $("stats").hidden = true;
  $("stop").disabled = false;
  status("Đang đọc…");
  worker.postMessage({ type: "speak", job, text, model: $("model").value, voice: voice(), style: CONTROLS.map((id) => Number($(id).value)) });
}

function play(audio) {
  const buf = ctx.createBuffer(1, audio.length, RATE);
  buf.copyToChannel(audio, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  // Late chunk (or the first): restart with enough lead to cover the next one, on a whole sample.
  if (playAt < ctx.currentTime + 0.01) playAt = Math.ceil((ctx.currentTime + LEAD) * RATE) / RATE;
  src.start(playAt);
  playAt += buf.duration;
  sources.push(src);
}

function wavBlob() {
  const n = chunks.reduce((a, c) => a + c.length, 0);
  const v = new DataView(new ArrayBuffer(44 + n * 2));
  const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); str(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, RATE, true); v.setUint32(28, RATE * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, n * 2, true);
  let o = 44;
  for (const c of chunks) for (const x of c) { v.setInt16(o, Math.max(-1, Math.min(1, x)) * 32767, true); o += 2; }
  return new Blob([v], { type: "audio/wav" });
}

worker.onmessage = ({ data: m }) => {
  if (m.type === "ready") {
    $("speak").disabled = false;
    status("Sẵn sàng. Mọi thứ chạy ngay trên máy bạn.");
    document.body.dataset.ready = "1";
  } else if (m.type === "model") {
    if (m.model === $("model").value && $("stop").disabled) status("Sẵn sàng. Mọi thứ chạy ngay trên máy bạn.");
  } else if (m.type === "error") {
    status(`Có lỗi: ${m.message}`);
    document.body.dataset.error = m.message;
  } else if (m.job !== job) {
    return;
  } else if (m.type === "audio") {
    chunks.push(m.audio);
    play(m.audio);
  } else if (m.type === "done") {
    if (!chunks.length) return status("Không có gì để đọc.");
    $("first").textContent = `${Math.round(m.first)} ms`;
    $("rate").textContent = `${(m.seconds * 1000 / m.compute).toFixed(0)}x`;
    $("length").textContent = `${m.seconds.toFixed(1)} giây`;
    $("phones").textContent = m.phones;
    URL.revokeObjectURL($("download").href);
    $("download").href = URL.createObjectURL(wavBlob());
    $("download").hidden = $("stats").hidden = false;
    status("Xong.");
    document.body.dataset.done = JSON.stringify({ first: m.first, compute: m.compute, seconds: m.seconds });
  }
};
worker.onerror = (e) => status(`Không tải được mô hình: ${e.message ?? ""}`);

for (const id of CONTROLS) {
  const show = () => ($(`${id}Out`).textContent = SHOW[id](Number($(id).value)));
  $(id).oninput = show;
  show();
}
// Sample text and examples follow the language, unless something else was typed.
const samples = [...document.querySelectorAll("[data-sample]")].map((e) => e.dataset.sample);
function showLanguage() {
  const lang = $("lang").value;
  for (const e of document.querySelectorAll(".examples[lang]")) e.hidden = e.lang !== lang;
  if (samples.includes($("text").value)) $("text").value = document.querySelector(`.examples[lang=${lang}]`).dataset.sample;
  $("voiceRow").hidden = lang !== "vi" || voices.length < 2;
}
$("lang").onchange = () => {
  listModels();
  showLanguage();
  $("model").onchange();
};
$("model").onchange = () => {
  stop();
  if ($("speak").disabled) return; // still starting: the first sentence fetches it
  status("Đang tải mô hình…");
  worker.postMessage({ type: "model", model: $("model").value, voice: voice() });
};
$("reset").onclick = () => {
  for (const id of CONTROLS) { $(id).value = $(id).defaultValue; $(id).oninput(); }
};

// Coming back to a tab left open: move to a newer release, unless it is speaking, and keep what was typed.
const VERSION = new URL(".", import.meta.url).pathname.split("/").at(-2);
const FIELDS = ["text", "lang", "model", ...CONTROLS];
document.addEventListener("visibilitychange", async () => {
  if (document.hidden) return;
  const newest = await fetch(`./version.json?t=${Date.now()}`, { cache: "no-store" }).then((r) => r.json()).catch(() => VERSION);
  if (newest === VERSION || (ctx && playAt > ctx.currentTime)) return;
  const changed = FIELDS.filter((id) => $(id).value !== ($(id).defaultValue ?? $(id).options[0].value)).map((id) => [id, $(id).value]);
  sessionStorage.setItem("kept", JSON.stringify(changed));
  location.replace(`?v=${newest}`);
});
for (const [id, value] of JSON.parse(sessionStorage.getItem("kept") ?? "[]")) {
  const model = models.find((m) => m.id === value);
  if (id === "model" && !model) continue;
  if (id === "model") { $("lang").value = langOf(model); listModels(); }
  $(id).value = value;
  if (id === "lang") listModels();
  $(id).oninput?.();
}
sessionStorage.removeItem("kept");
showLanguage();

$("speak").onclick = speak;
$("stop").onclick = () => { stop(); status("Đã dừng."); };
$("text").onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) speak(); };
worker.postMessage({ type: "init", model: $("model").value, voice: voice() });
