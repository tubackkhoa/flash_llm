const $ = id => document.getElementById(id);

const TOPICS = {
  greeting: {
    label: "Chào hỏi",
    prompts: [
      "Chào Dora! Hôm nay bạn thế nào?",
      "Dora ơi, chào buổi sáng nhé!",
      "Chào bạn, lâu rồi mới nói chuyện.",
      "Hôm nay gặp bạn mình vui quá.",
      "Dora ơi, bạn đang làm gì đó?",
      "Chào Dora, mình quay lại rồi đây.",
      "Bạn khỏe không, Dora?",
      "Hôm nay mình muốn bắt đầu một ngày mới thật vui.",
    ],
  },
  feelings: {
    label: "Cảm xúc",
    prompts: [
      "Hôm nay mình hơi mệt.",
      "Mình đang vui quá, muốn kể bạn nghe.",
      "Tự nhiên mình thấy hơi buồn.",
      "Mình vừa làm được một việc hay lắm.",
      "Hôm nay mình hồi hộp quá.",
      "Mình đang thấy hơi căng thẳng.",
      "Mình vui vì hôm nay mọi việc suôn sẻ.",
      "Có chuyện nhỏ làm mình hơi bực mình.",
    ],
  },
  daily: {
    label: "Đời thường",
    prompts: [
      "Sáng nay mình dậy sớm quá.",
      "Hôm nay trời đẹp ghê.",
      "Mình vừa đi dạo về.",
      "Tối qua mình ngủ không ngon.",
      "Hôm nay mình ở nhà cả ngày.",
      "Mình vừa dọn dẹp nhà xong.",
      "Chiều nay mình muốn đi đâu đó một chút.",
      "Hôm nay đường phố đông quá.",
    ],
  },
  food: {
    label: "Ăn uống",
    prompts: [
      "Hôm nay mình ăn phở.",
      "Mình đang thèm uống cà phê.",
      "Tối nay mình chưa biết nấu gì.",
      "Mình vừa thử một món mới.",
      "Bạn thích món ăn nào nhất?",
      "Hôm nay mình ăn cơm với bạn.",
      "Trời lạnh quá, mình muốn ăn gì đó nóng.",
      "Mình vừa uống một ly trà ngon.",
    ],
  },
  work: {
    label: "Công việc và học tập",
    prompts: [
      "Hôm nay mình có nhiều việc quá.",
      "Mình vừa hoàn thành một bài học.",
      "Mình đang hơi rối công việc.",
      "Hôm nay mình học được điều hay.",
      "Mình vừa họp xong.",
      "Mình cần tập trung hơn một chút.",
      "Dự án hôm nay đi khá thuận lợi.",
      "Mình vừa có một ý tưởng mới.",
    ],
  },
  relax: {
    label: "Thư giãn",
    prompts: [
      "Cuối tuần này mình muốn nghỉ ngơi.",
      "Mình đang tìm cách thư giãn.",
      "Bạn có lời khuyên nào cho mình không?",
      "Mình muốn nghe điều gì đó dễ chịu.",
      "Hôm nay mình muốn sống chậm lại.",
      "Mình muốn kể bạn nghe một chuyện vui.",
      "Tối nay mình muốn đọc một chút.",
      "Mình muốn nghe một câu thật ấm áp.",
    ],
  },
};

let worker = null;
let ready = false;
let busy = false;
let batchResults = [];
let cards = new Map();
let batchSize = 0;
let viVoice = null;

function bytesToMB(bytes) {
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

function ensureSlash(url) {
  return url.endsWith("/") ? url : `${url}/`;
}

function resolveAssetBase() {
  const query = new URLSearchParams(location.search);
  if (query.has("assets")) {
    return ensureSlash(new URL(query.get("assets"), location.href).href);
  }
  const directory = new URL("./", location.href).pathname.replace(/\/+$/, "");
  const relative = directory.endsWith("/web/dora") ? "../../out/dora_edge/" : "./";
  return ensureSlash(new URL(relative, location.href).href);
}

function setBadge(text, kind = "") {
  const badge = $("badge");
  badge.textContent = text;
  badge.className = `badge ${kind}`.trim();
}

function setProgress(phase, loaded = 0, total = 0, cached = false) {
  $("phase").textContent = phase;
  const bar = $("progress");
  if (total > 0) {
    bar.max = total;
    bar.value = Math.min(loaded, total);
    if (!cached && loaded > 0) {
      $("phase").textContent = `${phase} ${bytesToMB(loaded)} / ${bytesToMB(total)}`;
    }
  } else {
    bar.removeAttribute("value");
  }
}

function setControls() {
  $("generate").disabled = !ready || busy;
  $("stop").hidden = !busy;
  $("copy-all").disabled = busy || !batchResults.some(Boolean);
  $("topic").disabled = busy;
  $("count").disabled = busy;
  $("temperature").disabled = busy;
}

function fail(message) {
  ready = false;
  busy = false;
  setBadge("Không chạy được", "bad");
  $("phase").textContent = message;
  $("phase").classList.add("error");
  $("progress").hidden = true;
  setControls();
  addCardMessage(message);
}

function addCardMessage(message) {
  $("empty")?.remove();
  const note = document.createElement("div");
  note.className = "hint error";
  note.textContent = message;
  $("results").appendChild(note);
}

function randomCategory() {
  const names = Object.keys(TOPICS);
  return names[Math.floor(Math.random() * names.length)];
}

function makeItems(count) {
  const selected = $("topic").value;
  const used = new Set();
  const items = [];

  for (let index = 0; index < count; index++) {
    const category = selected === "random" ? randomCategory() : selected;
    const pool = TOPICS[category].prompts;
    let chosen = null;
    for (let attempt = 0; attempt < 24; attempt++) {
      const promptIndex = Math.floor(Math.random() * pool.length);
      const key = `${category}:${promptIndex}`;
      if (!used.has(key)) {
        used.add(key);
        chosen = pool[promptIndex];
        break;
      }
    }
    if (chosen === null) chosen = pool[Math.floor(Math.random() * pool.length)];
    items.push({ category, label: TOPICS[category].label, prompt: chosen });
  }
  return items;
}

function pickVoice() {
  if (!window.speechSynthesis) return;
  viVoice = speechSynthesis.getVoices().find(voice =>
    voice.lang && voice.lang.toLowerCase().replace("_", "-").startsWith("vi")
  ) || null;
  $("speak").title = viVoice ? `Giọng: ${viVoice.name}` : "Máy này chưa có giọng tiếng Việt";
}

function unlockSpeech() {
  if (!$("speak").checked || !window.speechSynthesis) return;
  speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(" ");
  utterance.volume = 0;
  utterance.lang = "vi-VN";
  speechSynthesis.speak(utterance);
}

function speakText(text, queue = false) {
  if (!window.speechSynthesis || !text) return;
  if (!queue) speechSynthesis.cancel();
  if (!viVoice) pickVoice();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "vi-VN";
  if (viVoice) utterance.voice = viVoice;
  speechSynthesis.speak(utterance);
}

async function copyText(text, button) {
  try {
    await navigator.clipboard.writeText(text);
    const previous = button.textContent;
    button.textContent = "Đã chép";
    setTimeout(() => { button.textContent = previous; }, 1200);
  } catch {
    button.textContent = "Không chép được";
  }
}

function createCard(index, item) {
  $("empty")?.remove();
  const card = document.createElement("article");
  card.className = "sentence-card active";
  card.innerHTML = `
    <div class="card-head">
      <span class="tag"></span>
      <span class="meta">Đang tạo…</span>
    </div>
    <p class="sentence">…</p>
    <p class="context"></p>
    <div class="actions">
      <button type="button" class="copy" disabled>Chép</button>
      <button type="button" class="speak-one" disabled>Đọc</button>
    </div>
  `;
  card.querySelector(".tag").textContent = item.label;
  card.querySelector(".context").textContent = `Ngữ cảnh: ${item.prompt}`;
  const copyButton = card.querySelector(".copy");
  const speakButton = card.querySelector(".speak-one");
  copyButton.addEventListener("click", () => copyText(batchResults[index] || "", copyButton));
  speakButton.addEventListener("click", () => speakText(batchResults[index] || ""));
  $("results").appendChild(card);
  cards.set(index, card);
  return card;
}

function startGeneration() {
  if (!ready || busy) return;
  const count = Number($("count").value);
  const temperature = Number($("temperature").value);
  const items = makeItems(count);
  batchResults = new Array(items.length).fill("");
  cards = new Map();
  batchSize = items.length;
  $("results").innerHTML = "";
  if (window.speechSynthesis) {
    if ($("speak").checked) unlockSpeech();
    else speechSynthesis.cancel();
  }

  busy = true;
  $("phase").classList.remove("error");
  setControls();
  setBadge("Đang tạo…");
  setProgress(`Đang chuẩn bị ${items.length} ngữ cảnh…`, 1, 1);
  worker.postMessage({ type: "generate", items, temperature, maxNewTokens: 64 });
}

function stopGeneration() {
  if (!busy) return;
  $("stop").disabled = true;
  $("phase").textContent = "Đang dừng sau token hiện tại…";
  worker.postMessage({ type: "cancel" });
}

function stopAllAudio() {
  if (window.speechSynthesis) speechSynthesis.cancel();
}

function setupWorker() {
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.onerror = event => fail(event.message || "Không nạp được worker WebGPU.");
  worker.onmessage = event => {
    const message = event.data || {};
    if (message.type === "progress") {
      setProgress(message.phase, message.loaded, message.total, message.cached);
    } else if (message.type === "ready") {
      ready = true;
      busy = false;
      $("phase").classList.remove("error");
      $("progress").max = 1;
      $("progress").value = 1;
      $("phase").textContent = "Dora voice2 int4 đã sẵn sàng hoàn toàn trong trình duyệt.";
      $("model-info").textContent =
        `${bytesToMB(message.prefillBytes)} + ${bytesToMB(message.decodeBytes)} · ${message.adapter}`;
      setBadge(`WebGPU · ${message.adapter}`, "ok");
      setControls();
    } else if (message.type === "start") {
      createCard(message.index, message.item);
      setProgress(`Đang tạo câu ${message.index + 1}/${batchSize}…`, message.index, batchSize);
    } else if (message.type === "update") {
      const card = cards.get(message.index);
      if (card) {
        card.querySelector(".sentence").textContent = message.text || "…";
        card.querySelector(".meta").textContent = `${message.tokens} token`;
      }
    } else if (message.type === "item") {
      const card = cards.get(message.index);
      const text = message.result.text || "(Dora chưa tạo được câu)";
      batchResults[message.index] = message.result.text || "";
      if (card) {
        card.classList.remove("active");
        card.querySelector(".sentence").textContent = text;
        card.querySelector(".meta").textContent =
          `${message.result.tokens} token · chữ đầu ${Math.round(message.result.firstTokenMs)} ms · ` +
          `${message.result.decodeTokPerSec.toFixed(1)} tok/s`;
        card.querySelectorAll("button").forEach(button => { button.disabled = !message.result.text; });
      }
      if ($("speak").checked && message.result.text) speakText(message.result.text, true);
      setProgress(`Đã xong câu ${message.index + 1}/${batchSize}`, message.index + 1, batchSize);
      setControls();
    } else if (message.type === "done") {
      busy = false;
      $("stop").disabled = false;
      $("phase").classList.remove("error");
      $("progress").max = 1;
      $("progress").value = 1;
      $("phase").textContent = message.cancelled
        ? `Đã dừng sau ${message.completed} câu.`
        : `Đã tạo ${message.completed} câu · ${message.tokPerSec.toFixed(1)} tok/s.`;
      setBadge("WebGPU · sẵn sàng", "ok");
      setControls();
    } else if (message.type === "error") {
      if (message.stage === "init") {
        fail(message.message);
      } else {
        busy = false;
        $("stop").disabled = false;
        $("phase").textContent = `Lỗi: ${message.message}`;
        $("phase").classList.add("error");
        setBadge("Lỗi", "bad");
        setControls();
      }
    }
  };
}

async function init() {
  setControls();
  $("temperature").addEventListener("input", () => {
    $("temp-value").textContent = Number($("temperature").value).toFixed(2);
  });
  $("generate").addEventListener("click", startGeneration);
  $("stop").addEventListener("click", stopGeneration);
  $("copy-all").addEventListener("click", event => {
    const text = batchResults.filter(Boolean).join("\n");
    if (text) copyText(text, event.currentTarget);
  });

  if (window.speechSynthesis) {
    pickVoice();
    speechSynthesis.onvoiceschanged = pickVoice;
  }

  if (!window.isSecureContext) {
    fail("WebGPU chỉ hoạt động trên HTTPS hoặc localhost.");
    return;
  }
  if (!navigator.gpu) {
    fail("Trình duyệt này chưa hỗ trợ WebGPU. Hãy mở bằng Chrome hoặc Edge phiên bản mới.");
    return;
  }

  setupWorker();
  const assets = resolveAssetBase();
  worker.postMessage({ type: "init", assets });
}

init();
