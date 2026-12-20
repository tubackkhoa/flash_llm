"""Web chat for Dora on a CPU server: the ONNX model through scripts/dora_runtime.py, with no
other dependency (Python's own http.server). Replies stream token by token; each browser keeps
its own conversation (the model state stays on the server between turns). The page can also
listen (speech recognition, vi-VN) and read replies aloud (speech synthesis), to try the voice
loop STT -> Dora -> TTS in a browser.

    python scripts/dora_web.py out/dora_edge --model model_int8.onnx            # http://127.0.0.1:7860
    python scripts/dora_web.py /root/dora_edge --model model_int8.onnx --host 0.0.0.0 --port 7860

Browsers allow the microphone only on https:// or localhost, so for voice on a remote server
use an SSH tunnel (ssh -L 7860:127.0.0.1:7860 user@server) and open http://localhost:7860.
"""

import argparse
import json
import os
import secrets
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dora_runtime import Dora  # noqa: E402

PAGE = r"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dora</title>
<style>
  :root { --bg:#f7f7f5; --card:#fff; --ink:#1f2328; --muted:#6b7280; --me:#2563eb; --line:#e5e7eb; }
  @media (prefers-color-scheme: dark) { :root { --bg:#16181b; --card:#1f2226; --ink:#e8eaed; --muted:#9aa0a6; --me:#3b82f6; --line:#30343a; } }
  * { box-sizing:border-box; }
  body { margin:0; font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink);
         display:flex; flex-direction:column; height:100dvh; }
  header { display:flex; align-items:center; gap:12px; padding:10px 16px; border-bottom:1px solid var(--line); background:var(--card); }
  header h1 { font-size:17px; margin:0; flex:1; }
  header small { color:var(--muted); font-weight:400; }
  label.toggle { color:var(--muted); font-size:14px; display:flex; gap:6px; align-items:center; cursor:pointer; }
  button { font:inherit; border:1px solid var(--line); background:var(--card); color:var(--ink); border-radius:10px; padding:8px 14px; cursor:pointer; }
  button:hover { border-color:var(--muted); }
  button:disabled { opacity:.5; cursor:default; }
  #log { flex:1; overflow-y:auto; padding:16px; display:flex; flex-direction:column; gap:10px; max-width:760px; width:100%; margin:0 auto; }
  .msg { max-width:85%; padding:9px 13px; border-radius:14px; white-space:pre-wrap; word-wrap:break-word; }
  .user { align-self:flex-end; background:var(--me); color:#fff; border-bottom-right-radius:4px; }
  .bot { align-self:flex-start; background:var(--card); border:1px solid var(--line); border-bottom-left-radius:4px; }
  .stats { align-self:flex-start; color:var(--muted); font-size:12px; margin-top:-6px; padding-left:4px; white-space:pre-wrap; }
  .mem { color:var(--muted); font-size:13px; }
  @media (max-width: 560px) { .mem { display:none; } }
  .hint { color:var(--muted); text-align:center; margin:auto; font-size:15px; }
  form { display:flex; gap:8px; padding:12px 16px; border-top:1px solid var(--line); background:var(--card); max-width:760px; width:100%; margin:0 auto; }
  #text { flex:1; font:inherit; padding:10px 12px; border-radius:10px; border:1px solid var(--line); background:var(--bg); color:var(--ink); }
  #mic.on { background:#dc2626; color:#fff; border-color:#dc2626; }
</style></head>
<body>
<header><h1>Dora <small id="model"></small></h1>
  <small id="mem" class="mem"></small>
  <label class="toggle"><input type="checkbox" id="speak"> Đọc to</label>
  <button id="reset" title="Bắt đầu hội thoại mới">Hội thoại mới</button></header>
<div id="log"><div class="hint" id="hint">Chào bạn, mình là Dora. Gõ hoặc bấm 🎤 để nói nhé.</div></div>
<form id="f"><button type="button" id="mic" title="Nói (tiếng Việt)">🎤</button>
  <input id="text" autocomplete="off" placeholder="Nhắn cho Dora..." autofocus>
  <button id="send">Gửi</button></form>
<script>
const $ = id => document.getElementById(id);
const sid = localStorage.dora_sid || (localStorage.dora_sid = crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2));
const key = new URLSearchParams(location.search).get("key") || "";
let busy = false;
function showMem(i) {
  $("mem").textContent = `RAM ${i.rss_mb} MB (lúc khởi động ${i.rss_start_mb} MB) · ${i.sessions} hội thoại`;
}
fetch("info?key=" + encodeURIComponent(key)).then(r => r.json()).then(i => { $("model").textContent = "· " + i.model; showMem(i); }).catch(() => {});

function add(cls, text) {
  $("hint")?.remove();
  const d = document.createElement("div"); d.className = cls; d.textContent = text;
  $("log").appendChild(d); $("log").scrollTop = $("log").scrollHeight; return d;
}

// read aloud sentence by sentence, as soon as each sentence is complete
let spoken = 0;
function speakNew(text, done) {
  if (!$("speak").checked || !window.speechSynthesis) return;
  const re = /[.!?…]+["'”)]*\s/g; let m, end = spoken;
  while ((m = re.exec(text)) !== null) if (m.index + m[0].length > spoken) end = m.index + m[0].length;
  if (done) end = text.length;
  const part = text.slice(spoken, end).trim(); spoken = end;
  if (!part) return;
  const u = new SpeechSynthesisUtterance(part); u.lang = "vi-VN";
  const v = speechSynthesis.getVoices().find(v => v.lang && v.lang.toLowerCase().startsWith("vi")); if (v) u.voice = v;
  speechSynthesis.speak(u);
}

async function send(text) {
  text = text.trim(); if (!text || busy) return;
  busy = true; $("send").disabled = true; $("text").value = "";
  add("msg user", text);
  const bot = add("msg bot", "…"); let reply = ""; spoken = 0;
  const t0 = performance.now(); let first = 0;
  try {
    const r = await fetch("chat?key=" + encodeURIComponent(key), {method: "POST", headers: {"Content-Type": "application/json"},
                          body: JSON.stringify({sid, text})});
    if (!r.ok) throw new Error(await r.text());
    const rd = r.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const {value, done} = await rd.read(); if (done) break;
      buf += dec.decode(value, {stream: true});
      const cut = buf.indexOf("\u001e");
      const shown = cut >= 0 ? buf.slice(0, cut) : buf;
      if (shown && !first) first = performance.now() - t0;
      reply = shown; bot.textContent = reply || "…"; speakNew(reply, false);
      $("log").scrollTop = $("log").scrollHeight;
      if (cut >= 0) {
        const s = JSON.parse(buf.slice(cut + 1));
        const dk = s.rss_delta_kb >= 0 ? "+" + s.rss_delta_kb : s.rss_delta_kb;
        add("stats", `${s.tokens} token · chữ đầu ${Math.round(first)} ms · trọn câu ${s.ms} ms · ${s.tok_s} tok/s\n` +
                     `RAM tiến trình ${s.rss_mb} MB (${dk} KB lượt này) · state hội thoại ${s.session_kb} KB · ` +
                     `ngữ cảnh ${s.ctx}/${s.max_ctx} token, ${s.turns} lượt`);
        showMem(s);
      }
    }
    speakNew(reply, true);
  } catch (e) { bot.textContent = "Lỗi: " + e.message; }
  busy = false; $("send").disabled = false; $("text").focus();
}

$("f").onsubmit = e => { e.preventDefault(); send($("text").value); };
$("reset").onclick = async () => {
  await fetch("reset?key=" + encodeURIComponent(key), {method: "POST", body: JSON.stringify({sid})});
  if (window.speechSynthesis) speechSynthesis.cancel();
  $("log").innerHTML = '<div class="hint" id="hint">Hội thoại mới. Bạn muốn kể gì nào?</div>';
};

// speech recognition (Chrome / Edge / Safari; needs https or localhost)
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
if (!SR || !window.isSecureContext) {
  $("mic").title = SR ? "Micro cần https hoặc localhost (dùng SSH tunnel)" : "Trình duyệt không hỗ trợ nhận giọng nói";
  $("mic").disabled = true;
} else {
  const rec = new SR(); rec.lang = "vi-VN"; rec.interimResults = true; rec.continuous = false;
  let listening = false;
  rec.onresult = e => {
    const r = e.results[e.results.length - 1]; $("text").value = r[0].transcript;
    if (r.isFinal) send(r[0].transcript);
  };
  rec.onend = () => { listening = false; $("mic").classList.remove("on"); };
  $("mic").onclick = () => {
    if (listening) { rec.stop(); return; }
    if (window.speechSynthesis) speechSynthesis.cancel();
    listening = true; $("mic").classList.add("on"); rec.start();
  };
}
</script></body></html>
"""


def rss_mb():
    """Resident memory of this process now (Linux /proc), or its peak elsewhere (macOS)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except OSError:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # bytes on macOS


def state_kb(d):
    return sum(s.nbytes for s in d.states) / 1e3


class App:
    def __init__(self, args):
        self.base = Dora(args.folder, model=args.model, threads=args.threads, max_ctx=args.max_ctx, spec=args.spec)
        self.key = args.key
        self.max_sessions = args.max_sessions
        self.sessions = OrderedDict()  # sid -> Dora (least recently used first)
        self.lock = threading.Lock()   # one generation at a time: on a small CPU, turns queue up
        self.base.reply("chào bạn")    # warm-up
        self.base = self.base.fork()
        self.rss_start = rss_mb()

    def session(self, sid):
        sid = str(sid)[:64]
        d = self.sessions.pop(sid, None) or self.base.fork()
        self.sessions[sid] = d
        while len(self.sessions) > self.max_sessions:
            self.sessions.popitem(last=False)
        return d


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # the streamed reply ends when the connection closes

        def log_message(self, fmt, *a):
            pass

        def _allowed(self):
            if not app.key:
                return True
            q = self.path.split("?", 1)[1] if "?" in self.path else ""
            ok = any(p == f"key={app.key}" for p in q.split("&"))
            if not ok:
                self.send_error(403, "wrong or missing ?key=")
            return ok

        def _json(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(min(n, 20000)) or b"{}")

        def do_GET(self):
            route = self.path.split("?")[0]
            if route in ("/", "/index.html"):
                if not self._allowed():
                    return
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif route == "/info":
                body = json.dumps({"model": app.base.model_name, "rss_mb": round(rss_mb(), 1),
                                   "rss_start_mb": round(app.rss_start, 1), "sessions": len(app.sessions),
                                   "max_ctx": app.base.max_ctx}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self):
            route = self.path.split("?")[0]
            if not self._allowed():
                return
            req = self._json()
            if route == "/reset":
                with app.lock:
                    app.sessions.pop(str(req.get("sid", ""))[:64], None)
                self.send_response(204)
                self.end_headers()
                return
            if route != "/chat":
                self.send_error(404)
                return
            text = " ".join(str(req.get("text", "")).split())[:500]
            if not text:
                self.send_error(400, "empty message")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            with app.lock:
                d = app.session(req.get("sid", ""))
                rss_before = rss_mb()
                t = time.perf_counter()
                try:
                    for piece in d.deltas(text):
                        self.wfile.write(piece.encode())
                        self.wfile.flush()
                    ms = 1000 * (time.perf_counter() - t)
                    rss = rss_mb()
                    stats = {"tokens": d.last_tokens, "ms": round(ms), "tok_s": round(d.last_tokens / max(ms / 1000, 1e-6)),
                             "rss_mb": round(rss, 1), "rss_delta_kb": round(1000 * (rss - rss_before)),
                             "rss_start_mb": round(app.rss_start, 1), "session_kb": round(state_kb(d)),
                             "sessions": len(app.sessions), "ctx": d.pos, "max_ctx": d.max_ctx, "turns": len(d.history)}
                    self.wfile.write(("\u001e" + json.dumps(stats)).encode())
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the browser left; the turn is still closed by the runtime

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder written by scripts/export_flash.py")
    ap.add_argument("--model", default=None, help="model_int8.onnx or model_int4.onnx (default: int4)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--max_ctx", type=int, default=1024)
    ap.add_argument("--spec", action="store_true", help="MTP speculative decoding (helps int4 a little, costs RAM)")
    ap.add_argument("--max_sessions", type=int, default=64, help="conversations kept in memory (oldest dropped)")
    ap.add_argument("--key", default=None, help="require ?key=... in the URL; 'auto' makes a random one")
    args = ap.parse_args()
    if args.key == "auto":
        args.key = secrets.token_urlsafe(8)
    app = App(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}/"
    print(f"Dora web ({app.base.model_name}) on {args.host}:{args.port} -> {url}" + (f"?key={args.key}" if args.key else ""),
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
