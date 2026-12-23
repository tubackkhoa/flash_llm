"""Web chat for Dora on a CPU: the ONNX model through scripts/dora_runtime.py, or on a Mac the
project's own engine (engine/dora.cpp) through scripts/dora_native.py, with no other dependency
(Python's own http.server). Replies stream as they are generated; each browser keeps its own conversation (the model state stays on the server between turns). The page can also
listen (speech recognition, vi-VN) and read replies aloud (speech synthesis), to try the voice
loop STT -> Dora -> TTS in a browser.

    python scripts/dora_web.py out/dora_edge --model model_int8.onnx            # http://127.0.0.1:7860
    python scripts/dora_web.py /root/dora_edge --model model_int8.onnx --host 0.0.0.0 --port 7860
    python scripts/dora_web.py out/dora_edge                                    # Mac: the C++ engine if the
        checkpoint is there (out/flash_dora_voice2.pth); --model model_int4.onnx forces onnxruntime
    python scripts/dora_web.py out/qwen_edge/dora_int4                          # Qwen3-0.6B fine-tune
        (a folder with genai_config.json, from scripts/export_qwen.py: runs on scripts/qwen_runtime.py)
    python scripts/dora_web.py lora-0.6b=out/qwen_edge/dora_int4 flash-20m=out/dora_edge
        (several models, NAME=FOLDER: the page gets a model menu; the first one is the default)

Browsers allow the microphone only on https:// or localhost: put the server behind an https
reverse proxy (deploy/Caddyfile: Caddy with a free sslip.io name, no domain needed), or use an
SSH tunnel (ssh -L 7860:127.0.0.1:7860 user@server) and open http://localhost:7860.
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
import dora_native  # noqa: E402
from dora_runtime import Dora  # noqa: E402

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dora_web.html"), encoding="utf-8") as _f:
    PAGE = _f.read()  # shared with engine/web.cpp


def rss_mb():
    """Resident memory of this process now (Linux /proc), or its peak elsewhere (macOS)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except OSError:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # bytes on macOS


def state_kb(d):
    if hasattr(d, "kv_bytes"):  # Qwen, C++ engine: preallocated for max_ctx tokens
        return d.kv_bytes / 1e3
    return sum(s.nbytes for s in d.states) / 1e3


class Slot:
    """One model and its conversations."""

    def __init__(self, name, folder, args):
        self.name = name
        self.qwen = os.path.exists(os.path.join(folder, "genai_config.json"))
        if self.qwen:
            from qwen_runtime import QwenDora
            self.base = QwenDora(folder, threads=args.threads, max_ctx=args.max_ctx)
            vm = getattr(self.base, "vocab_map", None)
            self.detail = "Qwen3-0.6B + LoRA, int4" + (f", lm_head {len(vm):,} token" if vm is not None else "")
            # a Qwen conversation holds a KV cache of max_ctx x ~224 KB: keep only a few in RAM
            self.max_sessions = args.qwen_sessions
        else:
            if (args.model or "").endswith(".pth") or (args.model is None and dora_native.available(folder)):
                self.base = dora_native.NativeDora(folder, model=args.model, threads=args.threads, max_ctx=args.max_ctx)
            else:
                self.base = Dora(folder, model=args.model, threads=args.threads, max_ctx=args.max_ctx, spec=args.spec)
            self.detail = "Flash 20,6M (Mamba-3 + MLA), " + self.base.model_name
            self.max_sessions = args.max_sessions
        self.sessions = OrderedDict()  # sid -> conversation (least recently used first)
        self.base.reply("chào bạn")    # warm-up
        if self.qwen:
            self.base.gen_obj = None   # the template only; each conversation gets its own KV cache
        else:
            self.base = self.base.fork()

    def session(self, sid):
        d = self.sessions.pop(sid, None)
        if d is None:
            while len(self.sessions) >= self.max_sessions:  # free the oldest before allocating
                self.sessions.popitem(last=False)
            d = self.base.fork()
        self.sessions[sid] = d
        return d


class App:
    def __init__(self, args):
        self.slots = OrderedDict()
        for spec in args.folders:
            name, folder = spec.split("=", 1) if "=" in spec else (os.path.basename(os.path.normpath(spec)), spec)
            self.slots[name] = Slot(name, folder, args)
        self.default = next(iter(self.slots))
        self.key = args.key
        self.lock = threading.Lock()   # one generation at a time: on a small CPU, turns queue up
        self.rss_start = rss_mb()

    def slot(self, name):
        return self.slots.get(str(name or "")) or self.slots[self.default]

    def n_sessions(self):
        return sum(len(s.sessions) for s in self.slots.values())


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
                body = json.dumps({"models": [{"name": n, "detail": sl.detail, "max_ctx": sl.base.max_ctx}
                                              for n, sl in app.slots.items()],
                                   "default": app.default, "rss_mb": round(rss_mb(), 1),
                                   "rss_start_mb": round(app.rss_start, 1), "sessions": app.n_sessions()}).encode()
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
                    for sl in app.slots.values():
                        sl.sessions.pop(str(req.get("sid", ""))[:64], None)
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
                d = app.slot(req.get("model")).session(str(req.get("sid", ""))[:64])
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
                             "sessions": app.n_sessions(), "ctx": d.pos, "max_ctx": d.max_ctx, "turns": len(d.history)}
                    self.wfile.write(("\u001e" + json.dumps(stats)).encode())
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the browser left; the turn is still closed by the runtime

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", metavar="[NAME=]FOLDER",
                    help="model folders (scripts/export_flash.py or scripts/export_qwen.py); the first is the default")
    ap.add_argument("--model", default=None, help="a .pth checkpoint (C++ engine; default on a Mac if the folder's is present), model_int8.onnx or model_int4.onnx")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--max_ctx", type=int, default=1024)
    ap.add_argument("--spec", action="store_true", help="onnxruntime: MTP speculative decoding (helps int4 a little, costs RAM); the C++ engine always drafts")
    ap.add_argument("--max_sessions", type=int, default=64, help="Flash conversations kept in memory, oldest dropped")
    ap.add_argument("--qwen_sessions", type=int, default=2,
                    help="Qwen conversations kept in memory (each holds a KV cache of max_ctx x ~224 KB)")
    ap.add_argument("--key", default=None, help="require ?key=... in the URL; 'auto' makes a random one")
    args = ap.parse_args()
    if args.key == "auto":
        args.key = secrets.token_urlsafe(8)
    app = App(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}/"
    print(f"Dora web ({', '.join(app.slots)}) on {args.host}:{args.port} -> {url}" + (f"?key={args.key}" if args.key else ""),
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
