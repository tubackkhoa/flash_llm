"""Alpha-Trans as a static web page: the model runs in the visitor's browser, and any file server can host the folder.

    python alpha_trans/export_engine.py CKPT.pt TOKENIZER_DIR out/alpha_trans_web/models/a9    # a model, once per checkpoint
    python alpha_trans/build_web.py out/alpha_trans_web                                        # the page and the engine around it
    python -m http.server -d out/alpha_trans_web 7863                                          # try it: http://127.0.0.1:7863

Every folder in SITE/models is one model; the page offers them all (models/index.json, written here) and starts with the
smallest one, or with --default ID. The page is web.py's page with its server calls swapped for browser/backend.js: a
worker runs the model on the own engine (engine/alpha_trans.c, built to WebAssembly by engine/build.sh). If a model folder
also holds the ONNX graphs of export_web.py, ONNX Runtime Web is added (npm, or --ort DIR = the "dist" folder of the
onnxruntime-web package) and ?engine=ort uses it.
--tts is a built Flash-TTS page (chotu-tts/out/web); it is copied to SITE/tts so that translations are spoken, "" = text only.
"""
import hashlib, argparse, json, os, re, shutil, subprocess, sys, tarfile, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ORT_VERSION = "1.31.1"; ORT_FILES = ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site"); ap.add_argument("--ort", default=""); ap.add_argument("--default", default=""); ap.add_argument("--tts", default=str(HERE.parents[1] / "chotu-tts/out/web"))
    a = ap.parse_args(); site = Path(a.site)
    models = []
    for d in sorted(p for p in (site / "models").glob("*") if (p / "vocab.json").exists()):
        v = json.loads((d / "vocab.json").read_text(encoding="utf-8")); p = v["params_m"]      # "label" in vocab.json: a name of your own for the switch
        models.append({"id": d.name, "label": v.get("label") or (f"{p:.1f}".replace(".", ",") if p < 10 else f"{p:.0f}") + "M", "dir": f"models/{d.name}/", "params_m": p,
                       "mb": v.get("bytes", 0) / 1e6, "bits": v.get("bits", 8), "own": "model" in v, "onnx": (d / "encoder.onnx").exists()})
    if not models: sys.exit(f"{site}/models holds no model: run export_engine.py first")
    models.sort(key=lambda m: (m["id"] != a.default, m["params_m"])); own, onnx = any(m["own"] for m in models), any(m["onnx"] for m in models)
    (site / "models/index.json").write_text(json.dumps([{k: m[k] for k in ("id", "label", "dir", "params_m", "mb", "bits")} for m in models], ensure_ascii=False), encoding="utf-8")
    sys.path.insert(0, str(HERE)); from web import PAGE
    page, n = re.subn(r"/\*BACKEND\*/.*?/\*END\*/", lambda _: (HERE / "browser/backend.js").read_text(encoding="utf-8").strip(), PAGE, flags=re.S); assert n == 1
    if (site / "mt").exists(): shutil.rmtree(site / "mt")
    files = [HERE / "browser" / f for f in ["worker.js", "tokenizer.js"] + ["engine_wasm.js"] * own + ["engine_ort.js"] * onnx]
    if own:
        subprocess.run(["sh", str(HERE / "engine/build.sh")], check=True, stdout=subprocess.DEVNULL); files.append(HERE / "engine/build/alpha_trans.wasm")
    # The release is named after its contents (page, engine, models): the scripts get new addresses, and an open or stored page sees the change.
    h = hashlib.sha256(page.encode())
    for f in files + sorted((site / "models").glob("*/*")): h.update(f.read_bytes())
    build = h.hexdigest()[:10]; (site / "mt" / build).mkdir(parents=True)
    for f in files: shutil.copy(f, site / "mt" / build / f.name)
    (site / "version.json").write_text(json.dumps(build))
    n = page.count("<script>"); assert n == 1
    (site / "index.html").write_text(page.replace("<script>", f'<script>\nconst BUILD="{build}";', 1), encoding="utf-8")
    ort = site / "ort"
    if not onnx: shutil.rmtree(ort, ignore_errors=True)
    elif a.ort or not all((ort / f).exists() for f in ORT_FILES):
        ort.mkdir(exist_ok=True)
        if a.ort:
            for f in ORT_FILES: shutil.copy(Path(a.ort) / f, ort / f)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                subprocess.run(["npm", "pack", f"onnxruntime-web@{ORT_VERSION}", "--silent"], cwd=tmp, check=True)
                with tarfile.open(next(Path(tmp).glob("*.tgz"))) as t:
                    for f in ORT_FILES: (ort / f).write_bytes(t.extractfile(f"package/dist/{f}").read())
    if (site / "tts").exists(): shutil.rmtree(site / "tts")
    if a.tts and (Path(a.tts) / "version.json").exists(): shutil.copytree(a.tts, site / "tts", ignore=shutil.ignore_patterns("index.html"))
    size = lambda d: sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file()) / 1e6
    print(f"{site}: models " + ", ".join(f"{m['id']} ({m['label']}) {size(site / m['dir']):.1f} MB" for m in models) + ", " +
          ", ".join(f"{d} {size(site / d):.1f} MB" for d in ("ort", "mt", "tts") if (site / d).exists()) + f", total {size(site):.1f} MB")

if __name__ == "__main__":
    main()
