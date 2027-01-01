"""Alpha-Trans as a static web page: the model runs in the visitor's browser, and any file server can host the folder.

    python alpha_trans/export_engine.py CKPT.pt TOKENIZER_DIR out/alpha_trans_web/model    # the model, once per checkpoint
    python alpha_trans/build_web.py out/alpha_trans_web                                    # the page and the engine around it
    python -m http.server -d out/alpha_trans_web 7863                                      # try it: http://127.0.0.1:7863

The page is web.py's page with its server calls swapped for browser/backend.js: a worker runs the model on the own engine
(engine/alpha_trans.c, built to WebAssembly by engine/build.sh). If SITE/model also holds the ONNX graphs of export_web.py,
ONNX Runtime Web is added (npm, or --ort DIR = the "dist" folder of the onnxruntime-web package) and ?engine=ort uses it.
--tts is a built Flash-TTS page (chotu-tts/out/web); it is copied to SITE/tts so that translations are spoken, "" = text only.
"""
import argparse, os, re, shutil, subprocess, sys, tarfile, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ORT_VERSION = "1.31.1"; ORT_FILES = ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("site"); ap.add_argument("--ort", default=""); ap.add_argument("--tts", default=str(HERE.parents[1] / "chotu-tts/out/web"))
    a = ap.parse_args(); site = Path(a.site)
    own, onnx = (site / "model/model.atm").exists(), (site / "model/encoder.onnx").exists()
    if not (own or onnx) or not (site / "model/vocab.json").exists(): sys.exit(f"{site}/model holds no model: run export_engine.py first")
    sys.path.insert(0, str(HERE)); from web import PAGE
    page, n = re.subn(r"/\*BACKEND\*/.*?/\*END\*/", lambda _: (HERE / "browser/backend.js").read_text(encoding="utf-8").strip(), PAGE, flags=re.S); assert n == 1
    (site / "index.html").write_text(page, encoding="utf-8")
    if (site / "mt").exists(): shutil.rmtree(site / "mt")
    (site / "mt").mkdir()
    for f in ["worker.js", "tokenizer.js"] + ["engine_wasm.js"] * own + ["engine_ort.js"] * onnx: shutil.copy(HERE / "browser" / f, site / "mt" / f)
    if own:
        subprocess.run(["sh", str(HERE / "engine/build.sh")], check=True, stdout=subprocess.DEVNULL); shutil.copy(HERE / "engine/build/alpha_trans.wasm", site / "mt/alpha_trans.wasm")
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
    print(f"{site}: " + ", ".join(f"{d} {size(site / d):.1f} MB" for d in ("model", "ort", "mt", "tts") if (site / d).exists()) + f", total {size(site):.1f} MB")

if __name__ == "__main__":
    main()
