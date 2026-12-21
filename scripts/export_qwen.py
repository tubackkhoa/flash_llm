"""Export a (LoRA fine-tuned) Qwen3 checkpoint to ONNX for a CPU, for scripts/qwen_runtime.py.

    python scripts/export_qwen.py --base out/qwen3-0.6b --adapter out/qwen3_dora_lora \
        --out out/qwen_edge/dora_int4

Steps:
  1. fuse the MLX LoRA adapter into the base weights (mlx_lm fuse) -> <out>_hf (temporary);
  2. onnxruntime-genai model builder: int4 MatMulNBits (block 32, int8 dot products), fused
     GroupQueryAttention with an in-place KV cache, lm_head on the last token only in prefill,
     int4 embedding shared with the lm_head;
  3. trim the output vocabulary (unless --no_trim): the lm_head keeps only tokens that occur
     in Vietnamese text (counted over --count_files) and are written in Latin script, plus the
     256 single-byte tokens and the special tokens. The input embedding keeps every token. The
     lm_head is ~1/4 of the per-token work of Qwen3-0.6B (151,936 x 1024), so this is the
     biggest single CPU speed-up; it also makes Chinese characters impossible in replies.
     The runtime maps logit index -> token id with vocab_map.npy.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np


def ok_char(c):
    o = ord(c)
    return (o < 0x250 or 0x1E00 <= o <= 0x1EFF or 0x300 <= o <= 0x36F or 0x2000 <= o <= 0x206F
            or 0x20A0 <= o <= 0x20CF or o in (0x2122, 0x2026))


def count_tokens(tok_path, files, V):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    cnt = np.zeros(V, np.int64)

    def add(texts):
        for e in tok.encode_batch(texts, add_special_tokens=False):
            np.add.at(cnt, e.ids, 1)

    for f in files:
        buf = []
        if f.endswith(".parquet"):
            import pyarrow.parquet as pq
            t = pq.read_table(f)
            col = [c for c in t.column_names if "text" in c.lower()][0]
            buf = t.column(col).to_pylist()
        else:
            for line in open(f, encoding="utf-8"):
                d = json.loads(line)
                buf += [m["content"] for m in (d.get("conversations") or d.get("messages") or [])]
        for i in range(0, len(buf), 5000):
            add(buf[i:i + 5000])
        print(f"counted {f}: {(cnt > 0).sum()} distinct tokens", flush=True)
    return cnt


def pick_vocab(hf_dir, cnt, min_count):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(hf_dir, "tokenizer.json"))
    keep = set()
    for s, i in tok.get_vocab().items():
        if i >= len(cnt):
            continue
        if len(s) == 1:  # single-byte tokens: any text can still be spelled
            keep.add(i)
            continue
        txt = tok.decode([i])
        if txt and cnt[i] >= min_count and all(ok_char(c) for c in txt):
            keep.add(i)
    for a in json.load(open(os.path.join(hf_dir, "tokenizer.json"), encoding="utf-8"))["added_tokens"]:
        keep.add(a["id"])
    return np.array(sorted(keep), dtype=np.int64)


def trim_onnx(folder, keep):
    """Keep only the `keep` rows of the lm_head MatMulNBits (the input embedding, which the
    builder shares with it for a tied model, keeps all of its rows)."""
    import onnx
    from onnx import numpy_helper
    path = os.path.join(folder, "model.onnx")
    m = onnx.load(path)
    node = next(n for n in m.graph.node if n.op_type == "MatMulNBits" and n.output[0] == "logits")
    init = {i.name: i for i in m.graph.initializer}
    new_inputs = list(node.input[:1])
    for name in node.input[1:]:
        arr = numpy_helper.to_array(init[name])
        t = numpy_helper.from_array(np.ascontiguousarray(arr[keep]), name + "_vi")
        m.graph.initializer.append(t)
        new_inputs.append(t.name)
    del node.input[:]
    node.input.extend(new_inputs)
    for at in node.attribute:
        if at.name == "N":
            at.i = len(keep)
    out = next(o for o in m.graph.output if o.name == "logits")
    out.type.tensor_type.shape.dim[-1].dim_value = len(keep)
    for f in ("model.onnx", "model.onnx.data"):
        os.remove(os.path.join(folder, f))
    onnx.save(m, path, save_as_external_data=True, all_tensors_to_one_file=True, location="model.onnx.data")
    gc = json.load(open(os.path.join(folder, "genai_config.json")))
    gc["model"]["vocab_size"] = int(len(keep))
    pos = {int(t): i for i, t in enumerate(keep)}  # special token ids -> their index in the trimmed logits
    for k in [k for k in gc["model"] if k.endswith("_token_id")]:
        v = gc["model"][k]
        if isinstance(v, list):
            gc["model"][k] = [pos[t] for t in v if t in pos]
        elif isinstance(v, int):
            gc["model"][k] = pos.get(v, 0)
    json.dump(gc, open(os.path.join(folder, "genai_config.json"), "w"), indent=4)
    np.save(os.path.join(folder, "vocab_map.npy"), keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="out/qwen3-0.6b")
    ap.add_argument("--adapter", default=None, help="MLX LoRA adapter folder; none = export the base model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_trim", action="store_true")
    ap.add_argument("--min_count", type=int, default=5)
    ap.add_argument("--count_files", nargs="*", default=[
        "dataset/vi/distill/sft.jsonl", "dataset/vi/sft.jsonl",
        "dataset/vi/raw/vi_000.parquet", "dataset/vi/raw/vi_001.parquet"])
    ap.add_argument("--counts", default=None, help="cached token counts (.npy); computed and saved if missing")
    ap.add_argument("--precision", default="int4")
    ap.add_argument("--block_size", type=int, default=32)
    a = ap.parse_args()

    hf = a.out.rstrip("/") + "_hf"
    if os.path.exists(hf):
        shutil.rmtree(hf)
    if a.adapter:
        subprocess.run([sys.executable, "-m", "mlx_lm", "fuse", "--model", a.base, "--adapter-path", a.adapter,
                        "--save-path", hf], check=True)
        for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            if not os.path.exists(os.path.join(hf, f)) and os.path.exists(os.path.join(a.base, f)):
                shutil.copy(os.path.join(a.base, f), hf)
    else:
        shutil.copytree(a.base, hf, ignore=shutil.ignore_patterns(".cache"))

    keep = None
    if not a.no_trim:
        V = json.load(open(os.path.join(hf, "config.json")))["vocab_size"]
        counts = a.counts or os.path.join(os.path.dirname(a.out.rstrip("/")), "qwen_vi_token_counts.npy")
        cnt = np.load(counts) if os.path.exists(counts) else count_tokens(os.path.join(hf, "tokenizer.json"),
                                                                           a.count_files, V)
        np.save(counts, cnt)
        keep = pick_vocab(hf, cnt, a.min_count)
        print(f"lm_head: {V} -> {len(keep)} tokens", flush=True)

    opts = ["accuracy_level=4", f"block_size={a.block_size}", "prune_lm_head=true", "shared_embeddings=true"]
    subprocess.run([sys.executable, "-m", "onnxruntime_genai.models.builder", "-i", hf, "-o", a.out,
                    "-p", a.precision, "-e", "cpu", "-c", hf + "_cache", "--extra_options", *opts], check=True)
    shutil.rmtree(hf + "_cache", ignore_errors=True)
    if keep is not None:
        trim_onnx(a.out, keep)
    shutil.rmtree(hf, ignore_errors=True)
    print("wrote", a.out, sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
