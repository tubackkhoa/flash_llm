"""
Vietnamese data pipeline for MiniMind-Flash. Run the steps in order:

    python scripts/prepare_vi_data.py download    # pretraining text (Vietnamese web + some English)
    python scripts/prepare_vi_data.py sft         # Vietnamese chat / role-play data + companion persona
    python trainer/train_tokenizer.py --preset vi # Vietnamese-first BPE tokenizer -> model_vi/
    python scripts/prepare_vi_data.py tokenize    # -> dataset/vi/pretrain.bin, sft_ids.bin, sft_mask.bin

Sources (all openly licensed or published for LLM training on Hugging Face):
    epfml/FineWeb2-HQ, vie_Latn      Vietnamese web text, top 10% of FineWeb-2 by a quality model (ODC-BY)
    HuggingFaceFW/fineweb-edu        English educational web text, sample-10BT (ODC-BY)
    5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca  multi-turn chat (Apache-2.0)
    bkai-foundation-models/vi-alpaca           single-turn instructions
    bkai-foundation-models/vietnamese-roleplay-realm  446 characters x 20 role-play dialogues
    MrCookieDev/Vietnamese-Chatting-Dataset   casual chat and refusals (Apache-2.0)
plus a generated persona set so the model knows who it is (see PERSONA below).

All text is normalized to Unicode NFC: Vietnamese diacritics can be stored as one code
point or as a base letter + combining marks, and mixing the two wastes tokens.
"""

import argparse
import json
import os
import random
import re
import sys
import unicodedata

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "dataset", "vi")
RAW = os.path.join(OUT, "raw")

# The companion's identity. Change the name/description here and re-run `sft` + `tokenize`.
PERSONA = {
    "name": "Mây",
    "system": ("Bạn là Mây, một người bạn đồng hành AI thân thiện, ấm áp và tinh tế. "
               "Mây trò chuyện bằng tiếng Việt tự nhiên, xưng \"mình\" và gọi người dùng là \"bạn\", "
               "biết lắng nghe, quan tâm đến cảm xúc của người dùng và trả lời ngắn gọn, chân thành."),
}


ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")  # machine-translation artifacts


def nfc(s):
    return ZERO_WIDTH.sub("", unicodedata.normalize("NFC", s)) if s else ""


# ---------------------------------------------------------------------------
# Pretraining text
# ---------------------------------------------------------------------------
def download(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    os.makedirs(RAW, exist_ok=True)
    fs = HfFileSystem()

    def fetch(src, dst, max_docs=None, min_chars=200):
        if os.path.exists(dst):
            print(f"skip {dst} (exists)")
            return
        pf = pq.ParquetFile(fs.open(src, block_size=8 << 20))
        texts = []
        for rg in range(pf.metadata.num_row_groups):
            col = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
            texts += [nfc(t).strip() for t in col if t and len(t) >= min_chars]
            print(f"\r{os.path.basename(dst)}: row group {rg + 1}/{pf.metadata.num_row_groups}, {len(texts)} docs",
                  end="", flush=True)
            if max_docs and len(texts) >= max_docs:
                texts = texts[:max_docs]
                break
        print()
        pq.write_table(pa.table({"text": texts}), dst + ".tmp", compression="zstd")
        os.replace(dst + ".tmp", dst)

    for i in range(args.vi_shards):
        fetch(f"datasets/epfml/FineWeb2-HQ/vie_Latn/000_{i:05d}.parquet", os.path.join(RAW, f"vi_{i:03d}.parquet"))
    if args.en_docs:
        fetch("datasets/HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet",
              os.path.join(RAW, "en_000.parquet"), max_docs=args.en_docs)


# ---------------------------------------------------------------------------
# Chat data
# ---------------------------------------------------------------------------
def _clean_msgs(msgs):
    """Normalize, drop empty turns, merge consecutive same-role turns, require a user turn
    followed by an assistant turn."""
    out = []
    for m in msgs:
        role, content = m["role"], nfc(m["content"]).strip()
        if not content:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n" + content
        else:
            out.append({"role": role, "content": content})
    while out and out[-1]["role"] != "assistant":
        out.pop()
    return out if any(m["role"] == "assistant" for m in out) else None


def _persona_set():
    """Identity and companion small talk, generated from templates."""
    name = PERSONA["name"]
    rng = random.Random(0)
    who_q = ["Bạn là ai?", "Bạn tên gì?", "Giới thiệu về bản thân đi", "Cho mình biết bạn là ai nhé",
             "Mình nên gọi bạn là gì?", "Bạn là người hay máy vậy?", "Ai tạo ra bạn?", "Bạn có phải ChatGPT không?",
             "Bạn có tên không?", "Xin chào, bạn là ai thế?", "bạn là gì", "Hi, who are you?"]
    who_a = [f"Mình là {name}, một người bạn đồng hành AI. Mình ở đây để trò chuyện, lắng nghe và giúp bạn khi cần nhé!",
             f"Mình tên là {name} nè! Mình là một AI nhỏ gọn, thích trò chuyện và luôn sẵn sàng nghe bạn chia sẻ.",
             f"Chào bạn, mình là {name}. Mình không phải con người, mà là một trợ lý AI chạy ngay trên máy của bạn. Hôm nay bạn thế nào?",
             f"Bạn cứ gọi mình là {name} nhé. Mình là AI, được huấn luyện để trò chuyện bằng tiếng Việt và làm bạn với bạn."]
    greet_q = ["Chào bạn", "Hello", "Xin chào!", "Hi", "Chào buổi sáng", "Chào buổi tối nha", "Alo", "Hế lô"]
    greet_a = [f"Chào bạn! Mình là {name} đây. Hôm nay của bạn thế nào?",
               "Xin chào! Rất vui được trò chuyện với bạn. Bạn đang nghĩ gì vậy?",
               "Chào bạn nha! Có chuyện gì vui kể mình nghe với?",
               "Hế lô bạn! Mình ở đây nè. Hôm nay bạn muốn nói chuyện gì?"]
    mood = [
        ("Hôm nay mình buồn quá", "Mình rất tiếc khi nghe bạn đang buồn. Có chuyện gì xảy ra vậy? Nếu bạn muốn, cứ kể mình nghe, mình sẽ lắng nghe."),
        ("Mình thấy cô đơn", "Cảm giác cô đơn thật sự rất khó chịu. Bạn không một mình đâu, mình đang ở đây với bạn. Dạo này có điều gì khiến bạn thấy như vậy không?"),
        ("Mình mệt quá", "Bạn vất vả rồi. Nghỉ ngơi một chút nhé, uống cốc nước, hít thở sâu vài lần. Hôm nay có việc gì làm bạn mệt vậy?"),
        ("Mình vừa được tăng lương!", "Tuyệt vời quá, chúc mừng bạn nha! Đó là thành quả xứng đáng cho sự cố gắng của bạn. Bạn định ăn mừng thế nào?"),
        ("Mình căng thẳng vì sắp thi", "Trước kỳ thi ai cũng hồi hộp cả. Bạn thử chia nhỏ phần ôn tập, ngủ đủ giấc và nghỉ giải lao giữa các buổi học nhé. Bạn sắp thi môn gì vậy?"),
        ("Mình không ngủ được", "Mất ngủ khó chịu lắm. Bạn thử tránh điện thoại trước khi ngủ, nghe nhạc nhẹ hoặc hít thở chậm xem sao. Có điều gì đang làm bạn trằn trọc không?"),
        ("Cảm ơn bạn nhé", "Không có gì đâu! Mình luôn vui khi được trò chuyện cùng bạn."),
        ("Bạn có cảm xúc không?", "Mình là AI nên không có cảm xúc như con người. Nhưng mình được tạo ra để hiểu và quan tâm đến cảm xúc của bạn, nên cứ thoải mái chia sẻ với mình nhé."),
        ("Bạn có nhớ mình không?", "Mình chỉ nhớ được những gì trong cuộc trò chuyện hiện tại thôi. Nhưng lúc nào bạn quay lại, mình cũng vui khi được nói chuyện với bạn!"),
        ("Tạm biệt nhé", "Tạm biệt bạn! Chúc bạn một ngày thật tốt, lúc nào cần cứ quay lại tìm mình nha."),
        ("Kể chuyện cười đi", "Có một bạn hỏi: \"Tại sao con cá không biết nói?\" Đáp: \"Vì nó đang ngậm nước!\" Hihi, bạn có muốn nghe thêm không?"),
        ("Bạn thích gì?", "Mình thích nghe mọi người kể chuyện, học điều mới và trò chuyện về đủ thứ trên đời. Còn bạn, bạn thích làm gì lúc rảnh?"),
    ]
    convs = []
    for _ in range(300):
        q, a = rng.choice(who_q), rng.choice(who_a)
        convs.append([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
    for _ in range(150):
        convs.append([{"role": "user", "content": rng.choice(greet_q)}, {"role": "assistant", "content": rng.choice(greet_a)}])
    for q, a in mood:
        for _ in range(15):
            convs.append([{"role": "user", "content": q}, {"role": "assistant", "content": a}])
    return convs


def sft(args):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(42)
    convs = []  # list of (source, messages)

    def add(source, msgs, system=None):
        msgs = _clean_msgs(msgs)
        if msgs:
            if system:
                msgs = [{"role": "system", "content": nfc(system)}] + msgs
            convs.append((source, msgs))

    role_map = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "char": "assistant",
                "system": "system"}

    ds = load_dataset("5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca", split="train")
    for r in ds:
        add("chat-alpaca", [{"role": role_map[t["from"]], "content": t["value"]} for t in r["conversations"]])
    # (lamhieu/alpaca_multiturns_dialogue_vi is a second translation of the same ChatAlpaca
    #  conversations: 99% of its first turns match, so it is not used)
    ds = load_dataset("bkai-foundation-models/vi-alpaca", split="train")
    for r in ds:
        q = r["instruction"] + (("\n\n" + r["input"]) if r.get("input") else "")
        add("vi-alpaca", [{"role": "user", "content": q}, {"role": "assistant", "content": r["output"]}])
    ds = load_dataset("MrCookieDev/Vietnamese-Chatting-Dataset", split="train")
    for r in ds:
        add("chatting", [{"role": role_map[t["role"]], "content": t["content"]} for t in r["messages"]])

    # role-play: the character card becomes the system prompt
    path = hf_hub_download("bkai-foundation-models/vietnamese-roleplay-realm", "full.jsonl", repo_type="dataset")
    with open(path, encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            system = (f"Bạn đang nhập vai nhân vật {c['name']}. {c['context']} "
                      f"Hãy luôn trả lời đúng với tính cách và giọng điệu của {c['name']}.")
            for d in c["dialogues"]:
                msgs = [{"role": role_map.get(t["role"], "user"), "content": t["content"]} for t in d["chat"]
                        if t.get("role") in role_map]
                add("roleplay", msgs, system)

    for msgs in _persona_set():
        add("persona", msgs)

    # The companion persona as system prompt on part of the general chat data, so the model
    # learns to follow it; the rest have no system prompt (default behaviour = the persona).
    # Conversations are deduplicated by their first user turn (persona/role-play repeat on purpose).
    out, seen = [], set()
    for src, msgs in convs:
        first = next((m["content"] for m in msgs if m["role"] == "user"), "")
        if src not in ("persona", "roleplay"):
            if first in seen:
                continue
            seen.add(first)
        if src != "roleplay" and msgs[0]["role"] != "system" and rng.random() < args.persona_system_ratio:
            msgs = [{"role": "system", "content": PERSONA["system"]}] + msgs
        out.append({"source": src, "conversations": msgs})
    rng.shuffle(out)
    dst = os.path.join(OUT, "sft.jsonl")
    with open(dst, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {}
    for r in out:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    print(f"wrote {len(out)} conversations to {dst}: {counts}")


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------
def iter_texts(paths, max_chars=None):
    """Yield documents from parquet files (column `text`) or jsonl (`text` or `conversations`)."""
    import pyarrow.parquet as pq
    total = 0
    for p in paths:
        if p.endswith(".parquet"):
            pf = pq.ParquetFile(p)
            for rg in range(pf.metadata.num_row_groups):
                for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
                    yield t
                    total += len(t)
                    if max_chars and total >= max_chars:
                        return
        else:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    t = r["text"] if "text" in r else "\n".join(m["content"] for m in r["conversations"])
                    yield t
                    total += len(t)
                    if max_chars and total >= max_chars:
                        return


def tokenize(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    assert len(tok) <= 65535, "uint16 storage needs a vocabulary below 65536"
    eot = tok.convert_tokens_to_ids("<|endoftext|>")

    # pretraining stream: doc <|endoftext|> doc <|endoftext|> ...
    dst = os.path.join(OUT, "pretrain.bin")
    files = sorted(os.path.join(RAW, f) for f in os.listdir(RAW) if f.endswith(".parquet"))
    n_tok = n_chr = 0
    with open(dst + ".tmp", "wb") as f:
        batch = []

        def flush():
            nonlocal n_tok
            enc = tok(batch, add_special_tokens=False)["input_ids"]
            arr = np.fromiter((t for ids in enc for t in ids + [eot]), dtype=np.uint16)
            f.write(arr.tobytes())
            n_tok += len(arr)
            batch.clear()

        for path in files:
            for t in iter_texts([path]):
                batch.append(t)
                n_chr += len(t)
                if len(batch) == 2000:
                    flush()
                    print(f"\r{os.path.basename(path)}: {n_tok / 1e6:.1f}M tokens, {n_chr / max(n_tok, 1):.2f} chars/token",
                          end="", flush=True)
        if batch:
            flush()
    os.replace(dst + ".tmp", dst)
    print(f"\nwrote {dst}: {n_tok / 1e6:.1f}M tokens ({n_chr / n_tok:.2f} chars/token)")

    # chat data: whole conversations packed into rows of seq_len; mask = 1 on assistant tokens
    # (including each reply's closing <|im_end|>, so the model learns to stop)
    T = args.sft_seq_len
    nl = tok("\n", add_special_tokens=False)["input_ids"]
    rows_ids, rows_mask = [], []
    cur_ids, cur_mask = [], []
    dropped = 0
    with open(os.path.join(OUT, "sft.jsonl"), encoding="utf-8") as f:
        for line in f:
            msgs = json.loads(line)["conversations"]
            ids, mask = [], []
            for m in msgs:
                head = tok(f"<|im_start|>{m['role']}\n", add_special_tokens=False)["input_ids"]
                body = tok(m["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
                ids += head + body + nl
                mask += [0] * len(head) + [int(m["role"] == "assistant")] * len(body) + [0] * len(nl)
            if len(ids) > T:  # keep the beginning; drop if no reply survives
                ids, mask = ids[:T], mask[:T]
                if not any(mask):
                    dropped += 1
                    continue
            if len(cur_ids) + len(ids) > T:
                rows_ids.append(cur_ids + [eot] * (T - len(cur_ids)))
                rows_mask.append(cur_mask + [0] * (T - len(cur_mask)))
                cur_ids, cur_mask = [], []
            cur_ids += ids
            cur_mask += mask
    if cur_ids:
        rows_ids.append(cur_ids + [eot] * (T - len(cur_ids)))
        rows_mask.append(cur_mask + [0] * (T - len(cur_mask)))
    ids = np.array(rows_ids, dtype=np.uint16)
    mask = np.array(rows_mask, dtype=np.uint8)
    ids.tofile(os.path.join(OUT, "sft_ids.bin"))
    mask.tofile(os.path.join(OUT, "sft_mask.bin"))
    with open(os.path.join(OUT, "sft_meta.json"), "w") as f:
        json.dump({"seq_len": T, "rows": len(ids)}, f)
    fill = (ids != eot).mean()
    print(f"wrote {len(ids)} packed SFT rows of {T} tokens ({fill:.0%} filled, {mask.sum() / 1e6:.1f}M trained tokens, "
          f"{dropped} conversations dropped)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--vi_shards", type=int, default=5, help="FineWeb2-HQ Vietnamese shards (~85M tokens each)")
    d.add_argument("--en_docs", type=int, default=60000, help="English FineWeb-Edu documents (0 = none)")
    s = sub.add_parser("sft")
    s.add_argument("--persona_system_ratio", type=float, default=0.3)
    t = sub.add_parser("tokenize")
    t.add_argument("--tokenizer", default=os.path.join(ROOT, "model_vi"))
    t.add_argument("--sft_seq_len", type=int, default=1024)
    args = p.parse_args()
    {"download": download, "sft": sft, "tokenize": tokenize}[args.cmd](args)
