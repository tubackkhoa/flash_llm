"""
Preference pairs for trainer/train_flash_dpo.py from two teachers that answered the same user turns:
the original voice SFT data (DeepSeek-V4-Flash, chosen) and the same conversations with every reply
rewritten by a weaker local teacher (SEA-LION v5 9B, rejected; gen_teacher.py regen).

Both replies are put in the original (chosen) conversation's context. A pair is kept only when the
chosen reply is clearly better by the faults measured on the weaker teacher: a stock phrase
("luôn ở đây", "lắng nghe"...) that the chosen reply does not use, or 40% more length.

python scripts/build_dpo_pairs.py --chosen dataset/vi_voice/sft.jsonl --rejected data_sea/regen.jsonl --out data_sea/dpo_pairs.jsonl
"""
import argparse, json, re

STOCK = re.compile(r"luôn ở đây|lắng nghe|đồng hành|chia sẻ thêm|nếu bạn cần|nếu cần|hỗ trợ bạn|mình có thể giúp", re.I)


def users(d):
    return json.dumps([m["content"] for m in d["conversations"] if m["role"] == "user"], ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chosen", required=True)
    ap.add_argument("--rejected", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--len_ratio", type=float, default=1.4)
    args = ap.parse_args()

    chosen = {}
    for line in open(args.chosen, encoding="utf-8"):
        d = json.loads(line)
        chosen[users(d)] = d
    n = kept = stock = longer = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for line in open(args.rejected, encoding="utf-8"):
            r = json.loads(line)
            c = chosen.get(users(r))
            if not c:
                continue
            bad = [m["content"] for m in r["conversations"] if m["role"] == "assistant"]
            k = 0
            for i, m in enumerate(c["conversations"]):
                if m["role"] != "assistant" or k >= len(bad):
                    continue
                good, worse = m["content"].strip(), bad[k].strip()
                k += 1
                n += 1
                s = bool(STOCK.search(worse)) and not STOCK.search(good)
                g = len(worse) > args.len_ratio * len(good)
                if good == worse or not (s or g) or c["conversations"][i - 1]["role"] != "user":
                    continue
                stock += s
                longer += g
                kept += 1
                f.write(json.dumps({"context": c["conversations"][:i], "chosen": good, "rejected": worse,
                                    "source": c.get("source", "")}, ensure_ascii=False) + "\n")
    print(f"{kept} pairs of {n} ({stock} stock phrase, {longer} longer) -> {args.out}")


if __name__ == "__main__":
    main()
