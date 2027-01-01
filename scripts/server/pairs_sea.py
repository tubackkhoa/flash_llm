import json, re
G = re.compile(r"luôn ở đây|lắng nghe|đồng hành|chia sẻ thêm|nếu bạn cần|nếu cần|hỗ trợ bạn|mình có thể giúp", re.I)
n = sum(1 for l in open("data_sea/new.jsonl", encoding="utf-8")
        if all(len(m["content"]) <= 240 and not G.search(m["content"]) for m in json.loads(l)["conversations"] if m["role"] == "assistant"))
print("clean new conversations:", n)
old = {}
for l in open("dataset/vi_voice/sft.jsonl", encoding="utf-8"):
    d = json.loads(l); old[json.dumps([m["content"] for m in d["conversations"] if m["role"] == "user"], ensure_ascii=False)] = d
pairs = clear = 0
for l in open("data_sea/regen.jsonl", encoding="utf-8"):
    d = json.loads(l); o = old.get(json.dumps([m["content"] for m in d["conversations"] if m["role"] == "user"], ensure_ascii=False))
    if not o: continue
    a = [m["content"] for m in o["conversations"] if m["role"] == "assistant"]
    b = [m["content"] for m in d["conversations"] if m["role"] == "assistant"]
    for x, y in zip(a, b):
        if x.strip() == y.strip(): continue
        pairs += 1
        clear += bool(G.search(y)) and not G.search(x) or len(y) > 1.4 * len(x)
print("DeepSeek-vs-SEA reply pairs:", pairs, "| clearly better DeepSeek (SEA generic or 40% longer):", clear)
