import json, re, collections, sys, random
P = {"old": "dataset/vi_voice/sft.jsonl", "regen": "data_sea/regen.jsonl", "new": "data_sea/new.jsonl"}
GEN = re.compile(r"luôn ở đây|lắng nghe|đồng hành|chia sẻ thêm|nếu bạn cần|nếu cần|hỗ trợ bạn|mình có thể giúp", re.I)
for k, p in P.items():
    L = [json.loads(l) for l in open(p, encoding="utf-8")]
    src = collections.Counter(d["source"].split(":")[0][:22] for d in L)
    reps = [m["content"] for d in L for m in d["conversations"] if m["role"] == "assistant"]
    us = [m["content"] for d in L for m in d["conversations"] if m["role"] == "user"]
    turns = [sum(m["role"] == "assistant" for m in d["conversations"]) for d in L]
    q = sum(r.rstrip().endswith("?") for r in reps) / len(reps)
    g = sum(bool(GEN.search(r)) for r in reps) / len(reps)
    print(f"== {k}: {len(L)} conv, {len(reps)} replies, turns/conv {sum(turns)/len(L):.2f}, "
          f"reply chars {sum(map(len,reps))/len(reps):.0f}, user chars {sum(map(len,us))/len(us):.0f}, "
          f"ends '?' {q:.0%}, generic phrase {g:.0%}")
    print("   sources:", src.most_common(8))
# a regen multi-turn example next to its original
old = {json.dumps([m["content"] for m in d["conversations"] if m["role"]=="user"], ensure_ascii=False): d for d in map(json.loads, open(P["old"], encoding="utf-8"))}
rg = [json.loads(l) for l in open(P["regen"], encoding="utf-8")]
random.seed(3)
multi = [d for d in rg if sum(m["role"]=="user" for m in d["conversations"]) >= 3]
for d in random.sample(multi, 2):
    key = json.dumps([m["content"] for m in d["conversations"] if m["role"]=="user"], ensure_ascii=False)
    o = old.get(key)
    print("\n--- REGEN", d["source"])
    for m in d["conversations"][:7]: print(f"  {m['role'][0]}: {m['content'][:160]}")
    if o:
        print("--- ORIGINAL")
        for m in o["conversations"][:7]: print(f"  {m['role'][0]}: {m['content'][:160]}")
n = [json.loads(l) for l in open(P["new"], encoding="utf-8")]
print("\n--- NEW example")
for m in random.choice(n)["conversations"][:7]: print(f"  {m['role'][0]}: {m['content'][:160]}")
