"""Which of two Alpha-Trans models translates more naturally, and which more accurately: a blind pairwise comparison by an LLM judge.
Both models translate the same sentences as the page does (greedy en->vi, beam 4 vi->en); where the outputs differ, the judge sees the source
and the two translations in random order and answers which is more natural and which is more accurate; each pair is asked in both orders and a verdict counts only if it
survives the swap (otherwise a tie).
  judge_natural.py TOK_DIR NAME_A=ENGINE_DIR NAME_B=ENGINE_DIR SET=EN_FILE,VI_FILE [...]       N=300: sentences per set and direction
The judge is JUDGE_API_BASE / JUDGE_API_KEY / JUDGE_API_MODEL from the environment. A judge of the same family as a teacher may favour its style."""
import json, os, random, re, sys, urllib.request, concurrent.futures as cf, sentencepiece as spm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from export_engine import Engine
base, api, model = os.environ["JUDGE_API_BASE"].rstrip("/"), os.environ["JUDGE_API_KEY"], os.environ["JUDGE_API_MODEL"]
sp = spm.SentencePieceProcessor(model_file=f"{sys.argv[1]}/spm.model"); (na, da), (nb, db) = (x.split("=") for x in sys.argv[2:4])
N = int(os.environ.get("N", "300")); rng = random.Random(0); items = []
def tr(E, S, tag, beam): return [sp.decode([q for q in E.translate([tag] + sp.encode(x)[:200] + [3], beam) if q > 3]) for x in S]
sets = []
for a in sys.argv[4:]:
    name, f = a.split("="); en, vi = (open(p, encoding="utf-8").read().splitlines() for p in f.split(",")); pick = rng.sample(range(len(en)), min(N, len(en))); sets.append((name, [en[i] for i in pick], [vi[i] for i in pick]))
out = {}
for who, d in ((na, da), (nb, db)):          # one engine at a time: the native library holds one model
    E = Engine(f"{d}/model.atm")
    for name, en, vi in sets: out[who, name, "en-vi"] = tr(E, en, 4, 1); out[who, name, "vi-en"] = tr(E, vi, 5, 4)
    del E
same = {}
for name, en, vi in sets:
    for d, S in (("en-vi", en), ("vi-en", vi)):
        for s, x, y in zip(S, out[na, name, d], out[nb, name, d]):
            if x.strip() == y.strip(): same[name, d] = same.get((name, d), 0) + 1
            else: flip = rng.random() < 0.5; items.append({"set": name, "d": d, "src": s, "A": y if flip else x, "B": x if flip else y, "flip": flip})
SYS = ("You compare two translations of one spoken sentence (English to Vietnamese, or Vietnamese to English). Answer two questions: "
       "which translation sounds more natural, the way a native speaker would really say it, and which one keeps the meaning of the source more accurately. "
       "Reply with exactly one line: `natural=A|B|T accurate=A|B|T` (T = about the same). Nothing else.")
def ask(src, a, b):
    body = {"model": model, "temperature": 0, "max_tokens": 20, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": f"Source: {src}\nA: {a}\nB: {b}"}],
            **json.loads(os.environ.get("JUDGE_EXTRA", "{}"))}
    for attempt in range(4):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + api}), timeout=300))
            m = re.search(r"natural\s*=\s*([ABT]).*?accurate\s*=\s*([ABT])", r["choices"][0]["message"]["content"], re.S)
            if m: return m.group(1), m.group(2)
        except Exception: pass
    return None
def judge(it):
    """Both orders; a verdict counts only when it survives the swap (a small judge tends to prefer one position), else it is a tie."""
    x, y = ask(it["src"], it["A"], it["B"]), ask(it["src"], it["B"], it["A"])
    if x is None or y is None: return
    sw = {"A": "B", "B": "A", "T": "T"}
    for k, q in enumerate(("nat", "acc")): it[q] = x[k] if x[k] == sw[y[k]] else "T"
with cf.ThreadPoolExecutor(int(os.environ.get("PAR", "8"))) as ex: list(ex.map(judge, items))
who = lambda it, v: "tie" if v == "T" else (nb if (v == "A") == it["flip"] else na)
print(f"judge {model} | {len(items)} differing pairs judged, {sum('nat' not in it for it in items)} without an answer | identical outputs: {sum(same.values())}")
for key in sorted({(it["set"], it["d"]) for it in items}) + [("ALL", "en-vi"), ("ALL", "vi-en")]:
    I = [it for it in items if "nat" in it and it["d"] == key[1] and key[0] in (it["set"], "ALL")]
    line = f"{key[0]:8} {key[1]}: {len(I):4} judged"
    for q, label in (("nat", "more natural"), ("acc", "more accurate")):
        c = {k: sum(who(it, it[q]) == k for it in I) for k in (na, nb, "tie")}; line += f" | {label}: {na} {c[na]}, {nb} {c[nb]}, tie {c['tie']}"
    print(line, flush=True)
json.dump(items, open(os.environ.get("OUT", "/tmp/judge_natural.json"), "w", encoding="utf-8"), ensure_ascii=False)
