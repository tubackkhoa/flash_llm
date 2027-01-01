"""An LLM as the translation teacher for a part of the sources (natural everyday wording), over OpenAI-style chat APIs.
Several providers take turns: LLM_API_BASE / LLM_API_KEY / LLM_API_MODEL, then LLM2_..., LLM3_... from the environment (keys never in files here).
25 numbered sentences go in one request and come back as numbered lines; lines that do not come back are asked again. Resumable.
  python kd_llm.py SRC.txt OUT.jsonl Vietnamese|English [N]      PAR="8,24": requests at once per provider. OUT lines: {"i": line number, "h": translation}"""
import json, os, queue, re, sys, threading, time, urllib.request, urllib.error
src = open(sys.argv[1], encoding="utf-8").read().splitlines(); outf, tgt = sys.argv[2], sys.argv[3]
if len(sys.argv) > 4: src = src[:int(sys.argv[4])]
P = []
for k in ("LLM", "LLM2", "LLM3"):
    if os.environ.get(k + "_API_KEY"): P.append((os.environ[k + "_API_BASE"].rstrip("/"), os.environ[k + "_API_KEY"], os.environ.get(k + "_API_MODEL", "deepseek-flash")))
par = [int(x) for x in os.environ.get("PAR", "8,24").split(",")][:len(P)]; G = int(os.environ.get("GROUP", "25"))
SYS = (f"You are a professional interpreter. Translate each numbered line into natural spoken {tgt}, the way people really say it in conversation, "
       "complete and faithful: no additions, no explanations. Keep names as they are and write numbers the way the source does (digits stay digits, words stay words). "
       "Keep the casing and punctuation style of the source. Reply with the same numbers, one translation per line, and nothing else.")
done = set()
if os.path.exists(outf):
    for l in open(outf, encoding="utf-8"):
        try: done.add(json.loads(l)["i"])
        except ValueError: pass
todo = [i for i in range(len(src)) if i not in done]; q = queue.Queue()
for a in range(0, len(todo), G): q.put((todo[a:a + G], 0))
lock = threading.Lock(); out = open(outf, "a", encoding="utf-8"); st = {"n": 0, "lost": 0, "in": 0, "out": 0, "err": 0}; t0 = time.time()
print(f"{len(src)} sentences, {len(done)} done, {q.qsize()} requests to go, providers: {[(p[0].split('//')[1].split('/')[0], p[2], n) for p, n in zip(P, par)]}", flush=True)
def work(p):
    base, api, model = p; wait = 1.0
    while True:
        try: ids, tries = q.get(timeout=5)
        except queue.Empty:
            if q.unfinished_tasks == 0: return
            continue
        body = {"model": model, "temperature": 0, "max_tokens": 3000, "thinking": {"type": "disabled"},
                "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "\n".join(f"{k + 1}. {src[i]}" for k, i in enumerate(ids))}]}
        got = {}
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + api}), timeout=120))
            for l in r["choices"][0]["message"]["content"].splitlines():
                m = re.match(r"\s*(\d+)[.)]\s*(.+)", l)
                if m and 1 <= int(m.group(1)) <= len(ids): got[ids[int(m.group(1)) - 1]] = m.group(2).strip()
            u = r.get("usage") or {}; wait = 1.0
            with lock: st["in"] += u.get("prompt_tokens", 0); st["out"] += u.get("completion_tokens", 0)
        except Exception as e:
            with lock: st["err"] += 1
            time.sleep(wait); wait = min(wait * 2, 60)          # rate limits and network errors: slow this worker down
        rest = [i for i in ids if i not in got]
        with lock:
            for i, h in got.items(): out.write(json.dumps({"i": i, "h": h}, ensure_ascii=False) + "\n")
            out.flush(); st["n"] += len(got)
            if rest and tries >= 3: st["lost"] += len(rest); rest = []
        if rest: q.put((rest, tries + 1))
        q.task_done()
T = [threading.Thread(target=work, args=(p,), daemon=True) for p, n in zip(P, par) for _ in range(n)]
for t in T: t.start()
while any(t.is_alive() for t in T):
    time.sleep(30); dt = time.time() - t0
    print(f"  {len(done) + st['n']}/{len(src)} | {st['n'] / dt:.1f} sent/s | errors {st['err']} | given up {st['lost']} | tokens in {st['in']} out {st['out']}", flush=True)
print("LLM_DONE", flush=True)
