"""Compare Dora Flash checkpoints with Qwen3 models on the server GPU.

speed: Qwen batch-1 prefill and greedy decode tok/s in bf16 (transformers, KV cache).
bpc:   bits per character on the same Vietnamese text, fair across tokenizers:
  - dora replies: assistant replies of the held-out 1% of the voice SFT set (dataset/vi/distill),
    each scored given the earlier turns of its row, in ChatML (Qwen3-0.6B also gets the empty
    <think></think> block its template puts before a non-thinking reply);
  - vi_chat2 / vi_mix: 1024-token windows from the end of each file (held out from training).
usage: python scripts/eval_bpc.py speed QWEN_DIR...  |  python scripts/eval_bpc.py bpc MODEL...  (.pth or Qwen dir)
"""
import json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "trainer")]
from transformers import AutoModelForCausalLM, AutoTokenizer

N_ROWS, N_WIN = 111, 48
vtok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "model_vi"))
SPECIAL = set(vtok.all_special_ids)


def dora_rows():
    """[(segments)] per row: list of (text, scored) with scored = assistant reply content."""
    d = os.path.join(ROOT, "dataset/vi/distill")
    meta = json.load(open(os.path.join(d, "sft_meta.json")))
    ids = np.fromfile(os.path.join(d, "sft_ids.bin"), dtype=np.uint16).reshape(meta["rows"], 1024)
    mask = np.fromfile(os.path.join(d, "sft_mask.bin"), dtype=np.uint8).reshape(meta["rows"], 1024)
    rows = []
    for r in range(meta["rows"] - N_ROWS, meta["rows"]):
        x, m = ids[r].tolist(), mask[r].tolist()
        while x and x[-1] == 0:  # padding
            x.pop(); m.pop()
        segs, i, ctx = [], 0, []
        while i < len(x):
            if m[i] and x[i] not in SPECIAL:
                j = i
                while j < len(x) and m[j] and x[j] not in SPECIAL:
                    j += 1
                segs.append((vtok.decode(ctx, skip_special_tokens=False), False))
                segs.append((vtok.decode(x[i:j]), True))
                ctx, i = [], j
            else:
                ctx.append(x[i]); i += 1
        rows.append(segs)
    return rows


def text_windows(path):
    a = np.memmap(path, dtype=np.uint16, mode="r")
    a = a[len(a) - N_WIN * 1024:]
    return [vtok.decode(a[k * 1024:(k + 1) * 1024].tolist()) for k in range(N_WIN)]


class Flash:
    def __init__(self, path):
        from model.model_flash import FlashConfig, MiniMindFlash
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.m = MiniMindFlash(FlashConfig(**ck["config"]))
        self.m.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=False)
        self.m.cuda().eval(); self.tok = vtok; self.think = False
        self.n = sum(p.numel() for p in self.m.parameters()) / 1e6

    def logits(self, ids):
        return self.m(torch.tensor([ids], device="cuda"))["logits"][0].float()


class Qwen:
    def __init__(self, path):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        self.think = "Instruct" not in path  # hybrid Qwen3: non-thinking replies start with an empty think block
        self.n = sum(p.numel() for p in self.m.parameters()) / 1e6

    def logits(self, ids):
        return self.m(torch.tensor([ids], device="cuda")).logits[0].float()


def nll(model, segs):
    """Sum of nats over the scored segments, given everything before them."""
    ids, score = [], []
    for text, scored in segs:
        if not text:
            continue
        if scored and model.think and isinstance(model, Qwen):
            t = model.tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
            ids += t; score += [0] * len(t)
        t = model.tok.encode(text, add_special_tokens=False)
        ids += t; score += [int(scored)] * len(t)
    lg = model.logits(ids)
    lp = F.log_softmax(lg[:-1], -1).gather(1, torch.tensor(ids[1:], device="cuda")[:, None])[:, 0]
    s = torch.tensor(score[1:], device="cuda", dtype=torch.bool)
    return -lp[s].sum().item()


def bpc(paths):
    sets = {"dora replies": dora_rows(),
            "vi_chat2": [[(t, True)] for t in text_windows(os.path.join(ROOT, "dataset/vi_chat2/pretrain.bin"))],
            "vi_mix": [[(t, True)] for t in text_windows(os.path.join(ROOT, "dataset/vi_mix/pretrain.bin"))]}
    for name, rows in sets.items():
        chars = sum(len(t) for segs in rows for t, s in segs if s)
        print(f"# {name}: {len(rows)} rows, {chars} scored characters", flush=True)
    for p in paths:
        model = Flash(p) if p.endswith(".pth") else Qwen(p)
        res = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for name, rows in sets.items():
                tot = sum(nll(model, segs) for segs in rows)
                chars = sum(len(t) for segs in rows for t, s in segs if s)
                res.append(f"{name} {tot / math.log(2) / chars:.3f}")
        print(f"{os.path.basename(p.rstrip('/'))} ({model.n:.1f}M): bits/char " + " | ".join(res), flush=True)
        del model; torch.cuda.empty_cache()


def speed(paths):
    msgs = [{"role": "user", "content": "Kể cho mình nghe một câu chuyện ngắn về chú mèo con đi lạc trong thành phố nhé."}]
    for p in paths:
        q = Qwen(p)
        prompt = q.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        x = q.tok(prompt, return_tensors="pt").input_ids.cuda()
        long = torch.randint(1000, 100000, (1, 1024), device="cuda")
        with torch.no_grad():
            q.m.generate(x, max_new_tokens=32, min_new_tokens=32, do_sample=False)  # warm-up
            torch.cuda.synchronize(); t = time.time()
            for _ in range(5):
                q.m(long)
            torch.cuda.synchronize(); pre = 5 * 1024 / (time.time() - t)
            res = {}
            for n in (1, 257):
                torch.cuda.synchronize(); t = time.time()
                out = q.m.generate(x, max_new_tokens=n, min_new_tokens=n, do_sample=False)
                torch.cuda.synchronize(); res[n] = time.time() - t
            dec = 256 / (res[257] - res[1])
        text = q.tok.decode(out[0, x.shape[1]:], skip_special_tokens=True)
        mem = torch.cuda.max_memory_allocated() / 2**30
        print(f"{os.path.basename(p.rstrip('/'))} ({q.n:.0f}M, bf16): prefill {pre:,.0f} tok/s (1024 tokens), "
              f"first token {res[1] * 1000:.0f} ms, decode {dec:.1f} tok/s (batch 1), peak VRAM {mem:.1f} GB", flush=True)
        print("  sample:", text[:300].replace("\n", " "), flush=True)
        del q; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    {"speed": speed, "bpc": bpc}[sys.argv[1]](sys.argv[2:])
