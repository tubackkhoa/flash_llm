import sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
for p in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained(p); m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).cuda().eval()
    x = tok("Kể cho mình nghe một câu chuyện ngắn về chú mèo con.", return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        for rep in range(2):
            cache = DynamicCache(); out = m(x, past_key_values=cache, use_cache=True); nxt = out.logits[:, -1:].argmax(-1)
            torch.cuda.synchronize(); t = time.time()
            for _ in range(128):
                out = m(nxt, past_key_values=cache, use_cache=True); nxt = out.logits[:, -1:].argmax(-1)
            torch.cuda.synchronize(); dt = time.time() - t
        # pure GPU time of one step via CUDA events
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); out = m(nxt, past_key_values=cache, use_cache=True); e.record(); torch.cuda.synchronize()
        B = 8; xb = x.repeat(B, 1); cache = DynamicCache(); out = m(xb, past_key_values=cache, use_cache=True); nb = out.logits[:, -1:].argmax(-1)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(64):
            out = m(nb, past_key_values=cache, use_cache=True); nb = out.logits[:, -1:].argmax(-1)
        torch.cuda.synchronize(); db = time.time() - t
    print(f"{p.split('/')[-1]}: manual decode {128/dt:.1f} tok/s batch1 (one step wall {s.elapsed_time(e):.0f} ms), batch8 {8*64/db:.0f} tok/s total", flush=True)
