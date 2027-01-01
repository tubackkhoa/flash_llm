import sys, time, torch, warnings
from transformers import AutoModelForCausalLM, AutoTokenizer
p = sys.argv[1]
tok = AutoTokenizer.from_pretrained(p); m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).cuda().eval()
print("attn impl:", m.config._attn_implementation, flush=True)
x = tok("Kể cho mình nghe một câu chuyện ngắn về chú mèo con.", return_tensors="pt").input_ids.cuda()
m.forward = torch.compile(m.forward, mode="reduce-overhead", fullgraph=True)
kw = dict(do_sample=False, cache_implementation="static", max_new_tokens=129, min_new_tokens=129)
with torch.no_grad():
    for k in range(3):
        torch.cuda.synchronize(); t = time.time(); m.generate(x, **{**kw, "max_new_tokens": 1, "min_new_tokens": 1}); torch.cuda.synchronize(); t1 = time.time() - t
        t = time.time(); o = m.generate(x, **kw); torch.cuda.synchronize(); t2 = time.time() - t
        print(f"{p.split('/')[-1]} run {k}: compiled+static decode {128/(t2-t1):.1f} tok/s batch1", flush=True)
        print("  text:", tok.decode(o[0, x.shape[1]:x.shape[1]+50]).replace("\n", " ")[:160], flush=True)
