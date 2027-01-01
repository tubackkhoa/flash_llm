import sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
p = sys.argv[1]
tok = AutoTokenizer.from_pretrained(p); m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).cuda().eval()
x = tok("Kể cho mình nghe một câu chuyện ngắn về chú mèo con.", return_tensors="pt").input_ids.cuda(); n = x.shape[1]
with torch.no_grad():
    cache = StaticCache(config=m.config, max_cache_len=512)
    out = m(x, past_key_values=cache, cache_position=torch.arange(n, device="cuda"), use_cache=True)
    ids = out.logits[:, -1:].argmax(-1); pos = torch.tensor([n], device="cuda")
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            lg = m(ids, past_key_values=cache, cache_position=pos, use_cache=True).logits
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        lg = m(ids, past_key_values=cache, cache_position=pos, use_cache=True).logits
    toks = []
    torch.cuda.synchronize(); t = time.time()
    for _ in range(256):
        g.replay(); nxt = lg[:, -1:].argmax(-1); ids.copy_(nxt); pos.add_(1); toks.append(nxt)
    torch.cuda.synchronize(); dt = time.time() - t
print(f"{p.split('/')[-1]}: CUDA-graph decode {256/dt:.1f} tok/s batch1 ({dt/256*1000:.1f} ms/token)", flush=True)
print("  text:", tok.decode(torch.cat(toks, 1)[0][:60]).replace("\n", " ")[:200], flush=True)
