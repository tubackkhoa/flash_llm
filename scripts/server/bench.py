# Throughput of one training step (forward + backward + AdamW) on random tokens, for a few model sizes.
import sys, time, os, torch
sys.path.insert(0, sys.argv[1])
from model_flash import FlashConfig, MiniMindFlash
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
SIZES = {"20M": dict(hidden_size=384, intermediate_size=1024, layer_pattern="MAMAMAMA", num_heads=6),
         "40M": dict(hidden_size=512, intermediate_size=1408, layer_pattern="MAMAMAMAMAMA", num_heads=8),
         "68M": dict(hidden_size=768, intermediate_size=2048, layer_pattern="MMMAMMMA", num_heads=8),
         "100M": dict(hidden_size=768, intermediate_size=2048, layer_pattern="MAMAMAMAMAMA", num_heads=8)}
for name in sys.argv[2].split(","):
    torch.manual_seed(0)
    m = MiniMindFlash(FlashConfig(vocab_size=8192, mtp=False, **SIZES[name])).to(dev)
    n = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=dev == "cuda")
    B, T = int(os.environ.get("B", 16)), 1024
    x = torch.randint(0, 8192, (B, T + 1), device=dev)
    def step():
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev != "cpu"):
            loss = m(x[:, :-1], labels=x[:, :-1])["loss"]
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        return loss
    for _ in range(3): step()
    sync = torch.cuda.synchronize if dev == "cuda" else torch.mps.synchronize if dev == "mps" else (lambda: None)
    sync(); t = time.time(); k = 0
    while time.time() - t < float(os.environ.get("SEC", 20)): step(); k += 1
    sync(); dt = time.time() - t
    mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0
    print(f"{dev} {name}: {n/1e6:.1f}M params, batch {B}x{T}, {k*B*T/dt:,.0f} tok/s, {mem:.1f} GB", flush=True)
    del m, opt; torch.cuda.empty_cache() if dev == "cuda" else None
