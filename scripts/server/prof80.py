import sys, os, time, collections, torch, ctypes, glob
sys.path.insert(0, os.path.expanduser("~/flash-bench/minimind"))
from model.model_flash import FlashConfig, MiniMindFlash
import triton.experimental.gluon.language.nvidia as g
base = os.path.dirname(g.__file__)
for d in sorted(glob.glob(base + "/*")):
    if os.path.isdir(d) and not d.endswith("__pycache__"):
        print("gluon", os.path.basename(d), [os.path.basename(x)[:-3] for x in sorted(glob.glob(d + "/*.py"))])
cu = ctypes.CDLL("/usr/lib/wsl/lib/libcuda.so.1"); cu.cuInit(0)
def attr(n):
    v = ctypes.c_int(); cu.cuDeviceGetAttribute(ctypes.byref(v), n, 0); return v.value
print("cluster launch", attr(120), "| smem/block optin", attr(97), "| core clock kHz", attr(13))
ck = torch.load(os.path.expanduser("~/flash-bench/minimind/out/f40_voice2.pth"), map_location="cpu")["config"]
cfg = {**ck, "layer_pattern": "MAMAMAMAMAMAMAMAMAMA", "mtp_weight": 0.0}
print("chunk", cfg.get("chunk_size"), "heads/state", {k: cfg[k] for k in cfg if "head" in k or "state" in k or "latent" in k or "rope" in k})
m = MiniMindFlash(FlashConfig(**cfg)).cuda().train()
x = torch.randint(0, 8192, (8, 1024), device="cuda")
def step():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(x, labels=x)
    out["loss"].backward()
for _ in range(3): step()
torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    for _ in range(3): step()
    torch.cuda.synchronize()
ev = [e for e in prof.key_averages() if e.device_type.name == "CUDA"]
tot = sum(e.self_device_time_total for e in ev)
cat = collections.Counter(); cnt = collections.Counter()
def kind(n):
    n = n.lower()
    if "gemm" in n or "cutlass" in n or "sm80_xmma" in n or "cublas" in n or "nvjet" in n: return "matmul (cuBLAS)"
    if "flash" in n or "fmha" in n or "attention" in n or "sdpa" in n: return "attention (SDPA)"
    if "softmax" in n or "cross_entropy" in n or "nll" in n or "log_softmax" in n: return "softmax/CE"
    if "reduce" in n or "cumsum" in n or "scan" in n: return "reduce/cumsum"
    if "copy" in n or "cat" in n or "index" in n or "memcpy" in n or "memset" in n or "transpose" in n or "fill" in n: return "copy/cat/layout"
    if "elementwise" in n or "vectorized" in n or "unrolled" in n: return "elementwise"
    return "other"
for e in ev:
    k = kind(e.key); cat[k] += e.self_device_time_total; cnt[k] += e.count
print(f"GPU time per step {tot/3/1000:.1f} ms, kernels per step {sum(cnt.values())//3}")
for k, v in cat.most_common():
    print(f"  {k:18s} {v/tot:6.1%}  {cnt[k]//3:5d} kernels/step")
print("top kernels:")
for e in sorted(ev, key=lambda e: -e.self_device_time_total)[:12]:
    print(f"  {e.self_device_time_total/tot:6.1%} x{e.count//3:4d}  {e.key[:95]}")
cpu = sum(e.self_cpu_time_total for e in prof.key_averages() if e.device_type.name == "CPU")
print(f"CPU launch time per step {cpu/3/1000:.1f} ms")
# achievable matmul peak (shared GPU: a lower bound)
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); b = torch.randn_like(a)
for _ in range(3): a @ b
torch.cuda.synchronize(); t = time.time()
for _ in range(20): a @ b
torch.cuda.synchronize(); print(f"bf16 matmul 8192^3: {20*2*8192**3/(time.time()-t)/1e12:.0f} TFLOPS (GPU shared with training)")
z = torch.empty(512 * 2**20, device="cuda", dtype=torch.uint8)
torch.cuda.synchronize(); t = time.time()
for _ in range(20): z.clone()
torch.cuda.synchronize(); print(f"copy bandwidth: {20*2*z.numel()/(time.time()-t)/1e9:.0f} GB/s (shared)")
