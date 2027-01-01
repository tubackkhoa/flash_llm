import torch, triton, os, glob, ctypes
p = torch.cuda.get_device_properties(0)
print(p)
print("triton", triton.__version__, "torch", torch.__version__, "cap", torch.cuda.get_device_capability())
for a in ["multi_processor_count","L2_cache_size","shared_memory_per_block_optin","shared_memory_per_multiprocessor","regs_per_multiprocessor","max_threads_per_multi_processor","warp_size","memory_clock_rate","memory_bus_width","clock_rate"]:
    print(a, getattr(p, a, "?"))
cu = ctypes.CDLL("libcuda.so")
def attr(n):
    v = ctypes.c_int(); cu.cuDeviceGetAttribute(ctypes.byref(v), n, 0); return v.value
cu.cuInit(0)
# CU_DEVICE_ATTRIBUTE_*: 16 SMs, 36 mem clock kHz, 37 bus width, 38 L2, 97 max smem/SM, 81 max smem/block optin, 120 cluster launch
for n, name in [(16,"SMs"),(36,"mem clock kHz"),(37,"bus bits"),(38,"L2 bytes"),(81,"smem/SM"),(97,"smem/block optin"),(120,"cluster launch"),(13,"core clock kHz")]:
    print("cuda attr", name, attr(n))
import triton.experimental.gluon.language.nvidia as g
base = os.path.dirname(g.__file__)
for d in sorted(glob.glob(base + "/*")):
    if os.path.isdir(d):
        print("gluon nvidia module:", os.path.basename(d), sorted(os.path.basename(x) for x in glob.glob(d + "/*.py")))
