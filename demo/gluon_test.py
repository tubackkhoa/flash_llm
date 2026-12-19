# Pyright doesn't understand Triton's kernel language (constexpr values,
# kernel[grid](..., num_warps=...)), so silence its false positives here.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false, reportAttributeAccessIssue=false
"""
TMA im2col mode with Triton Gluon: build the im2col matrix of a 2-D convolution.

im2col turns a convolution into a matrix multiply. For an NHWC image x and an
R x S filter, row m of the matrix A is one output pixel (n, oh, ow), and its
columns hold the input pixels under the filter, ordered (r, s, c):

    A[m, (r*S + s)*C + c] = x[n, oh*stride - pad + r, ow*stride - pad + s, c]
                            (0 where that position falls in the padding)

so that conv2d(x, w) == A @ w.reshape(K_out, R*S*C).T.

TMA (Tensor Memory Accelerator) is a copy engine on NVIDIA Hopper and newer
GPUs. In im2col mode it gathers such a tile in one instruction: it walks
BLOCK_M consecutive output pixels (W, then H, then the next image), adds the
filter offset (r, s), zero-fills anything outside the image, and writes the
BLOCK_M x BLOCK_C tile straight into shared memory. No address math or bounds
checks run on the GPU's cores.

Where this runs:
  * NVIDIA Hopper / Blackwell (sm90+): runs the kernel and checks it against
    the PyTorch reference.
  * Anywhere else, including an Apple M1: Gluon has no Apple GPU backend and
    no CPU interpreter, so the kernel cannot execute. The script instead
      1. checks the PyTorch reference (A @ w == conv2d), and
      2. compiles the kernel for Hopper and Blackwell and prints the TMA
         im2col instruction from the generated PTX.

    python demo/gluon_test.py

Based on Triton's tutorial "TMA im2col mode and Convolution via Implicit GEMM".
"""

import torch
import torch.nn.functional as F
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor, TensorDescriptorIm2Col

BLOCK_M = 128  # output pixels per tile (rows of A)
BLOCK_C = 64  # channels per tile; 64 fp16 = 128 bytes, one swizzle row


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------
@gluon.jit
def im2col_kernel(in_desc, out_desc, OH, OW, C, S: gl.constexpr, stride: gl.constexpr, pad: gl.constexpr):
    """Each program fills one BLOCK_M x BLOCK_C tile of A:
    rows   m0 .. m0+BLOCK_M-1                   (axis 0: output pixels)
    columns of one filter tap (r, s) and one channel block (axis 1)."""
    BM: gl.constexpr = in_desc.block_shape[0]
    BC: gl.constexpr = in_desc.block_shape[1]

    pid_m = gl.program_id(0)
    pid_k = gl.program_id(1)
    c_blocks = C // BC
    tap = pid_k // c_blocks  # tap = r * S + s
    r = tap // S
    s = tap % S
    c0 = (pid_k % c_blocks) * BC

    # First output pixel of the tile, and where its filter window starts in the input
    m0 = pid_m * BM
    n = m0 // (OH * OW)
    oh = (m0 % (OH * OW)) // OW
    ow = m0 % OW

    smem = gl.allocate_shared_memory(in_desc.dtype, in_desc.block_shape, in_desc.layout)
    bar = mbarrier.allocate_mbarrier()
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, in_desc.block_type.nbytes)  # TMA signals the barrier once all bytes arrive

    # coord = [n, h, w, c] of the first pixel's window corner; offsets = filter tap [r, s] (int16).
    # TMA walks BM output pixels from there (W, then H, then the next image) and
    # zero-fills positions in the padding.
    tma.async_load_im2col(in_desc, [n, oh * stride - pad, ow * stride - pad, c0],
                          [r.to(gl.int16), s.to(gl.int16)], bar, smem)
    mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)

    # Column of A for (r, s, c0) is (r*S + s)*C + c0 = pid_k * BC.
    # TMA stores clip rows past the end of A, so a partial last tile is fine.
    tma.async_store(out_desc, [m0, pid_k * BC], smem)
    tma.store_wait(pendings=0)


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------
def output_size(H, W, R, S, stride, pad):
    return (H + 2 * pad - R) // stride + 1, (W + 2 * pad - S) // stride + 1


def make_descriptors(x, out, R, S, stride, pad):
    """TMA descriptors for the NHWC input (im2col mode) and the A matrix (tiled mode)."""
    _, H, W, _ = x.shape
    OH, OW = output_size(H, W, R, S, stride, pad)
    layout = gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16, rank=2)
    in_desc = TensorDescriptorIm2Col.from_tensor(
        x, [BLOCK_M, BLOCK_C], layout, padding="zero",
        element_strides=[1, stride, stride, 1],  # step `stride` pixels in H and W
        # The window TMA walks, per image: rows lower+r .. (H-1)+upper+r, inclusive
        # (likewise for W). These corners make it cover exactly OH x OW output pixels.
        pixel_box_lower_corner=[-pad, -pad],
        pixel_box_upper_corner=[(OH - 1) * stride + 1 - H - pad, (OW - 1) * stride + 1 - W - pad],
    )
    out_desc = TensorDescriptor.from_tensor(out, [BLOCK_M, BLOCK_C], layout)
    return in_desc, out_desc


def im2col_tma(x, R, S, stride=1, pad=0):
    """A = im2col(x) on the GPU with TMA. x: (N, H, W, C) fp16 on an sm90+ GPU, C % 64 == 0."""
    N, H, W, C = x.shape
    assert C % BLOCK_C == 0, f"C must be a multiple of {BLOCK_C}"
    OH, OW = output_size(H, W, R, S, stride, pad)
    out = torch.empty(N * OH * OW, R * S * C, device=x.device, dtype=x.dtype)
    in_desc, out_desc = make_descriptors(x, out, R, S, stride, pad)
    grid = (triton.cdiv(N * OH * OW, BLOCK_M), R * S * (C // BLOCK_C))
    im2col_kernel[grid](in_desc, out_desc, OH, OW, C, S, stride, pad, num_warps=4)
    return out


def im2col_reference(x, R, S, stride=1, pad=0):
    """The same A matrix in plain PyTorch (runs anywhere)."""
    _, H, W, C = x.shape
    OH, OW = output_size(H, W, R, S, stride, pad)
    xp = F.pad(x, (0, 0, pad, pad, pad, pad))  # zero-pad W and H
    cols = [
        xp[:, r : r + stride * (OH - 1) + 1 : stride, s : s + stride * (OW - 1) + 1 : stride, :].reshape(-1, C)
        for r in range(R)
        for s in range(S)
    ]
    return torch.cat(cols, dim=1)  # (N*OH*OW, R*S*C), columns ordered (r, s, c)


# ---------------------------------------------------------------------------
# Without an NVIDIA GPU: compile for Hopper / Blackwell and inspect the PTX
# ---------------------------------------------------------------------------
def compile_without_gpu(x, R, S, stride, pad, arch):
    """Compile im2col_kernel for an NVIDIA target with no GPU or CUDA toolkit present.

    Triton normally runs NVIDIA's `ptxas` assembler, which ships as a Linux binary.
    Here we give it the PTX version directly and skip the final PTX -> machine
    code step, so everything up to PTX (where the TMA instruction appears) is
    generated for real."""
    from triton import knobs
    from triton.backends.compiler import GPUTarget
    from triton.experimental.gluon._runtime import GluonASTSource

    OH, OW = output_size(x.shape[1], x.shape[2], R, S, stride, pad)
    out = torch.empty(x.shape[0] * OH * OW, R * S * x.shape[3], dtype=x.dtype)
    in_desc, out_desc = make_descriptors(x, out, R, S, stride, pad)  # only their types are used
    signature = {
        "in_desc": in_desc.__mangle__(), "out_desc": out_desc.__mangle__(),
        "OH": "i32", "OW": "i32", "C": "i32",
        "S": "constexpr", "stride": "constexpr", "pad": "constexpr",
    }
    src = GluonASTSource(im2col_kernel, signature, constexprs={"S": S, "stride": stride, "pad": pad})

    def skip_machine_code(*args):
        # Triton calls this hook with no arguments for a cache key, and with
        # (backend, stages, options, language, capability) to edit the pipeline.
        if not args:
            return "skip-machine-code", "skip-machine-code"
        stages = args[1]
        stages["cubin"] = lambda *_: b""

    saved = knobs.nvidia.mock_ptx_version, knobs.runtime.add_stages_inspection_hook
    knobs.nvidia.mock_ptx_version = "12.8"  # don't run ptxas just to ask its version
    knobs.runtime.add_stages_inspection_hook = skip_machine_code
    try:
        kernel = triton.compile(src, target=GPUTarget("cuda", arch, 32),
                                options={"num_warps": 4, "ptx_version": 87})
    finally:
        knobs.nvidia.mock_ptx_version, knobs.runtime.add_stages_inspection_hook = saved
    return kernel.asm["ptx"]


# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(0)
    N, H, W, C, K_out = 2, 16, 16, 64, 32  # batch, height, width, in/out channels
    R, S, stride, pad = 3, 3, 1, 1
    x = torch.randn(N, H, W, C, dtype=torch.float16)
    w = torch.randn(K_out, C, R, S, dtype=torch.float16)
    OH, OW = output_size(H, W, R, S, stride, pad)
    print(f"x: NHWC {tuple(x.shape)}, filter {R}x{S}, stride {stride}, pad {pad} "
          f"-> A: ({N * OH * OW}, {R * S * C}) = (N*OH*OW, R*S*C)")

    # 1. The reference im2col really computes the convolution (runs on any machine)
    A = im2col_reference(x.float(), R, S, stride, pad)
    conv_via_gemm = (A @ w.float().permute(0, 2, 3, 1).reshape(K_out, -1).T).view(N, OH, OW, K_out)
    conv = F.conv2d(x.float().permute(0, 3, 1, 2), w.float(), stride=stride, padding=pad).permute(0, 2, 3, 1)
    print(f"reference: im2col(x) @ w vs conv2d, max abs diff {(conv_via_gemm - conv).abs().max().item():.1e}")

    # 2. TMA im2col on the GPU, if there is one that has TMA
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9:
        A_gpu = im2col_tma(x.cuda(), R, S, stride, pad)
        torch.testing.assert_close(A_gpu.cpu(), im2col_reference(x, R, S, stride, pad), atol=0, rtol=0)
        print(f"TMA im2col on {torch.cuda.get_device_name()}: matches the reference exactly")
        return

    print("\nNo Hopper/Blackwell GPU here, so the kernel can't run. Compiling it instead:")
    for arch, name in [(90, "Hopper sm90"), (100, "Blackwell sm100")]:
        ptx = compile_without_gpu(x, R, S, stride, pad, arch)
        tma_lines = [line.strip() for line in ptx.splitlines() if "cp.async.bulk.tensor" in line]
        print(f"  {name}: {len(ptx.splitlines())} PTX lines; TMA instructions:")
        for line in tma_lines:
            print(f"    {line}")


if __name__ == "__main__":
    main()
