// Dora engine: token-by-token inference of MiniMind-Flash (Mamba-3 + MLA hybrid) on CPU cores,
// from scratch. Apple silicon uses NEON/SDOT; Ubuntu x86_64 uses AVX2/FMA/F16C.
//
//   * every matrix is int8 (one scale per output row), packed in panels of 32 rows x 4 columns
//     for the SDOT instruction; the input vector is quantized to int8 on the fly;
//   * rows are split statically over the threads, and the weights are stored per thread in the order a
//     pass reads them: each core streams one sequential region, the same for every token;
//   * threads walk through the layers in lock step (spin barriers, no task queue) and meet once per
//     sub-layer: each keeps its own copy of the residual stream, computes its rows of the wide matrices,
//     pushes them through its own columns of the output projection and publishes that partial sum;
//   * a Mamba state is not rewritten for every token: its rank-1 updates stay pending (a few vectors)
//     and are folded in every ~16 tokens, so a token costs one dot product per row and a rejected draft
//     costs nothing to undo;
//   * the blocks of the latent cache that are still being filled are private to each thread (all
//     compute the same entry), so appending a token takes no cache lines away from the other cores;
//   * a pass over the weights is limited by memory, not arithmetic, so it takes two tokens at once: the
//     MTP head drafts the token after next, the pass checks it (speculative decoding, same distribution);
//   * for the same reason the lean mode (bits = 4) stores the draft head and the MLPs of the first
//     half of the layers in 4 bits: 3 MB less to read per pass, so more of it stays in the cores' L2 cache;
//   * batch mode, for many conversations at once: every core works alone, on a few conversations that go through
//     each sub-layer one after the other, so its weights are read from memory once for all of them; calls wait in one
//     queue and join or leave between two passes (continuous batching);
//   * sampling is part of the forward pass: each thread keeps the top-k of its slice of the logits.
#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include "simd_x86.h"
#else
#error "Dora needs ARM NEON or x86 AVX2"
#endif
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "checkpoint.h"
#include "dora.h"
#include "half_convert.h"
#ifdef DORA_PROF  // time per section of a pass, per thread (tests)
#include <mach/mach_time.h>
struct alignas(128) Prof { int64_t last = 0, sec[16] = {0}; };
static Prof prof_[16];
static long prof_passes;
#define MARK(i) { const int64_t n_ = mach_absolute_time(); prof_[t].sec[i] += n_ - prof_[t].last; prof_[t].last = n_; }
#else
#define MARK(i)
#endif
#ifdef __APPLE__
#include <sys/qos.h>
#endif

namespace {  // helpers and weights

#if defined(__APPLE__)
constexpr int LINE = 128;
#else
constexpr int LINE = 64;
#endif
constexpr int KVB = 64;    // tokens per block of the latent cache
constexpr int R = 32;      // rows per weight panel
constexpr int MT = 2;      // most tokens per pass
constexpr int FOLD = 16;   // a Mamba state is brought up to date every FOLD tokens
constexpr int PEND = FOLD + 1;
constexpr int DRAFT_VOCAB = 3072;  // drafts come from the first ids: the tokenizer numbers its merges by frequency (93% of the text)
constexpr int WMAX = 1536;  // widest vector the fixed buffers hold (MLP width at most this)

template <class T> T* aligned(size_t n) {
    void* p = nullptr;
    size_t bytes = std::max<size_t>((n * sizeof(T) + 16383) & ~size_t(16383), 16384);
    if (posix_memalign(&p, 16384, bytes)) abort();
    memset(p, 0, bytes);
    return (T*)p;
}
inline void* pages(size_t bytes) {  // zero pages, taken from the system only when touched
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE |
#if defined(__APPLE__)
                   MAP_ANON
#else
                   MAP_ANONYMOUS | MAP_NORESERVE
#endif
                   , -1, 0);
    if (p == MAP_FAILED) abort();
    return p;
}

// ---------------------------------------------------------------- vector math
inline float32x4_t vexp(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.0f));
    float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_n_f32(vfmsq_n_f32(x, n, 0.693359375f), n, -2.12194440e-4f);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1)), vmulq_f32(r, r), p);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}
inline float32x4_t vsilu(float32x4_t x) {  // x * sigmoid(x)
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1), vexp(vnegq_f32(x))));
}
inline float32x4_t vtanh_(float32x4_t x) {
    float32x4_t e = vexp(vmulq_n_f32(vminq_f32(vmaxq_f32(x, vdupq_n_f32(-20)), vdupq_n_f32(20)), 2));
    // expm1-free form loses accuracy near 0: use the odd series there
    float32x4_t big = vdivq_f32(vsubq_f32(e, vdupq_n_f32(1)), vaddq_f32(e, vdupq_n_f32(1)));
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t s = vfmaq_f32(vdupq_n_f32(2.0f / 15), x2, vdupq_n_f32(-17.0f / 315));
    s = vfmaq_f32(vdupq_n_f32(-1.0f / 3), x2, s);
    s = vfmaq_f32(x, vmulq_f32(x, x2), s);
    return vbslq_f32(vcltq_f32(vabsq_f32(x), vdupq_n_f32(0.1f)), s, big);
}
inline void vsincos(float32x4_t x, float32x4_t& s, float32x4_t& c) {
    float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 0.636619772f));  // quarter turns
    float32x4_t r = vfmsq_n_f32(vfmsq_n_f32(x, n, 1.5707962513f), n, 7.5497894159e-8f);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t sp = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), r2, vdupq_n_f32(-1.9515295891e-4f));
    sp = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), r2, sp);
    sp = vfmaq_f32(r, vmulq_f32(r, r2), sp);
    float32x4_t cp = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), r2, vdupq_n_f32(2.443315711809948e-5f));
    cp = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), r2, cp);
    cp = vfmaq_f32(vfmsq_n_f32(vdupq_n_f32(1), r2, 0.5f), vmulq_f32(r2, r2), cp);
    int32x4_t q = vcvtq_s32_f32(n);
    uint32x4_t swap = vtstq_s32(q, vdupq_n_s32(1));
    uint32x4_t ns = vtstq_s32(q, vdupq_n_s32(2)), nc = vtstq_s32(vaddq_s32(q, vdupq_n_s32(1)), vdupq_n_s32(2));
    float32x4_t ss = vbslq_f32(swap, cp, sp), cc = vbslq_f32(swap, sp, cp);
    s = vbslq_f32(ns, vnegq_f32(ss), ss);
    c = vbslq_f32(nc, vnegq_f32(cc), cc);
}

// ---------------------------------------------------------------- matrices
// A matrix is a sequence of panels of R rows. A panel is one record: the R row scales, (AVX2: the R row sums,) then the
// weights, int8 as (cols / 4) x R x 4 or float as cols x R (reference mode). A thread's panels lie in its own region.
#if defined(__AVX2__)
constexpr int HDR = R * 8;  // int8 row sums: for unsigned-activation dot products
#else
constexpr int HDR = R * 4;
#endif
struct Mat {
    int rows = 0, cols = 0, panels = 0, bits = 8;
    size_t rec = 0;                     // bytes of a panel
    const uint8_t* at[16] = {nullptr};  // per thread: at[t] + p * rec is panel p, for the panels it reads
};

#if defined(__AVX2__)
template <int T>  // T input vectors share one stream of weights
inline void panel_i8(const int8_t* w, const int8_t* const* x, int cols, const float* sc, const int32_t* rsum,
                     const float* xs, float* const* y) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc[T][4];
    for (int t = 0; t < T; t++) for (int i = 0; i < 4; i++) acc[t][i] = _mm256_setzero_si256();
    for (int c = 0; c < cols; c += 4) {
        __m256i xb[T];
        for (int t = 0; t < T; t++) {
            int32_t packed;
            memcpy(&packed, x[t] + c, 4);
            xb[t] = _mm256_set1_epi32(packed);
        }
        for (int i = 0; i < 4; i++) {
            const __m256i wv = _mm256_loadu_si256((const __m256i*)(w + 32 * i));
            for (int t = 0; t < T; t++) {
                const __m256i p16 = _mm256_maddubs_epi16(xb[t], wv);
                const __m256i p32 = _mm256_madd_epi16(p16, ones);
                acc[t][i] = _mm256_add_epi32(acc[t][i], p32);
            }
        }
        w += 128;
    }
    for (int t = 0; t < T; t++) {
        const __m256 xscale = _mm256_set1_ps(xs[t]);
        for (int i = 0; i < 4; i++) {
            const __m256i correction = _mm256_slli_epi32(_mm256_loadu_si256((const __m256i*)(rsum + 8 * i)), 6);
            const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[t][i], correction));
            const __m256 scv = _mm256_loadu_ps(sc + 8 * i);
            _mm256_storeu_ps(y[t] + 8 * i, _mm256_mul_ps(_mm256_mul_ps(f, scv), xscale));
        }
    }
}
// 4-bit weights (see the NEON version below for the format). The activations are unsigned here (value + 64), so
// usum, the sum of a row's u, takes the 64 out again; sx is the sum of the input's values without the 64.
template <int T>
inline void panel_i4(const uint8_t* w, const int8_t* const* x, int cols, const float* sc, const int32_t* usum,
                     const float* xs, const int32_t* sx, float* const* y) {
    const __m256i ones = _mm256_set1_epi16(1), low = _mm256_set1_epi8(15);
    __m256i acc[T][4];
    for (int t = 0; t < T; t++) for (int i = 0; i < 4; i++) acc[t][i] = _mm256_setzero_si256();
    for (int c = 0; c < cols; c += 8) {
        __m256i xl[T], xh[T];
        for (int t = 0; t < T; t++) {
            int32_t a, b;
            memcpy(&a, x[t] + c, 4); memcpy(&b, x[t] + c + 4, 4);
            xl[t] = _mm256_set1_epi32(a); xh[t] = _mm256_set1_epi32(b);
        }
        for (int i = 0; i < 4; i++) {
            const __m256i b = _mm256_loadu_si256((const __m256i*)(w + 32 * i));
            const __m256i lo = _mm256_and_si256(b, low), hi = _mm256_and_si256(_mm256_srli_epi16(b, 4), low);
            for (int t = 0; t < T; t++) {  // a pair sum is at most 2 * 127 * 15: both fit one 16-bit lane
                const __m256i p16 = _mm256_add_epi16(_mm256_maddubs_epi16(xl[t], lo), _mm256_maddubs_epi16(xh[t], hi));
                acc[t][i] = _mm256_add_epi32(acc[t][i], _mm256_madd_epi16(p16, ones));
            }
        }
        w += 128;
    }
    for (int t = 0; t < T; t++) {
        const __m256 xscale = _mm256_set1_ps(xs[t]);
        const __m256i off = _mm256_set1_epi32(15 * sx[t]);
        for (int i = 0; i < 4; i++) {
            const __m256i a = _mm256_sub_epi32(acc[t][i], _mm256_slli_epi32(_mm256_loadu_si256((const __m256i*)(usum + 8 * i)), 6));
            const __m256 f = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_slli_epi32(a, 1), off));
            _mm256_storeu_ps(y[t] + 8 * i, _mm256_mul_ps(_mm256_mul_ps(f, _mm256_loadu_ps(sc + 8 * i)), xscale));
        }
    }
}
#else
template <int T>  // T input vectors share one stream of weights
inline void panel_i8(const int8_t* w, const int8_t* const* x, int cols, const float* sc, const float* xs, float* const* y) {
    int32x4_t a[T][8];
#pragma clang loop unroll(full)
    for (int t = 0; t < T; t++) for (int i = 0; i < 8; i++) a[t][i] = vdupq_n_s32(0);
    for (int c = 0; c < cols; c += 16) {
        int8x16_t xv[T];
        for (int t = 0; t < T; t++) xv[t] = vld1q_s8(x[t] + c);
#define LANE(l) { _Pragma("clang loop unroll(full)") for (int i = 0; i < 8; i++) { \
        const int8x16_t wv = vld1q_s8(w + 16 * i); \
        _Pragma("clang loop unroll(full)") for (int t = 0; t < T; t++) a[t][i] = vdotq_laneq_s32(a[t][i], wv, xv[t], l); } w += 128; }
        LANE(0) LANE(1) LANE(2) LANE(3)
#undef LANE
    }
    for (int t = 0; t < T; t++)
        for (int i = 0; i < 8; i++) vst1q_f32(y[t] + 4 * i, vmulq_n_f32(vmulq_f32(vcvtq_f32_s32(a[t][i]), vld1q_f32(sc + 4 * i)), xs[t]));
}
// 4-bit weights: half the bytes to read, for matrices that can afford the coarser grid. A weight is (2u - 15) * sc
// with u in 0..15; a byte holds u of two columns four apart (low half: the first), so two lanes of x share a load.
// sx: sum of the input's int8 values, which turns the sum over u into the sum over 2u - 15.
template <int T>
inline void panel_i4(const uint8_t* w, const int8_t* const* x, int cols, const float* sc, const float* xs, const int32_t* sx, float* const* y) {
    int32x4_t a[T][8];
    const uint8x16_t low = vdupq_n_u8(15);
#pragma clang loop unroll(full)
    for (int t = 0; t < T; t++) for (int i = 0; i < 8; i++) a[t][i] = vdupq_n_s32(0);
    for (int c = 0; c < cols; c += 16) {
        int8x16_t xv[T];
        for (int t = 0; t < T; t++) xv[t] = vld1q_s8(x[t] + c);
#define LANE2(l) { _Pragma("clang loop unroll(full)") for (int i = 0; i < 8; i++) { \
        const uint8x16_t b = vld1q_u8(w + 16 * i); \
        const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(b, low)), hi = vreinterpretq_s8_u8(vshrq_n_u8(b, 4)); \
        _Pragma("clang loop unroll(full)") for (int t = 0; t < T; t++) { \
            a[t][i] = vdotq_laneq_s32(a[t][i], lo, xv[t], l); a[t][i] = vdotq_laneq_s32(a[t][i], hi, xv[t], l + 1); } } w += 128; }
        LANE2(0) LANE2(2)
#undef LANE2
    }
    for (int t = 0; t < T; t++) {
        const int32x4_t off = vdupq_n_s32(15 * sx[t]);
        for (int i = 0; i < 8; i++)
            vst1q_f32(y[t] + 4 * i, vmulq_n_f32(vmulq_f32(vcvtq_f32_s32(vsubq_s32(vshlq_n_s32(a[t][i], 1), off)), vld1q_f32(sc + 4 * i)), xs[t]));
    }
}
#endif
inline void panel_f32(const float* w, const float* x, int cols, float* y) {
    float32x4_t a[8];
    for (auto& v : a) v = vdupq_n_f32(0);
    for (int c = 0; c < cols; c++, w += R)
        for (int i = 0; i < 8; i++) a[i] = vfmaq_n_f32(a[i], vld1q_f32(w + 4 * i), x[c]);
    for (int i = 0; i < 8; i++) vst1q_f32(y + 4 * i, a[i]);
}

struct QVec {
    // On ARM q holds signed int8. On AVX2 q holds unsigned 7-bit values in [1,127];
    // panel_i8 subtracts the 64 bias via precomputed weight row sums.
    alignas(LINE) int8_t q[WMAX];
    alignas(LINE) float f[WMAX];
    float s;
};
inline float maxabs(const float* x, int n) {
    float32x4_t m[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (int i = 0; i < n; i += 16)
        for (int j = 0; j < 4; j++) m[j] = vmaxq_f32(m[j], vabsq_f32(vld1q_f32(x + i + 4 * j)));
    return vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])));
}
inline void quantize(QVec& v, const float* x, int n, float mx, bool i8) {  // n: multiple of 16
    if (!i8) { memcpy(v.f, x, n * 4); v.s = 1; return; }
#if defined(__AVX2__)
    v.s = mx > 0 ? mx / 63.0f : 1.0f;
    const float inv = 1.0f / v.s;
    const __m128 lo = _mm_set1_ps(-63.0f), hi = _mm_set1_ps(63.0f), scale = _mm_set1_ps(inv);
    const __m128i bias = _mm_set1_epi32(64);
    for (int i = 0; i < n; i += 16) {
        __m128i q0 = _mm_cvtps_epi32(_mm_min_ps(_mm_max_ps(_mm_mul_ps(vld1q_f32(x + i), scale), lo), hi));
        __m128i q1 = _mm_cvtps_epi32(_mm_min_ps(_mm_max_ps(_mm_mul_ps(vld1q_f32(x + i + 4), scale), lo), hi));
        __m128i q2 = _mm_cvtps_epi32(_mm_min_ps(_mm_max_ps(_mm_mul_ps(vld1q_f32(x + i + 8), scale), lo), hi));
        __m128i q3 = _mm_cvtps_epi32(_mm_min_ps(_mm_max_ps(_mm_mul_ps(vld1q_f32(x + i + 12), scale), lo), hi));
        q0 = _mm_add_epi32(q0, bias); q1 = _mm_add_epi32(q1, bias);
        q2 = _mm_add_epi32(q2, bias); q3 = _mm_add_epi32(q3, bias);
        const __m128i p01 = _mm_packs_epi32(q0, q1), p23 = _mm_packs_epi32(q2, q3);
        _mm_storeu_si128((__m128i*)(v.q + i), _mm_packs_epi16(p01, p23));
    }
#else
    v.s = mx > 0 ? mx / 127.0f : 1.0f;
    float inv = 1.0f / v.s;
    for (int i = 0; i < n; i += 16) {
        int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i), inv)), b = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4), inv));
        int32x4_t c = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 8), inv)), d = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 12), inv));
        vst1q_s8(v.q + i, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))), vqmovn_s16(vcombine_s16(vqmovn_s32(c), vqmovn_s32(d)))));
    }
#endif
}
// y[t][p * R ...] = mul[t] W x[t] for panels p0 <= p < p1 and T input vectors
inline void matvec(const Mat& m, int th, int T, const QVec* x, const float* mul, int p0, int p1, float* const* y) {
    const int8_t* q[MT] = {}; float xs[MT]; float* o[MT];
    for (int t = 0; t < T; t++) { q[t] = x[t].q; xs[t] = x[t].s * (mul ? mul[t] : 1.0f); }
    const uint8_t* rec = m.at[th] + (size_t)p0 * m.rec;
    int32_t sx[MT] = {};  // 4-bit weights: sum of the input's values
    if (m.bits == 4) for (int t = 0; t < T; t++) {
#if defined(__AVX2__)
        __m128i s = _mm_setzero_si128();
        for (int c = 0; c < m.cols; c += 16) s = _mm_add_epi64(s, _mm_sad_epu8(_mm_loadu_si128((const __m128i*)(q[t] + c)), _mm_setzero_si128()));
        sx[t] = _mm_cvtsi128_si32(s) + _mm_extract_epi32(s, 2) - 64 * m.cols;
#else
        int32x4_t s = vdupq_n_s32(0);
        for (int c = 0; c < m.cols; c += 16) s = vpadalq_s16(s, vpaddlq_s8(vld1q_s8(q[t] + c)));
        sx[t] = vaddvq_s32(s);
#endif
    }
    for (int p = p0; p < p1; p++, rec += m.rec) {
        for (int t = 0; t < T; t++) o[t] = y[t] + p * R;
        if (m.bits == 4) {
#if defined(__AVX2__)
            if (T == 2) panel_i4<2>(rec + HDR, q, m.cols, (const float*)rec, (const int32_t*)(rec + R * 4), xs, sx, o);
            else panel_i4<1>(rec + HDR, q, m.cols, (const float*)rec, (const int32_t*)(rec + R * 4), xs, sx, o);
#else
            if (T == 2) panel_i4<2>(rec + HDR, q, m.cols, (const float*)rec, xs, sx, o);
            else panel_i4<1>(rec + HDR, q, m.cols, (const float*)rec, xs, sx, o);
#endif
        } else if (m.bits == 8) {
            const int8_t* w = (const int8_t*)rec + HDR;
#if defined(__AVX2__)
            if (T == 2) panel_i8<2>(w, q, m.cols, (const float*)rec, (const int32_t*)(rec + R * 4), xs, o);
            else panel_i8<1>(w, q, m.cols, (const float*)rec, (const int32_t*)(rec + R * 4), xs, o);
#else
            if (T == 2) panel_i8<2>(w, q, m.cols, (const float*)rec, xs, o);
            else panel_i8<1>(w, q, m.cols, (const float*)rec, xs, o);
#endif
        } else for (int t = 0; t < T; t++) {
            panel_f32((const float*)(rec + HDR), x[t].f, m.cols, o[t]);
            for (int i = 0; i < R; i++) o[t][i] *= xs[t];
        }
    }
}

// ---------------------------------------------------------------- threads
struct Barrier {  // every thread raises its own flag: a wait is one line transfer deep
    struct alignas(LINE) Flag { std::atomic<uint32_t> v{0}; };
    Flag f[16];
    int n = 1;
    inline void until(int i, uint32_t e) const {
        int spins = 0;
        while ((int32_t)(f[i].v.load(std::memory_order_acquire) - e) < 0)
            if (++spins > 20000) { sched_yield(); spins = 0; }
    }
    inline bool up(int i, uint32_t e) const { return (int32_t)(f[i].v.load(std::memory_order_acquire) - e) >= 0; }
    inline void wait(int t, uint32_t& epoch) {  // everybody waits for everybody
        if (n == 1) return;
        const uint32_t e = ++epoch;
        f[t].v.store(e, std::memory_order_release);
        for (int i = 0; i < n; i++) if (i != t) until(i, e);
    }
    // Around work that only thread 0 does: it waits for the others in gather(), they wait for it in go().
    inline void gather(int t, uint32_t& epoch) {
        if (n == 1) return;
        const uint32_t e = ++epoch;
        if (t) f[t].v.store(e, std::memory_order_release);
        else for (int i = 1; i < n; i++) until(i, e);
    }
    inline void go(int t, uint32_t& epoch) {
        if (n == 1) return;
        const uint32_t e = ++epoch;
        f[t].v.store(e, std::memory_order_release);
        if (t) until(0, e);
    }
};
constexpr int MAX_LANES = 32;  // conversations in one pass, at most
inline void split(int n, int t, int nt, int& a, int& b) { a = (int)((long)n * t / nt); b = (int)((long)n * (t + 1) / nt); }

// ---------------------------------------------------------------- model
// out, o and down come as one matrix per thread: the columns fed by the rows that thread computes
struct Mamba { Mat z, x, rest, *out; float *dt_bias, *Bw, *Cw, *Bb, *Cb, *D, *onorm; };
struct Mla { Mat q, kv, kup, vup, *o; float* knorm; };  // kup: per head (Dc x Dn); vup: per head (Dv x Dc)
struct Layer { bool mamba; Mamba m; Mla a; float *n1, *n2; Mat gate, up, *down; };
struct Cfg { int V, d, L, I, H, P, N, na, mh, Dn, Dr, Dv, Dc, bits; float theta, A_floor; };

struct Model {
    Cfg c;
    std::vector<Layer> layers;
    float* norm;
    Mat head;
    struct { float *nh, *ne, *n2, *norm; Mat proj, gate, up, *down; } mtp;  // drafts
};

struct Loader {
    const Checkpoint& ck;
    int bits, nt;
    size_t cap;  // of a region: room for the whole model (address space only)
    // one region per thread, filled in the order of a pass, and one for what every thread reads
    struct Region { uint8_t* p = nullptr; size_t used = 0; } own[16], common;
    bool lean = false;  // 4-bit storage for the matrices asked for with `four`
    Loader(const Checkpoint& c, int b, int n, size_t room) : ck(c), bits(b), nt(n), cap(room) {}
    uint8_t* take(Region& r, size_t n) {
        if (!r.p) r.p = (uint8_t*)pages(cap);
        if (r.used + n > cap) throw std::runtime_error("weights do not fit their region");
        r.used += n;
        return r.p + r.used - n;
    }
    float* vec(const std::string& name, int n) {
        auto t = ck.get(name, n);
        float* p = aligned<float>(n + 64);
        memcpy(p, t.data(), n * 4);
        return p;
    }
    // unit > 0: thread t reads the panels of its share of the rows / (unit * R) groups (as split() gives it);
    // unit = 0: every thread reads all of them; unit < 0: only thread -unit - 1 does
    Mat pack(const float* t, int rows, int cols, int unit, bool four = false) {
        const int bits = four && lean && this->bits == 8 && cols % 16 == 0 ? 4 : this->bits;
        Mat m; m.rows = rows; m.cols = cols; m.panels = (rows + R - 1) / R; m.bits = bits;
        m.rec = (HDR + (bits == 4 ? (size_t)R * cols / 2 : (size_t)R * cols * (bits == 8 ? 1 : 4)) + 127) & ~size_t(127);
        if (unit > 0) for (int th = 0; th < nt; th++) {
            const int a = (int)((long)(m.panels / unit) * th / nt) * unit, b = (int)((long)(m.panels / unit) * (th + 1) / nt) * unit;
            m.at[th] = take(own[th], (b - a) * m.rec) - a * m.rec;
        } else if (unit < 0) m.at[-unit - 1] = take(own[-unit - 1], m.panels * m.rec);
        else { m.at[0] = take(common, m.panels * m.rec); for (int th = 1; th < nt; th++) m.at[th] = m.at[0]; }
        auto panel = [&](int p) {  // where it is stored
            for (int th = 0; th < nt; th++) {
                if (unit < 0 && th != -unit - 1) continue;
                const int a = unit > 0 ? (int)((long)(m.panels / unit) * th / nt) * unit : 0, b = unit > 0 ? (int)((long)(m.panels / unit) * (th + 1) / nt) * unit : m.panels;
                if (p >= a && p < b) return (uint8_t*)m.at[th] + p * m.rec;
            }
            throw std::runtime_error("panel without owner");
        };
        for (int r = 0; r < rows; r++, t += cols) {
            uint8_t* rec = panel(r / R);
            float mx = 1e-9f;
            for (int c = 0; c < cols; c++) mx = std::max(mx, fabsf(t[c]));
            if (bits == 4) {  // 16 levels (u - 7.5) * s; the range is the one with the least squared error
                float best = INFINITY, s = mx / 7.5f;
                for (int k = 0; k < 27; k++) {
                    const float sk = mx * (0.35f + 0.025f * k) / 7.5f, inv = 1 / sk;
                    float e = 0;
                    for (int c = 0; c < cols; c++) {
                        const float d = (std::min(7.0f, std::max(-8.0f, floorf(t[c] * inv))) + 0.5f) * sk - t[c];
                        e += d * d;
                    }
                    if (e < best) { best = e; s = sk; }
                }
                ((float*)rec)[r % R] = s / 2;
                int32_t usum = 0;
                for (int c = 0; c < cols; c++) {
                    const int u = (int)std::min(7.0f, std::max(-8.0f, floorf(t[c] / s))) + 8;
                    rec[HDR + (size_t)(c / 8) * R * 4 + (r % R) * 4 + c % 4] |= (uint8_t)(u << (4 * ((c / 4) & 1)));
                    usum += u;
                }
#if defined(__AVX2__)
                ((int32_t*)(rec + R * 4))[r % R] = usum;
#else
                (void)usum;
#endif
                continue;
            }
            const float sc = bits == 8 ? mx / 127 : 1;
            ((float*)rec)[r % R] = sc;
            int32_t row_sum = 0;
            for (int c = 0; c < cols; c++) {
                if (bits == 8) {
                    const int8_t q = (int8_t)lrintf(t[c] / sc);
                    ((int8_t*)rec)[HDR + (size_t)(c / 4) * R * 4 + (r % R) * 4 + c % 4] = q;
                    row_sum += q;
                }
                else ((float*)(rec + HDR))[(size_t)c * R + r % R] = t[c];
            }
#if defined(__AVX2__)
            if (bits == 8) ((int32_t*)(rec + R * 4))[r % R] = row_sum;
#else
            (void)row_sum;
#endif
        }
        for (int r = rows; r < m.panels * R; r++) ((float*)panel(r / R))[r % R] = bits == 4 ? 0 : bits == 8 ? 1e-9f / 127 : 1;  // rows past the end: zeros
        return m;
    }
    Mat mat(const std::string& name, int rows, int cols, int unit, bool four = false) { return pack(ck.get(name, (size_t)rows * cols).data(), rows, cols, unit, four); }
    Mat* slices(const std::string& name, int rows, int cols, const std::vector<int>& cut, bool four = false) {  // per thread: columns cut[t] .. cut[t + 1]
        auto t = ck.get(name, (size_t)rows * cols);
        Mat* m = new Mat[cut.size() - 1];
        std::vector<float> part;
        for (size_t i = 0; i + 1 < cut.size(); i++) {
            const int w = cut[i + 1] - cut[i];
            part.resize((size_t)rows * w + 1);
            for (int r = 0; r < rows; r++) memcpy(part.data() + (size_t)r * w, t.data() + (size_t)r * cols + cut[i], (size_t)w * 4);
            m[i] = pack(part.data(), rows, w, -(int)i - 1, four);
        }
        return m;
    }
};

// Lean mode: whose MLP is kept in 4 bits; i = L is the draft head. Measured on Dora voice2: the first half of the
// layers costs +0.005 nats in all, the second half three times that. Errors of the draft head only cost accepted
// drafts, they never change what is generated.
inline bool lean_layer(int i, int L) { return i < L / 2 || i == L; }
struct Params { float temperature, top_p, rep; int top_k; };
struct Cand { float l; int id; };

}  // namespace

#if defined(__ARM_NEON)
using Half = float16_t;
inline Half to_half(float x) { return (Half)x; }
inline float from_half(Half x) { return (float)x; }
#else
using Half = uint16_t;
inline Half to_half(float x) { return f32_to_half(x); }
inline float from_half(Half x) { return half_to_f32(x); }
#endif

struct MHead {  // Mamba state of one head, as one thread keeps it, apart from the matrix itself
    float beta[2];      // decay of the matrix since the last fold          ([0]: after the first token of the last pass,
    float c[2][PEND];   // weights of the pending terms                      [1]: after its second token)
    float ang[2][32];   // accumulated rotation
    float k[PEND][64];  // rotated B of the pending tokens
};

struct Session {
    int pos = 0, cap;
    size_t kv_bytes = 0;
    int sel = 0, folded = -1;              // Mamba states: current variant; position whose fold a pass has already done
    std::vector<float*> h, px;             // per Mamba layer: state at the last fold; inputs of the pending tokens, 4 rows together
    std::vector<std::vector<MHead*>> mh;   // per Mamba layer and thread: the heads it has rows of
    std::vector<Half*> kv;                 // latent cache: blocks x (Dc + Dr) x KVB
    std::vector<std::vector<Half*>> kvp;   // per MLA layer and thread (but 0): its copy of the two newest blocks
    std::vector<int> recent;               // last 64 tokens (repetition penalty)
    std::vector<Cand> cand;                // candidates for the next token, best first
    float kth = -INFINITY;                 // score of the last K-th candidate: first guess of the next threshold
    int forced = -1;                       // next token, if already drawn (after a rejected draft)
    float hidden[1024];                    // last hidden state (input of the MTP draft)
    uint64_t rng = 1;
    long steps = 0, drafts = 0, accepted = 0;
};

struct Job {  // one call of dora_generate
    Session* s; const int* prompt; int n_prompt, max_new; int* out; int eos; const int* ban; int n_ban; Params p; bool spec; float* all_logits;
    int n_out = 0; bool hit_eos = false, done = false;
    std::mutex mu; std::condition_variable cv;
};

struct alignas(LINE) Scratch {  // of a thread, within a sub-layer
    float z[MT][1024], xi[MT][1024], y[MT][1088], aq[MT][1024];
    float rest[MT][256], akv[MT][256];
    QVec v[MT], he;
    uint64_t* seen;  // penalties(): one bit per token
};

// A conversation while it is being worked on. The lanes of a pass go through every sub-layer one after the other,
// while its weights are in the cache, and the threads meet once for all of them.
struct Lane {
    const Model& m; const int nt; const float* rope; Scratch* scr;
    struct alignas(LINE) Ctx {  // a thread's own copy, one row per token of the pass
        float x[MT][1024];      // residual stream: every thread keeps all of it
        float in[16][MT][512];  // the other threads' parts
        float xw[1024];         // draft
        int par;                // which set of parts it publishes next
    };
    Ctx* ctx;
    // What a thread shows the others at the end of a sub-layer: its part of the sum that goes into the residual
    // stream. Two sets, used in turn: a thread may be writing the next while a slow one still reads the last.
    struct alignas(LINE) Pub { float part[MT][1024]; float sum[MT]; } pub[2][16];
    alignas(LINE) float xd[1024];  // draft: output of the projection
    struct alignas(LINE) Part { int n[MT]; Cand best; Cand c[MT][256]; } part[16];
    float* logits[MT];
    float* dlogits;
    // job
    Job* job = nullptr;
    Session* s = nullptr;
    const int* prompt; int n_prompt, fed;
    int* out; int max_new, eos, n_out; bool hit_eos, spec, first;
    Params p; std::vector<int> ban;
    float* all_logits = nullptr;  // tests: logits after every prompt token
    // pass (set while the other threads wait)
    int T, tok[MT], keep; bool want[MT], draft, stop;
    float guess;
    std::vector<int> pen[MT];

    Lane(const Model& m, int nt, const float* rope, Scratch* scr) : m(m), nt(nt), rope(rope), scr(scr) {
        ctx = aligned<Ctx>(nt);
        for (auto& l : logits) l = aligned<float>(m.c.V + 64);
        dlogits = aligned<float>(DRAFT_VOCAB + 64);
    }
    void begin(Job* j);
    void step(int t);  // finish the last pass, choose the tokens of the next
    void draft1(int t); void draft2(int t); void draft3(int t); void draft_pick(int t);
    void mamba(int t, int li); void mla(int t, int li);
    void mlp(int t, const float* n2, const Mat& gate, const Mat& up, const Mat& down);
    void head(int t);
    void fetch(int t, int i);          // copy thread i's parts
    void add(int t, int normed);       // add all parts to x
    void mrows(int t, int& r0, int& r1) const { split(m.c.H * m.c.P / R, t, nt, r0, r1); r0 *= R; r1 *= R; }  // its rows of a Mamba state
    void mheads(int t, int& h0, int& n) const { int r0, r1; mrows(t, r0, r1); h0 = r0 / m.c.P; n = r1 > r0 ? (r1 - 1) / m.c.P - h0 + 1 : 0; }
    void topk(int t, int i);
    int scan(const float* lg, int a, int b, float guess, Cand* c) const;
    int K() const { return p.temperature <= 0 ? 1 : p.top_k > 0 ? std::min(p.top_k, 100) : 100; }
    void merge(int i);
    int nucleus(float* pr, float& mass) const;
    float uniform();
    int draw(const float* pr, int n, float mass, int skip);
    void embed(int token, float* o) const;
    void penalties(int t, int i);
    void commit(int n);
};

struct Engine {
    Model m;
    int nt;
    Barrier bar;
    std::vector<std::thread> th;
    std::mutex mu, run_mu;
    std::condition_variable cv, cv0;
    std::atomic<uint64_t> job{0};
    bool quit = false;
    float* rope;  // cos, sin of every position
    Scratch* scr;
    std::vector<Lane*> lanes;
    std::thread server;            // batch mode: runs thread 0's part; the callers only wait
    std::deque<Job*> queue;        // guarded by mu
    std::atomic<int> queued{0}, active{0};  // jobs waiting, jobs in lanes
    Engine* hub = this;            // engines that share the work take it from the queue of one of them
    std::vector<Engine*> team;     // the hub's
    int workers = 1;
    Lane* act[MAX_LANES]; int n_act = 0; bool stop;  // the lanes of this pass

    void forward(int t, uint32_t& e);
    void meet(int t, uint32_t& e, int normed);
    void schedule();
    void loop(int t, uint32_t& e);
    void run() {  // as thread 0, until no job is left
        { std::lock_guard<std::mutex> lk(mu); job++; }
        cv.notify_all();
        uint32_t e = bar.f[0].v.load();
        loop(0, e);
    }
};

namespace {
inline void rms_quant(QVec& v, const float* x, const float* w, int n, float eps, bool i8) {
    alignas(LINE) float u[WMAX + 16];
    float32x4_t a[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)}, mx = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 16)
        for (int j = 0; j < 4; j++) {
            float32x4_t xv = vld1q_f32(x + i + 4 * j), y = vmulq_f32(xv, vld1q_f32(w + i + 4 * j));
            a[j] = vfmaq_f32(a[j], xv, xv);
            mx = vmaxq_f32(mx, vabsq_f32(y));
            vst1q_f32(u + i + 4 * j, y);
        }
    float s = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3]))) / n + eps);
    quantize(v, u, n, vmaxvq_f32(mx), i8);
    if (i8) v.s *= s; else for (int i = 0; i < n; i++) v.f[i] *= s;
}

inline float dot(const float* a, const float* b, int n) {  // n: multiple of 8
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    for (int i = 0; i < n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
}

// Rows a <= r < b of one head: y = h q for TT tokens, from the matrix as it is stored (hb) and the pending terms.
// nn[j]: terms pending before token j. jf >= 0: bring the matrix up to date before token jf (bf, cf, kf: its decay
// and the cntf terms to add; if jf is 1, the last of them is token 0).
template <int TT>
inline void ssm_rows(float* hb, float* px, int a, int b, int N, int jf, int cntf, float bf, const float* cf, const float (*kf)[64], const int* nn,
                     const float (*q)[64], const float* beta, const float (*G)[PEND], float D, const float (*xi)[1024], const float (*z)[1024],
                     float (*y)[1088]) {
    const int n0 = nn[0];
    for (int r = a; r < b; r += 4) {
        float *h0 = hb + (size_t)r * N, *h1 = h0 + N, *h2 = h1 + N, *h3 = h2 + N;
        float* pr = px + (size_t)(r / 4) * PEND * 4;  // inputs of the pending tokens, these 4 rows
        float32x4_t s[TT][4], xv[TT];
        for (int j = 0; j < TT; j++) { xv[j] = vld1q_f32(xi[j] + r); for (int i = 0; i < 4; i++) s[j][i] = vdupq_n_f32(0); }
        if (jf < 0) {
            for (int n = 0; n < N; n += 4) {
                const float32x4_t v0 = vld1q_f32(h0 + n), v1 = vld1q_f32(h1 + n), v2 = vld1q_f32(h2 + n), v3 = vld1q_f32(h3 + n);
                for (int j = 0; j < TT; j++) {
                    const float32x4_t qv = vld1q_f32(q[j] + n);
                    s[j][0] = vfmaq_f32(s[j][0], v0, qv); s[j][1] = vfmaq_f32(s[j][1], v1, qv);
                    s[j][2] = vfmaq_f32(s[j][2], v2, qv); s[j][3] = vfmaq_f32(s[j][3], v3, qv);
                }
            }
        } else {
            float32x4_t cw[PEND];
            for (int i = 0; i < cntf; i++) cw[i] = vmulq_n_f32(jf && i == cntf - 1 ? xv[0] : vld1q_f32(pr + 4 * i), cf[i]);
            for (int n = 0; n < N; n += 4) {
                float32x4_t v0 = vld1q_f32(h0 + n), v1 = vld1q_f32(h1 + n), v2 = vld1q_f32(h2 + n), v3 = vld1q_f32(h3 + n);
                for (int j = 0; j < jf; j++) {  // tokens before the fold read the matrix as it was
                    const float32x4_t qv = vld1q_f32(q[j] + n);
                    s[j][0] = vfmaq_f32(s[j][0], v0, qv); s[j][1] = vfmaq_f32(s[j][1], v1, qv);
                    s[j][2] = vfmaq_f32(s[j][2], v2, qv); s[j][3] = vfmaq_f32(s[j][3], v3, qv);
                }
                v0 = vmulq_n_f32(v0, bf); v1 = vmulq_n_f32(v1, bf); v2 = vmulq_n_f32(v2, bf); v3 = vmulq_n_f32(v3, bf);
                for (int i = 0; i < cntf; i++) {
                    const float32x4_t kv = vld1q_f32(kf[i] + n);
                    v0 = vfmaq_laneq_f32(v0, kv, cw[i], 0); v1 = vfmaq_laneq_f32(v1, kv, cw[i], 1);
                    v2 = vfmaq_laneq_f32(v2, kv, cw[i], 2); v3 = vfmaq_laneq_f32(v3, kv, cw[i], 3);
                }
                vst1q_f32(h0 + n, v0); vst1q_f32(h1 + n, v1); vst1q_f32(h2 + n, v2); vst1q_f32(h3 + n, v3);
                for (int j = jf; j < TT; j++) {
                    const float32x4_t qv = vld1q_f32(q[j] + n);
                    s[j][0] = vfmaq_f32(s[j][0], v0, qv); s[j][1] = vfmaq_f32(s[j][1], v1, qv);
                    s[j][2] = vfmaq_f32(s[j][2], v2, qv); s[j][3] = vfmaq_f32(s[j][3], v3, qv);
                }
            }
            if (!jf) vst1q_f32(pr, vld1q_f32(pr + 4 * (cntf - 1)));  // the last token stays on the list
        }
        for (int j = 0; j < TT; j++) {
            const float32x4_t acc = vpaddq_f32(vpaddq_f32(s[j][0], s[j][1]), vpaddq_f32(s[j][2], s[j][3]));  // one row per lane
            float32x4_t yv = vfmaq_n_f32(vmulq_n_f32(acc, beta[j]), xv[j], G[j][nn[j]] + D);
            if (j && jf > 0) yv = vfmaq_n_f32(yv, xv[0], G[j][0]);  // after a fold between the tokens, token 0 is the whole list
            else {
                for (int i = 0; i < n0; i++) yv = vfmaq_n_f32(yv, vld1q_f32(pr + 4 * i), G[j][i]);
                for (int i = 0; i < j; i++) yv = vfmaq_n_f32(yv, xv[i], G[j][n0 + i]);
            }
            vst1q_f32(y[j] + r, vmulq_f32(yv, vsilu(vld1q_f32(z[j] + r))));
        }
        if (jf > 0) { vst1q_f32(pr, xv[0]); vst1q_f32(pr + 4, xv[TT - 1]); }
        else for (int j = 0; j < TT; j++) vst1q_f32(pr + 4 * (n0 + j), xv[j]);
    }
}

}  // namespace

void Lane::fetch(int t, int i) {
    Ctx& X = ctx[t];
    for (int j = 0; j < T; j++) memcpy(X.in[i][j], pub[X.par][i].part[j], m.c.d * 4);
}

void Lane::add(int t, int normed) {  // the sum runs in the same order everywhere, so the copies of x stay identical
    Ctx& X = ctx[t];
    const int d = m.c.d, par = X.par;
    for (int j = 0; j < T; j++) {
        float mul = 1;
        if (normed) {  // RMSNorm before the projection: the sum of squares comes in parts too
            float sum = 0;
            for (int i = 0; i < nt; i++) sum += pub[par][i].sum[j];
            mul = 1 / sqrtf(sum / normed + 1e-6f);
        }
        float* x = X.x[j];
        const float* src[16];
        for (int i = 0; i < nt; i++) src[i] = i == t ? pub[par][t].part[j] : X.in[i][j];
        for (int i = 0; i < d; i += 4) {
            float32x4_t a = vld1q_f32(src[0] + i);
            for (int k = 1; k < nt; k++) a = vaddq_f32(a, vld1q_f32(src[k] + i));
            vst1q_f32(x + i, vfmaq_n_f32(vld1q_f32(x + i), a, mul));
        }
    }
    X.par ^= 1;
}

// End of a sub-layer: wait for the other threads and add all parts to x. A part is fetched as soon as its thread is
// done, while the slower ones are still at work.
void Engine::meet(int t, uint32_t& e, int normed) {
    const uint32_t ep = ++e;
    bar.f[t].v.store(ep, std::memory_order_release);
    bool have[16] = {false};
    for (int left = nt - 1, spins = 0; left;) {
        for (int i = 0; i < nt; i++) {
            if (i == t || have[i] || !bar.up(i, ep)) continue;
            for (int k = 0; k < n_act; k++) act[k]->fetch(t, i);
            have[i] = true; left--;
        }
        if (left && ++spins > 20000) { sched_yield(); spins = 0; }
    }
    for (int k = 0; k < n_act; k++) act[k]->add(t, normed);
}

void Lane::mlp(int t, const float* n2, const Mat& gate, const Mat& up, const Mat& down) {
    Scratch& c = scr[t]; const Ctx& X = ctx[t]; const int par = X.par;
    const bool i8 = m.c.bits == 8;
    alignas(LINE) float g[MT][WMAX], u[MT][WMAX];
    float *gp[MT] = {g[0], g[1]}, *upp[MT] = {u[0], u[1]}, *pp[MT] = {pub[par][t].part[0], pub[par][t].part[1]};
    for (int k = 0; k < T; k++) rms_quant(c.v[k], X.x[k], n2, m.c.d, 1e-6f, i8);
    int a, b; split(gate.panels, t, nt, a, b);
    matvec(gate, t, T, c.v, nullptr, a, b, gp);
    matvec(up, t, T, c.v, nullptr, a, b, upp);
    for (int k = 0; k < T; k++) {  // this thread's rows go through its columns of down, with a scale of their own
        float32x4_t mx = vdupq_n_f32(0);
        for (int i = a * R; i < b * R; i += 4) {
            float32x4_t r = vmulq_f32(vsilu(vld1q_f32(g[k] + i)), vld1q_f32(u[k] + i));
            mx = vmaxq_f32(mx, vabsq_f32(r));
            vst1q_f32(g[k] + i, r);
        }
        quantize(c.v[k], g[k] + a * R, (b - a) * R, vmaxvq_f32(mx), i8);
    }
    matvec(down, t, T, c.v, nullptr, 0, down.panels, pp);
    MARK(8)
}

void Lane::mamba(int t, int li) {
    Scratch& c = scr[t]; const Ctx& X = ctx[t]; const int par = X.par;
    const Layer& l = m.layers[li];
    const Mamba& w = l.m;
    const int H = m.c.H, P = m.c.P, N = m.c.N, na = m.c.na;
    const bool i8 = m.c.bits == 8;
    for (int k = 0; k < T; k++) rms_quant(c.v[k], X.x[k], l.n1, m.c.d, 1e-6f, i8);
    float *zp[MT] = {c.z[0], c.z[1]}, *xip[MT] = {c.xi[0], c.xi[1]}, *rp[MT] = {c.rest[0], c.rest[1]};
    float* pp[MT] = {pub[par][t].part[0], pub[par][t].part[1]};
    int r0, r1; mrows(t, r0, r1);
    matvec(w.z, t, T, c.v, nullptr, r0 / R, r1 / R, zp);
    matvec(w.x, t, T, c.v, nullptr, r0 / R, r1 / R, xip);
    matvec(w.rest, t, T, c.v, nullptr, 0, w.rest.panels, rp);  // B, C, dt, A, lambda, theta: small, and every thread needs all of it
    MARK(2)

    alignas(16) float bn[MT][64], cn[MT][64], tth[MT][32];
    for (int j = 0; j < T; j++) {
        const float *Bp = c.rest[j], *Cp = Bp + N, *pth = Cp + N + 3 * H;
        float sb = 0, sc = 0;
        for (int n = 0; n < N; n++) { sb += Bp[n] * Bp[n]; sc += Cp[n] * Cp[n]; }
        sb = 1 / sqrtf(sb / N + 1e-5f); sc = 1 / sqrtf(sc / N + 1e-5f);
        for (int n = 0; n < N; n++) { bn[j][n] = Bp[n] * sb * w.Bw[n]; cn[j][n] = Cp[n] * sc * w.Cw[n]; }
        for (int n = 0; n < na; n += 4) vst1q_f32(tth[j] + n, vmulq_n_f32(vtanh_(vld1q_f32(pth + n)), (float)M_PI));
    }
    // A head's state is a matrix h (P x N): every token scales it and adds two rank-1 terms, h = al h + cb x' k'^T + cg x k^T,
    // and reads y = h q. The terms stay pending instead: with h0 the matrix as it was stored and i over the pending tokens,
    //     h = beta h0 + sum_i c_i x_i k_i^T,    y = beta (h0 q) + sum_i c_i (k_i q) x_i,
    // so a token costs one dot product per row plus a few scaled vectors, and h0 is rewritten ("fold") only when the list is
    // full. The last token always stays on the list: the next one adds its second term.
    // Folds happen at fixed positions (before every FOLD-th token), so a token is computed the same way whether it is
    // the first or the second of its pass.
    const int pos0 = s->pos, sel = s->sel;
    const bool done = s->folded == pos0;  // the last pass folded before its second token, which was then rejected
    const int cnt = pos0 == 0 || done ? 1 : 2 + (pos0 - 1) % FOLD;
    const int jf = pos0 > 0 && pos0 % FOLD == 0 ? (done ? -1 : 0) : T == 2 && (pos0 + 1) % FOLD == 0 ? 1 : -1;
    int hfirst, hn; mheads(t, hfirst, hn);
    for (int hh = hfirst; hh < hfirst + hn; hh++) {
        const int a = std::max(r0, hh * P), b = std::min(r1, (hh + 1) * P);
        MHead& M = s->mh[li][t][hh - hfirst];
        alignas(16) float k[MT][64], q[MT][64], an[32], cs[32], sn[32], cc[PEND], cf[PEND], kf[PEND][64], G[MT][PEND];
        float beta[MT], bcur = M.beta[sel], bf = 1;
        const float D = w.D[hh];
        int nn[MT], n = cnt, cntf = 0;
        memcpy(cc, M.c[sel], sizeof cc);
        memcpy(an, M.ang[sel], na * 4);
        if (done) { bcur = 1; cc[0] = 0; }
        for (int j = 0; j < T; j++) {
            if (j == jf) {  // the terms go into the matrix; the last token stays on the list, with weight 0
                cntf = n; bf = bcur;
                memcpy(cf, cc, sizeof cf); memcpy(kf, M.k, (size_t)n * 64 * 4);
                memcpy(M.k[0], kf[n - 1], 64 * 4);
                bcur = 1; cc[0] = 0; n = 1;
            }
            const float *pdt = c.rest[j] + 2 * N, *pA = pdt + H, *pl = pA + H;
            float u = pdt[hh] + w.dt_bias[hh];
            float dt = std::max(u, 0.0f) + log1pf(expf(-fabsf(u)));
            float A = std::min(-(std::max(pA[hh], 0.0f) + 1 / (1 - std::min(pA[hh], 0.0f))), -m.c.A_floor);
            float lam = 1 / (1 + expf(-pl[hh]));
            const float al = expf(dt * A), cb = al * dt * (1 - lam), cg = lam * dt;
            for (int i = 0; i < na; i += 4) {
                float32x4_t ang = vfmaq_n_f32(vld1q_f32(an + i), vld1q_f32(tth[j] + i), dt);
                ang = vfmsq_n_f32(ang, vrndmq_f32(vmulq_n_f32(ang, (float)(0.5 / M_PI))), (float)(2 * M_PI));
                float32x4_t sv, cv_; vsincos(ang, sv, cv_);
                vst1q_f32(an + i, ang); vst1q_f32(sn + i, sv); vst1q_f32(cs + i, cv_);
            }
            for (int i = 0; i < N; i++) { k[j][i] = bn[j][i] + w.Bb[hh * N + i]; q[j][i] = cn[j][i] + w.Cb[hh * N + i]; }
            for (int i = 0; i < na; i += 4) {
                float32x4_t cv_ = vld1q_f32(cs + i), si = vld1q_f32(sn + i);
                for (float* vec : {k[j], q[j]}) {
                    float32x4x2_t in = vld2q_f32(vec + 2 * i), o;
                    o.val[0] = vfmsq_f32(vmulq_f32(in.val[0], cv_), in.val[1], si); o.val[1] = vfmaq_f32(vmulq_f32(in.val[0], si), in.val[1], cv_);
                    vst2q_f32(vec + 2 * i, o);
                }
            }
            // n: this token's place on the list
            bcur *= al;
            for (int i = 0; i < n; i++) cc[i] *= al;
            cc[n - 1] += cb; cc[n] = cg;
            memcpy(M.k[n], k[j], N * 4);
            for (int i = 0; i <= n; i++) G[j][i] = cc[i] * dot(M.k[i], q[j], N);
            beta[j] = M.beta[j] = bcur;  // kept for both outcomes of a draft: commit() says which one counts
            memcpy(M.c[j], cc, sizeof cc); memcpy(M.ang[j], an, na * 4);
            nn[j] = n++;
        }
        if (T == 2) ssm_rows<2>(s->h[li], s->px[li], a, b, N, jf, cntf, bf, cf, kf, nn, q, beta, G, D, c.xi, c.z, c.y);
        else ssm_rows<1>(s->h[li], s->px[li], a, b, N, jf, cntf, bf, cf, kf, nn, q, beta, G, D, c.xi, c.z, c.y);
    }
    MARK(3)
    for (int j = 0; j < T; j++) {  // RMSNorm (the scale needs every thread's rows: applied in absorb), then this thread's columns of out
        float32x4_t sq = vdupq_n_f32(0), mx = sq;
        for (int r = r0; r < r1; r += 4) {
            float32x4_t yv = vld1q_f32(c.y[j] + r);
            sq = vfmaq_f32(sq, yv, yv);
            yv = vmulq_f32(yv, vld1q_f32(w.onorm + r));
            mx = vmaxq_f32(mx, vabsq_f32(yv));
            vst1q_f32(c.y[j] + r, yv);
        }
        pub[par][t].sum[j] = vaddvq_f32(sq);
        quantize(c.v[j], c.y[j] + r0, r1 - r0, vmaxvq_f32(mx), i8);
    }
    matvec(w.out[t], t, T, c.v, nullptr, 0, w.out[t].panels, pp);
    MARK(4)
}

namespace {
#if defined(__ARM_NEON)
// Attention over the latent cache for up to 4 queries (heads x tokens) that share one stream of it.
// q: D x 8 (query in lane), at: per query KVB weights per block
template <int Q> inline void score_block(const float16_t* kv, const float16_t* q, int D, float16_t* const* out) {
    for (int half = 0; half < KVB; half += 32) {
        float16x8_t a[Q][4];
#pragma clang loop unroll(full)
        for (int j = 0; j < Q; j++) for (int i = 0; i < 4; i++) a[j][i] = vdupq_n_f16(0);
        for (int c = 0; c < D; c++) {
            const float16_t* p = kv + (size_t)c * KVB + half;
            const float16x4_t qv = vld1_f16(q + 4 * c);
#define L(i) { const float16x8_t x = vld1q_f16(p + 8 * i); a[0][i] = vfmaq_lane_f16(a[0][i], x, qv, 0); \
               if (Q > 1) a[1 % Q][i] = vfmaq_lane_f16(a[1 % Q][i], x, qv, 1); if (Q > 2) a[2 % Q][i] = vfmaq_lane_f16(a[2 % Q][i], x, qv, 2); \
               if (Q > 3) a[3 % Q][i] = vfmaq_lane_f16(a[3 % Q][i], x, qv, 3); }
            L(0) L(1) L(2) L(3)
#undef L
        }
        for (int j = 0; j < Q; j++) for (int i = 0; i < 4; i++) vst1q_f16(out[j] + half + 8 * i, a[j][i]);
    }
}
template <int Q> inline void mix_block(const float16_t* kv, const float16_t* const* at, int Dc, float16x8_t (*ctx)[128]) {
    for (int half = 0; half < KVB; half += 32) {
        float16x8_t w[Q][4];
        for (int j = 0; j < Q; j++) for (int i = 0; i < 4; i++) w[j][i] = vld1q_f16(at[j] + half + 8 * i);
        for (int c = 0; c < Dc; c++) {
            const float16_t* p = kv + (size_t)c * KVB + half;
            const float16x8_t x0 = vld1q_f16(p), x1 = vld1q_f16(p + 8), x2 = vld1q_f16(p + 16), x3 = vld1q_f16(p + 24);
#pragma clang loop unroll(full)
            for (int j = 0; j < Q; j++)
                ctx[j][c] = vfmaq_f16(vfmaq_f16(vfmaq_f16(vfmaq_f16(ctx[j][c], x0, w[j][0]), x1, w[j][1]), x2, w[j][2]), x3, w[j][3]);
        }
    }
}
// softmax of the first S scores (in place); the rest of the last block gets weight 0
inline void softmax16(float16_t* sc, int S, float* at) {
    const int n = (S + KVB - 1) / KVB * KVB;
    for (int i = S; i < n; i++) sc[i] = -INFINITY;
    float16x8_t mxv = vdupq_n_f16(-INFINITY);
    for (int i = 0; i < n; i += 8) mxv = vmaxq_f16(mxv, vld1q_f16(sc + i));
    float32x4_t mm = vdupq_n_f32(vmaxvq_f16(mxv)), s0 = vdupq_n_f32(0), s1 = s0;
    for (int i = 0; i < n; i += 8) {
        float16x8_t v16 = vld1q_f16(sc + i);
        float32x4_t e0 = vexp(vsubq_f32(vcvt_f32_f16(vget_low_f16(v16)), mm)), e1 = vexp(vsubq_f32(vcvt_high_f32_f16(v16), mm));
        vst1q_f32(at + i, e0); vst1q_f32(at + i + 4, e1);
        s0 = vaddq_f32(s0, e0); s1 = vaddq_f32(s1, e1);
    }
    for (int i = S; i < n; i++) at[i] = 0;
    float inv = 1 / vaddvq_f32(vaddq_f32(s0, s1));
    for (int i = 0; i < n; i += 8)
        vst1q_f16(sc + i, vcombine_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(at + i), inv)), vcvt_f16_f32(vmulq_n_f32(vld1q_f32(at + i + 4), inv))));
}
#elif defined(__AVX2__)
// One query against one KVB block. Cache stays half precision; arithmetic is fp32.
inline void score_query_x86(const Half* kv, const float* q, int D, float* out) {
    __m256 a[8];
    for (auto& v : a) v = _mm256_setzero_ps();
    for (int c = 0; c < D; c++) {
        const __m256 qc = _mm256_set1_ps(q[c]);
        const Half* p = kv + (size_t)c * KVB;
        for (int j = 0; j < 8; j++) {
            const __m128i h = _mm_loadu_si128((const __m128i*)(p + 8 * j));
            a[j] = _mm256_fmadd_ps(_mm256_cvtph_ps(h), qc, a[j]);
        }
    }
    for (int j = 0; j < 8; j++) _mm256_storeu_ps(out + 8 * j, a[j]);
}

inline void softmax_x86(const float* sc, int S, int n, float* at) {
    float mx = -INFINITY;
    int i = 0;
    for (; i + 4 <= S; i += 4) mx = std::max(mx, vmaxvq_f32(vld1q_f32(sc + i)));
    for (; i < S; i++) mx = std::max(mx, sc[i]);
    const float32x4_t mv = vdupq_n_f32(mx);
    float32x4_t sumv = vdupq_n_f32(0);
    i = 0;
    for (; i + 4 <= S; i += 4) {
        const float32x4_t e = vexp(vsubq_f32(vld1q_f32(sc + i), mv));
        vst1q_f32(at + i, e);
        sumv = vaddq_f32(sumv, e);
    }
    float sum = vaddvq_f32(sumv);
    for (; i < S; i++) { at[i] = expf(sc[i] - mx); sum += at[i]; }
    for (i = S; i < n; i++) at[i] = 0;
    const float inv = 1.0f / sum;
    for (i = 0; i < n; i += 4) vst1q_f32(at + i, vmulq_n_f32(vld1q_f32(at + i), inv));
}

inline void mix_block_x86(const Half* block, int Dc, const float* w, float* ctx) {  // ctx += one block's share
    for (int c = 0; c < Dc; c++) {
        const Half* p = block + (size_t)c * KVB;
        __m256 acc = _mm256_setzero_ps();
        for (int j = 0; j < 8; j++) {
            const __m128i h = _mm_loadu_si128((const __m128i*)(p + 8 * j));
            acc = _mm256_fmadd_ps(_mm256_cvtph_ps(h), _mm256_loadu_ps(w + 8 * j), acc);
        }
        const __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
        ctx[c] += vaddvq_f32(vaddq_f32(lo, hi));
    }
}
#endif

}  // namespace

void Lane::mla(int t, int li) {
    Scratch& c = scr[t]; const Ctx& X = ctx[t]; const int par = X.par;
    QVec* v = c.v;
    const Layer& l = m.layers[li];
    const Mla& w = l.a;
    const int Hn = m.c.mh, Dn = m.c.Dn, Dr = m.c.Dr, Dv = m.c.Dv, Dc = m.c.Dc, D = Dc + Dr, hr = Dr / 2;
    const bool i8 = m.c.bits == 8;
    const float scale = 1 / sqrtf((float)(Dn + Dr));
    for (int j = 0; j < T; j++) rms_quant(v[j], X.x[j], l.n1, m.c.d, 1e-6f, i8);
    float *aqp[MT] = {c.aq[0], c.aq[1]}, *akp[MT] = {c.akv[0], c.akv[1]}, *pp[MT] = {pub[par][t].part[0], pub[par][t].part[1]};
    int h0, h1; split(Hn, t, nt, h0, h1);  // its heads
    const int pq = (Dn + Dr) / R, pos0 = s->pos, full = pos0 / KVB, nb = (pos0 + T + KVB - 1) / KVB;
    matvec(w.q, t, T, v, nullptr, h0 * pq, h1 * pq, aqp);
    matvec(w.kv, t, T, v, nullptr, 0, w.kv.panels, akp);  // the new cache entry: small, and every thread needs it
    MARK(5)
    // Blocks still being filled: every thread writes the entry into a copy of its own (thread 0's is the cache itself),
    // so no thread reads lines another one writes. A full block is read from the cache by all.
    Half *const shared = s->kv[li], *const mine = t ? s->kvp[li][t] : nullptr;
    auto block = [&](int bk) { return bk < full || !mine ? shared + (size_t)bk * D * KVB : mine + (size_t)(bk & 1) * D * KVB; };
    float mxj[MT] = {0, 0};
    if (t == 0 || h1 > h0) for (int j = 0; j < T; j++) {  // append the latents and rotated keys
        const int pos = pos0 + j;
        const float *akv = c.akv[j], *rc = rope + (size_t)pos * Dr, *rs = rc + hr;
        float sq = 0;
        for (int i = 0; i < Dc; i++) sq += akv[i] * akv[i];
        sq = 1 / sqrtf(sq / Dc + 1e-6f);
        Half* p = block(pos / KVB) + pos % KVB;
        for (int i = 0; i < Dc; i++) p[i * KVB] = to_half(akv[i] * sq * w.knorm[i]);
        const float* r = akv + Dc;
        for (int i = 0; i < hr; i++) {
            p[(Dc + i) * KVB] = to_half(r[i] * rc[i] - r[i + hr] * rs[i]);
            p[(Dc + i + hr) * KVB] = to_half(r[i] * rs[i] + r[i + hr] * rc[i]);
        }
    }
#if defined(__ARM_NEON)
    alignas(LINE) float16_t qh[MT][8][256];
#else
    alignas(LINE) float qh[MT][8][256];
#endif
    for (int j = 0; j < T; j++) for (int hh = h0; hh < h1; hh++) {
        const float *q = c.aq[j] + hh * (Dn + Dr), *rc = rope + (size_t)(pos0 + j) * Dr, *rs = rc + hr;
#if defined(__ARM_NEON)
        float16_t* qo = qh[j][hh];
#else
        float* qo = qh[j][hh];
#endif
        alignas(LINE) float ql[128];
        quantize(v[0], q, Dn, maxabs(q, Dn), i8);
        const int pk = Dc / R;
        float* qlp = ql - hh * Dc;
        matvec(w.kup, t, 1, v, &scale, hh * pk, (hh + 1) * pk, &qlp);
#if defined(__ARM_NEON)
        for (int i = 0; i < Dc; i++) qo[i] = (float16_t)ql[i];
#else
        for (int i = 0; i < Dc; i++) qo[i] = ql[i];
#endif
        const float* r = q + Dn;
        for (int i = 0; i < hr; i++) {
#if defined(__ARM_NEON)
            qo[Dc + i] = (float16_t)((r[i] * rc[i] - r[i + hr] * rs[i]) * scale);
            qo[Dc + i + hr] = (float16_t)((r[i] * rs[i] + r[i + hr] * rc[i]) * scale);
#else
            qo[Dc + i] = (r[i] * rc[i] - r[i + hr] * rs[i]) * scale;
            qo[Dc + i + hr] = (r[i] * rs[i] + r[i + hr] * rc[i]) * scale;
#endif
        }
    }

#if defined(__ARM_NEON)
    static thread_local struct alignas(LINE) { float16_t sc[4][4096 + 128]; float at[4096 + 128]; float16x8_t mix[4][128]; } w4;
    const int nq = (h1 - h0) * T;
    for (int g = 0; g < nq; g += 4) {
        const int Q = std::min(4, nq - g);
        alignas(LINE) float16_t q4[256 * 4] = {0};
        float16_t* sp[4] = {w4.sc[0], w4.sc[1], w4.sc[2], w4.sc[3]};
        for (int i = 0; i < Q; i++) {
            const float16_t* q = qh[(g + i) % T][h0 + (g + i) / T];
            for (int c = 0; c < D; c++) q4[4 * c + i] = q[c];
        }
        for (int bk = 0; bk < nb; bk++) {
            const float16_t* p = block(bk);
            float16_t* o[4] = {sp[0] + bk * KVB, sp[1] + bk * KVB, sp[2] + bk * KVB, sp[3] + bk * KVB};
            if (Q == 4) score_block<4>(p, q4, D, o); else if (Q == 3) score_block<3>(p, q4, D, o);
            else if (Q == 2) score_block<2>(p, q4, D, o); else score_block<1>(p, q4, D, o);
        }
        for (int i = 0; i < Q; i++) {
            const int S = pos0 + (g + i) % T + 1;
            softmax16(sp[i], S, w4.at);
            if (S <= (nb - 1) * KVB) memset(sp[i] + (nb - 1) * KVB, 0, KVB * 2);  // block opened by the second token
            memset(w4.mix[i], 0, sizeof w4.mix[i]);
        }
        for (int bk = 0; bk < nb; bk++) {
            const float16_t* p = block(bk);
            const float16_t* o[4] = {sp[0] + bk * KVB, sp[1] + bk * KVB, sp[2] + bk * KVB, sp[3] + bk * KVB};
            if (Q == 4) mix_block<4>(p, o, Dc, w4.mix); else if (Q == 3) mix_block<3>(p, o, Dc, w4.mix);
            else if (Q == 2) mix_block<2>(p, o, Dc, w4.mix); else mix_block<1>(p, o, Dc, w4.mix);
        }
        for (int i = 0; i < Q; i++) {
            const int j = (g + i) % T, hh = h0 + (g + i) / T;
            alignas(LINE) float ctx[128];
            for (int cc = 0; cc < Dc; cc++) {
                float16x8_t u = w4.mix[i][cc];
                ctx[cc] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(u)), vcvt_high_f32_f16(u)));
            }
            quantize(v[0], ctx, Dc, maxabs(ctx, Dc), i8);
            float* yp = c.y[j];
            matvec(w.vup, t, 1, v, nullptr, hh * (Dv / R), (hh + 1) * (Dv / R), &yp);
            mxj[j] = std::max(mxj[j], maxabs(yp + hh * Dv, Dv));
        }
    }
#elif defined(__AVX2__)
    static thread_local struct alignas(LINE) {
        float sc[4096 + 128];
        float at[4096 + 128];
    } w4;
    for (int j = 0; j < T; j++) for (int hh = h0; hh < h1; hh++) {
        const float* q = qh[j][hh];
        for (int bk = 0; bk < nb; bk++) score_query_x86(block(bk), q, D, w4.sc + bk * KVB);
        const int S = pos0 + j + 1;
        softmax_x86(w4.sc, S, nb * KVB, w4.at);
        alignas(LINE) float ctx[128] = {0};
        for (int bk = 0; bk < nb; bk++) mix_block_x86(block(bk), Dc, w4.at + bk * KVB, ctx);
        quantize(v[0], ctx, Dc, maxabs(ctx, Dc), i8);
        float* yp = c.y[j];
        matvec(w.vup, t, 1, v, nullptr, hh * (Dv / R), (hh + 1) * (Dv / R), &yp);
        mxj[j] = std::max(mxj[j], maxabs(yp + hh * Dv, Dv));
    }
#endif
    MARK(6)
    for (int j = 0; j < T; j++) quantize(v[j], c.y[j] + h0 * Dv, (h1 - h0) * Dv, mxj[j], i8);
    matvec(w.o[t], t, T, v, nullptr, 0, w.o[t].panels, pp);
    MARK(7)
}

void Lane::topk(int t, int j) {  // logits of position j, rows of this thread: ban, penalty, K best above the guess
    int a, b; split(m.head.panels, t, nt, a, b);
    a *= R; b = std::min(b * R, m.c.V);
    float* lg = logits[j];
    for (int id : ban) if (id >= a && id < b) lg[id] = -INFINITY;
    if (p.rep != 1.0f) for (int id : pen[j]) if (id >= a && id < b) lg[id] = lg[id] > 0 ? lg[id] / p.rep : lg[id] * p.rep;
    part[t].n[j] = scan(logits[j], a, b, guess, part[t].c[j]);
}

int Lane::scan(const float* lg, int a, int b, float guess, Cand* c) const {
    const int K = this->K();
    int n = 0;
    float thr = guess;
    auto cut = [&] {  // keep the K best, raise the bar
        std::nth_element(c, c + K - 1, c + n, [](const Cand& x, const Cand& y) { return x.l > y.l; });
        n = K; thr = c[K - 1].l;
    };
    for (int i = a; i < b; i += 16) {
        float32x4_t T = vdupq_n_f32(thr);
        uint32x4_t g = vorrq_u32(vorrq_u32(vcgtq_f32(vld1q_f32(lg + i), T), vcgtq_f32(vld1q_f32(lg + i + 4), T)),
                                 vorrq_u32(vcgtq_f32(vld1q_f32(lg + i + 8), T), vcgtq_f32(vld1q_f32(lg + i + 12), T)));
        if (!vmaxvq_u32(g)) continue;
        for (int u = i; u < i + 16; u++) if (lg[u] > thr) c[n++] = {lg[u], u};
        if (n > 2 * K + 16 || n > 230) cut();
    }
    if (n > K) cut();
    return n;
}

void Lane::merge(int i) {  // the threads' candidates for position i -> s->cand
    auto& c = s->cand;
    c.clear();
    for (int t = 0; t < nt; t++) c.insert(c.end(), part[t].c[i], part[t].c[i] + part[t].n[i]);
    const size_t k = K();
    auto gt = [](const Cand& a, const Cand& b) { return a.l > b.l; };
    if (c.size() < k && guess > -INFINITY) {  // the guess was too high (rare): scan everything
        c.resize(256);
        c.resize(scan(logits[i], 0, m.c.V, -INFINITY, c.data()));
    }
    if (c.size() > k) { std::nth_element(c.begin(), c.begin() + k - 1, c.end(), gt); c.resize(k); }
    std::sort(c.begin(), c.end(), gt);
    s->kth = c.back().l;
}

int Lane::nucleus(float* pr, float& mass) const {  // smallest set of candidates with mass >= top_p
    const auto& c = s->cand;
    if (p.temperature <= 0) { pr[0] = mass = 1; return 1; }
    const int n = (int)c.size();
    float tot = 0;
    for (int i = 0; i < n; i++) { pr[i] = expf((c[i].l - c[0].l) / p.temperature); tot += pr[i]; }
    int keep = 0;
    mass = 0;
    while (keep < n) { mass += pr[keep++]; if (mass >= p.top_p * tot) break; }
    return keep;
}
float Lane::uniform() {
    s->rng += 0x9E3779B97F4A7C15ull;
    uint64_t r = s->rng; r = (r ^ (r >> 30)) * 0xBF58476D1CE4E5B9ull; r = (r ^ (r >> 27)) * 0x94D049BB133111EBull; r ^= r >> 31;
    return (float)((r >> 40) * (1.0 / (1 << 24)));
}
int Lane::draw(const float* pr, int n, float mass, int skip) {  // skip: index left out (a rejected draft)
    if (skip >= 0) mass -= pr[skip];
    float u = uniform() * mass;
    int last = -1;
    for (int i = 0; i < n; i++) { if (i == skip) continue; last = i; u -= pr[i]; if (u < 0) break; }
    return s->cand[last].id;
}

void Lane::embed(int token, float* o) const {
    const int d = m.c.d;
    const uint8_t* rec = m.head.at[0] + (size_t)(token / R) * m.head.rec;
    if (m.head.bits == 8) {
        const int8_t* w = (const int8_t*)rec + HDR + (token % R) * 4;
        const float sc = ((const float*)rec)[token % R];
        for (int i = 0; i < d; i += 4, w += 4 * R) for (int j = 0; j < 4; j++) o[i + j] = w[j] * sc;
    } else {
        const float* w = (const float*)(rec + HDR) + token % R;
        for (int i = 0; i < d; i++) o[i] = w[(size_t)i * R];
    }
}

void Lane::penalties(int t, int i) {
    uint64_t* seen = scr[t].seen;  // distinct tokens among the last 64 up to position i of this pass
    auto& q = pen[i];
    q.clear();
    const int n = (int)s->recent.size() + i + 1;
    for (int k = std::max(n - 64, 0); k < n; k++) {
        const int id = k < (int)s->recent.size() ? s->recent[k] : tok[k - (int)s->recent.size()];
        uint64_t& w = seen[id >> 6];
        if (w >> (id & 63) & 1) continue;
        w |= 1ull << (id & 63);
        q.push_back(id);
    }
    for (int id : q) seen[id >> 6] = 0;
}

void Lane::draft1(int t) {  // MTP: hidden state + embedding of tok[0] -> guess of tok[1]
    Scratch& c = scr[t]; Ctx& X = ctx[t];
    const int d = m.c.d;
    const bool i8 = m.c.bits == 8;
    alignas(LINE) float u[2048];
    // [norm(h), norm(embedding)]: h is the last row this thread kept of the previous pass (the session's copy in a new call)
    const float* hid = keep ? X.x[keep - 1] : s->hidden;
    float sq = 0;
    for (int i = 0; i < d; i++) sq += hid[i] * hid[i];
    sq = 1 / sqrtf(sq / d + 1e-6f);
    for (int i = 0; i < d; i++) u[i] = hid[i] * sq * m.mtp.nh[i];
    embed(tok[0], X.x[0]);
    sq = 0;
    for (int i = 0; i < d; i++) sq += X.x[0][i] * X.x[0][i];
    sq = 1 / sqrtf(sq / d + 1e-6f);
    for (int i = 0; i < d; i++) u[d + i] = X.x[0][i] * sq * m.mtp.ne[i];
    quantize(c.he, u, 2 * d, maxabs(u, 2 * d), i8);
    int a, b; split(m.mtp.proj.panels, t, nt, a, b);
    float* xp = xd;
    matvec(m.mtp.proj, t, 1, &c.he, nullptr, a, b, &xp);
    MARK(1)
}
void Lane::draft2(int t) {
    Scratch& c = scr[t]; Ctx& X = ctx[t];
    const int d = m.c.d;
    const bool i8 = m.c.bits == 8;
    alignas(LINE) float g[WMAX], up[WMAX];
    float* xw = X.xw;
    int a, b;
    memcpy(xw, xd, d * 4);
    rms_quant(c.v[0], xw, m.mtp.n2, d, 1e-6f, i8);
    split(m.mtp.gate.panels, t, nt, a, b);
    float *gp = g, *upp = up, *pp = pub[X.par][t].part[0];
    matvec(m.mtp.gate, t, 1, c.v, nullptr, a, b, &gp);
    matvec(m.mtp.up, t, 1, c.v, nullptr, a, b, &upp);
    float32x4_t mx = vdupq_n_f32(0);
    for (int i = a * R; i < b * R; i += 4) {
        float32x4_t r = vmulq_f32(vsilu(vld1q_f32(g + i)), vld1q_f32(up + i));
        mx = vmaxq_f32(mx, vabsq_f32(r));
        vst1q_f32(g + i, r);
    }
    quantize(c.v[0], g + a * R, (b - a) * R, vmaxvq_f32(mx), i8);
    matvec(m.mtp.down[t], t, 1, c.v, nullptr, 0, m.mtp.down[t].panels, &pp);
    MARK(1)
}
void Lane::draft3(int t) {
    Scratch& c = scr[t]; Ctx& X = ctx[t];
    const int d = m.c.d, par = X.par;
    const bool i8 = m.c.bits == 8;
    float* xw = X.xw;
    int a, b;
    for (int i = 0; i < d; i += 4) {
        float32x4_t s4 = vld1q_f32(pub[par][0].part[0] + i);
        for (int k = 1; k < nt; k++) s4 = vaddq_f32(s4, vld1q_f32(pub[par][k].part[0] + i));
        vst1q_f32(xw + i, vaddq_f32(vld1q_f32(xw + i), s4));
    }
    X.par ^= 1;
    rms_quant(c.v[0], xw, m.mtp.norm, d, 1e-6f, i8);
    split(std::min(m.head.panels, DRAFT_VOCAB / R), t, nt, a, b);
    matvec(m.head, t, 1, c.v, nullptr, a, b, &dlogits);
    Cand best = {-INFINITY, 0};
    for (int i = a * R; i < b * R; i += 16) {
        float32x4_t q = vmaxq_f32(vmaxq_f32(vld1q_f32(dlogits + i), vld1q_f32(dlogits + i + 4)), vmaxq_f32(vld1q_f32(dlogits + i + 8), vld1q_f32(dlogits + i + 12)));
        if (vmaxvq_f32(q) <= best.l) continue;
        for (int j = i; j < i + 16; j++) {
            float lg = dlogits[j];
            if (lg <= best.l) continue;
            if (p.rep != 1.0f && std::find(pen[0].begin(), pen[0].end(), j) != pen[0].end()) lg = lg > 0 ? lg / p.rep : lg * p.rep;
            if (lg > best.l) best = {lg, j};
        }
    }
    part[t].best = best;
    MARK(1)
}
void Lane::draft_pick(int t) {
    Cand best = part[0].best;
    for (int i = 1; i < nt; i++) if (part[i].best.l > best.l) best = part[i].best;
    tok[1] = best.id;
    penalties(t, 1);
}

void Lane::head(int t) {
    if (!want[T - 1] && !want[0]) return;
    Scratch& c = scr[t]; const Ctx& X = ctx[t];
    const int j0 = want[0] ? 0 : T - 1, n = T - j0;
    for (int j = j0; j < T; j++) rms_quant(c.v[j], X.x[j], m.norm, m.c.d, 1e-6f, m.c.bits == 8);
    int a, b; split(m.head.panels, t, nt, a, b);
    matvec(m.head, t, n, c.v + j0, nullptr, a, b, logits + j0);
    MARK(9)
    if (!all_logits) for (int j = j0; j < T; j++) topk(t, j);
    MARK(10)
}

void Engine::forward(int t, uint32_t& e) {
    const int n = n_act;
#ifdef DORA_PROF
    if (!prof_[t].last) prof_[t].last = mach_absolute_time();
#endif
    MARK(0)
    bool any = false;
    for (int k = 0; k < n; k++) { act[k]->ctx[t].par = 0; any |= act[k]->draft; }
    if (any) {
        for (int k = 0; k < n; k++) if (act[k]->draft) act[k]->draft1(t);
        bar.wait(t, e);
        for (int k = 0; k < n; k++) if (act[k]->draft) act[k]->draft2(t);
        bar.wait(t, e);
        for (int k = 0; k < n; k++) if (act[k]->draft) act[k]->draft3(t);
        if (n == 1) { bar.gather(t, e); if (t == 0) act[0]->draft_pick(0); bar.go(t, e); }
        else {
            bar.wait(t, e);
            for (int k = t; k < n; k += nt) if (act[k]->draft) act[k]->draft_pick(t);
            bar.wait(t, e);
        }
        MARK(11)
    }
    for (int k = 0; k < n; k++) { Lane& l = *act[k]; for (int j = l.draft ? 1 : 0; j < l.T; j++) l.embed(l.tok[j], l.ctx[t].x[j]); }
    MARK(1)
    for (int i = 0; i < (int)m.layers.size(); i++) {
        const Layer& l = m.layers[i];
        for (int k = 0; k < n; k++) if (l.mamba) act[k]->mamba(t, i); else act[k]->mla(t, i);
        meet(t, e, l.mamba ? m.c.H * m.c.P : 0);
        MARK(11)
        for (int k = 0; k < n; k++) act[k]->mlp(t, l.n2, l.gate, l.up, l.down[t]);
        meet(t, e, 0);
        MARK(11)
    }
    for (int k = 0; k < n; k++) act[k]->head(t);
#ifdef DORA_PROF
    if (t == 0) prof_passes++;
#endif
}

void Lane::commit(int n) {  // keep the state after the first n tokens of the pass
    s->folded = T == 2 && (s->pos + 1) % FOLD == 0 ? s->pos + 1 : -1;
    s->sel = n - 1;
    s->pos += n; keep = n;
    for (int i = 0; i < n; i++) s->recent.push_back(tok[i]);
    if (s->recent.size() > 64) s->recent.erase(s->recent.begin(), s->recent.end() - 64);
    memcpy(s->hidden, ctx[0].x[n - 1], m.c.d * 4);
}

void Lane::begin(Job* j) {
    job = j; s = j->s; prompt = j->prompt; n_prompt = j->n_prompt; max_new = j->max_new; out = j->out; eos = j->eos;
    ban.assign(j->ban, j->ban + j->n_ban); p = j->p; spec = j->spec; all_logits = j->all_logits;
    hit_eos = false; n_out = fed = keep = 0; first = true;
    if (n_prompt > 0) s->recent.clear();  // the repetition penalty looks at this turn only
}

void Lane::step(int t) {
    stop = false;
    // 1. finish the previous pass
    if (!first && draft) {
        s->steps++; s->drafts++;
        merge(0);
        float pr[128], mass, pd = 0;
        const int n = nucleus(pr, mass);
        int at = -1;
        for (int i = 0; i < n; i++) if (s->cand[i].id == tok[1]) { at = i; pd = pr[i] / mass; }
        if (at >= 0 && (n == 1 || uniform() < pd)) {  // accepted with the model's own probability of the draft
            s->accepted++;
            if (tok[1] == eos) { commit(1); hit_eos = true; stop = true; }
            else { commit(2); out[n_out++] = tok[1]; merge(1); }
        } else {
            s->forced = draw(pr, n, mass, at);
            commit(1);
        }
    } else if (!first) {
        s->steps++;
        if (all_logits) for (int i = 0; i < T; i++) memcpy(all_logits + (size_t)(fed - T + i) * m.c.V, logits[i], m.c.V * 4);
        else if (want[T - 1]) merge(T - 1);
        commit(T);
    } else keep = 0;
    first = false;
    // 2. choose the tokens of the next one
    draft = false; T = 1;
    if (stop) {}
    else if (fed < n_prompt) {
        T = std::min({MT, n_prompt - fed, s->cap - s->pos});
        for (int i = 0; i < T; i++) { tok[i] = prompt[fed + i]; want[i] = all_logits || fed + i == n_prompt - 1; }
        if (T <= 0) { T = 1; stop = true; }
        fed += T;
        s->forced = -1;
    } else if (n_out >= max_new || s->pos >= s->cap || (s->cand.empty() && s->forced < 0)) stop = true;
    else {
        if (s->forced >= 0) { tok[0] = s->forced; s->forced = -1; }
        else { float pr[128], mass; const int n = nucleus(pr, mass); tok[0] = n == 1 ? s->cand[0].id : draw(pr, n, mass, -1); }
        if (tok[0] == eos) { hit_eos = true; stop = true; }
        else {
            out[n_out++] = tok[0];
            want[0] = want[1] = true;
            if (spec && n_out < max_new && s->pos + 2 <= s->cap) { draft = true; T = 2; }
        }
    }
    if (!stop) {
        guess = s->kth - 1.5f;
        for (int i = 0; i < T; i++) if (want[i] && (i == 0 || !draft)) penalties(t, i);
    }
    if (stop) {  // hand the result over
        Job* j = job;
        job = nullptr;
        std::lock_guard<std::mutex> lk(j->mu);
        j->n_out = n_out; j->hit_eos = hit_eos; j->done = true;
        j->cv.notify_one();
    }
}

void Engine::schedule() {  // thread 0, between two passes: waiting jobs take the free lanes
    Engine& h = *hub;
    int n = 0;
    for (Lane* l : lanes) n += l->job != nullptr;
    if (n < n_act) h.active -= n_act - n;
    n_act = 0;
    for (Lane* l : lanes) {
        // no more than its share: another engine may be idle
        while (!l->job && h.queued.load(std::memory_order_acquire) > 0 && (h.workers == 1 || n * h.workers < h.active + h.queued)) {
            Job* j;
            {
                std::lock_guard<std::mutex> lk(h.mu);
                if (h.queue.empty()) break;
                j = h.queue.front(); h.queue.pop_front(); h.queued--; h.active++;
            }
            l->begin(j);
            l->step(0);
            if (l->job) n++; else h.active--;
        }
        if (l->job) act[n_act++] = l;
    }
    stop = !n_act;
}

void Engine::loop(int t, uint32_t& e) {
    for (bool first = true;; first = false) {
        if (!first) {
            if (n_act > 1) {  // several lanes: every thread looks after some
                bar.wait(t, e);
                for (int k = t; k < n_act; k += nt) act[k]->step(t);
                bar.gather(t, e);
            } else {
                bar.gather(t, e);
                if (t == 0) act[0]->step(0);
            }
        }
        if (t == 0) schedule();
        bar.go(t, e);
        if (stop) { bar.wait(t, e); return; }  // nobody leaves before everybody has read `stop`
        forward(t, e);
    }
}

namespace {
void worker_qos() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

void start_threads(Engine* E) {
    for (int t = 1; t < E->nt; t++) E->th.emplace_back([E, t] {
        worker_qos();
        uint64_t seen = 0; uint32_t e = 0;
        for (;;) {
            // a reply is generated in several calls: look for the next one for a moment before going to sleep
            bool next = false;
            for (int i = 0; i < 200000 && !next; i++) next = E->job.load(std::memory_order_acquire) != seen;
            if (!next) {
                std::unique_lock<std::mutex> lk(E->mu);
                E->cv.wait(lk, [&] { return E->quit || E->job.load() != seen; });
                if (E->quit) return;
            }
            seen = E->job.load(std::memory_order_acquire);
            E->loop(t, e);
        }
    });
}

}  // namespace

extern "C" {

Engine* dora_load(const char* path, int threads, int bits) try {
    Checkpoint ck(path);
    struct stat st;
    if (stat(path, &st)) throw std::runtime_error("cannot read the checkpoint");
    Loader r(ck, bits == 32 ? 32 : 8, std::max(1, std::min(threads, 16)), (size_t)st.st_size * (bits == 32 ? 2 : 1) + (1 << 20));
    r.lean = bits == 4;
    Engine* E = new (aligned<Engine>(1)) Engine;
    Cfg& c = E->m.c;
    E->nt = std::max(1, std::min(threads, 16));
    E->bar.n = E->nt;
    auto cut = [&](int n, int unit) {  // where the threads' shares of n things begin, in columns
        std::vector<int> v;
        for (int t = 0; t <= E->nt; t++) v.push_back((int)((long)n * t / E->nt) * unit);
        return v;
    };
    auto n = [&](const char* k) { return (int)ck.num(k); };
    const std::string pat = ck.str("layer_pattern");
    c.V = n("vocab_size"); c.d = n("hidden_size"); c.L = (int)pat.size(); c.I = n("intermediate_size");
    c.P = n("mamba_head_dim"); c.H = n("expand") * c.d / c.P; c.N = n("d_state"); c.na = (int)(c.N * ck.num("rope_fraction")) / 2;
    c.mh = n("num_heads"); c.Dn = n("qk_nope_dim"); c.Dr = n("qk_rope_dim"); c.Dv = n("v_head_dim"); c.Dc = n("kv_latent_dim");
    c.bits = r.bits; c.theta = (float)ck.num("rope_theta"); c.A_floor = (float)ck.num("A_floor");
    // sizes the fixed buffers and kernels support
    const int nr = 2 * c.N + 3 * c.H + c.na;
    if (c.d > 512 || (c.Dn + c.Dr) % 32 || nr > 256 || c.na > 32 || c.Dc + c.Dr > 256 || c.d % 32 || c.I > WMAX || c.I % 32 || c.H * c.P > 1024 || c.P % 32 || c.N != 64 || c.na % 4 || c.Dn % 16 || c.Dn > 64 ||
        c.Dc != 128 || c.mh > 8 || c.Dr > 64 || c.Dv % 32 || c.mh * c.Dv > 1024 || c.V % 32 || c.V < DRAFT_VOCAB || !ck.num("mtp"))
        throw std::runtime_error("model shape not supported by the engine");
    const int di = c.H * c.P;
    E->m.head = r.mat("embed_tokens.weight", c.V, c.d, 0);
    E->m.norm = r.vec("norm.weight", c.d);
    auto& q = E->m.mtp;
    q.nh = r.vec("mtp.norm_h.weight", c.d); q.ne = r.vec("mtp.norm_e.weight", c.d); q.n2 = r.vec("mtp.mlp_norm.weight", c.d);
    q.norm = r.vec("mtp.norm.weight", c.d); const bool dfour = lean_layer(c.L, c.L);
    q.proj = r.mat("mtp.proj.weight", c.d, 2 * c.d, 1, dfour);
    q.gate = r.mat("mtp.mlp.gate_proj.weight", c.I, c.d, 1, dfour); q.up = r.mat("mtp.mlp.up_proj.weight", c.I, c.d, 1, dfour);
    q.down = r.slices("mtp.mlp.down_proj.weight", c.d, c.I, cut(c.I / R, R), dfour);
    for (int i = 0; i < c.L; i++) {
        const std::string p = "layers." + std::to_string(i) + ".", x = p + "mixer.";
        Layer l; l.mamba = pat[i] == 'M';
        l.n1 = r.vec(p + "mixer_norm.weight", c.d); l.n2 = r.vec(p + "mlp_norm.weight", c.d);
        if (l.mamba) {
            Mamba& w = l.m;
            auto in = ck.get(x + "in_proj.weight", (size_t)(2 * di + nr) * c.d);
            w.z = r.pack(in.data(), di, c.d, 1); w.x = r.pack(in.data() + (size_t)di * c.d, di, c.d, 1);
            w.rest = r.pack(in.data() + (size_t)2 * di * c.d, nr, c.d, 0);
            w.out = r.slices(x + "out_proj.weight", c.d, di, cut(di / R, R));
            w.dt_bias = r.vec(x + "dt_bias", c.H); w.D = r.vec(x + "D", c.H); w.onorm = r.vec(x + "out_norm.weight", di);
            w.Bw = r.vec(x + "B_norm.weight", c.N); w.Cw = r.vec(x + "C_norm.weight", c.N);
            w.Bb = r.vec(x + "B_bias", c.H * c.N); w.Cb = r.vec(x + "C_bias", c.H * c.N);
        } else {
            Mla& w = l.a;
            w.q = r.mat(x + "q_proj.weight", c.mh * (c.Dn + c.Dr), c.d, (c.Dn + c.Dr) / R); w.kv = r.mat(x + "kv_down.weight", c.Dc + c.Dr, c.d, 0);
            w.knorm = r.vec(x + "kv_norm.weight", c.Dc);
            // kv_up absorbed into query and output: per head, q -> latent space and latent -> value
            auto up = ck.get(x + "kv_up.weight", (size_t)c.mh * (c.Dn + c.Dv) * c.Dc);
            std::vector<float> k((size_t)c.mh * c.Dc * c.Dn), v((size_t)c.mh * c.Dv * c.Dc);
            for (int h = 0; h < c.mh; h++) {
                const float* u = up.data() + (size_t)h * (c.Dn + c.Dv) * c.Dc;
                for (int a = 0; a < c.Dn; a++) for (int b = 0; b < c.Dc; b++) k[((size_t)h * c.Dc + b) * c.Dn + a] = u[(size_t)a * c.Dc + b];
                memcpy(v.data() + (size_t)h * c.Dv * c.Dc, u + (size_t)c.Dn * c.Dc, (size_t)c.Dv * c.Dc * 4);
            }
            w.kup = r.pack(k.data(), c.mh * c.Dc, c.Dn, c.Dc / R); w.vup = r.pack(v.data(), c.mh * c.Dv, c.Dc, c.Dv / R);
            w.o = r.slices(x + "o_proj.weight", c.d, c.mh * c.Dv, cut(c.mh, c.Dv));
        }
        const bool four = lean_layer(i, c.L);
        l.gate = r.mat(p + "mlp.gate_proj.weight", c.I, c.d, 1, four); l.up = r.mat(p + "mlp.up_proj.weight", c.I, c.d, 1, four);
        l.down = r.slices(p + "mlp.down_proj.weight", c.d, c.I, cut(c.I / R, R), four);
        E->m.layers.push_back(l);
    }
    E->rope = aligned<float>((size_t)4096 * c.Dr);
    for (int i = 0; i < c.Dr / 2; i++) {
        const double f = pow(c.theta, -2.0 * i / c.Dr);
        for (int pos = 0; pos < 4096; pos++) { E->rope[(size_t)pos * c.Dr + i] = (float)cos(pos * f); E->rope[(size_t)pos * c.Dr + c.Dr / 2 + i] = (float)sin(pos * f); }
    }
    E->scr = aligned<Scratch>(E->nt);
    for (int t = 0; t < E->nt; t++) E->scr[t].seen = aligned<uint64_t>(c.V / 64 + 1);
    E->lanes.push_back(new (aligned<Lane>(1)) Lane(E->m, E->nt, E->rope, E->scr));
    start_threads(E);
    return E;
} catch (const std::exception& e) {
    fprintf(stderr, "dora: %s\n", e.what());
    return nullptr;
}
static Engine* dora_share(const Engine* o) {
    Engine* E = new (aligned<Engine>(1)) Engine;
    E->m = o->m; E->nt = E->bar.n = o->nt; E->rope = o->rope;
    E->scr = aligned<Scratch>(E->nt);
    for (int t = 0; t < E->nt; t++) E->scr[t].seen = aligned<uint64_t>(E->m.c.V / 64 + 1);
    E->lanes.push_back(new (aligned<Lane>(1)) Lane(E->m, E->nt, E->rope, E->scr));
    start_threads(E);
    return E;
}
void dora_unload(Engine* E) {  // the weights are kept until the process ends
    { std::lock_guard<std::mutex> lk(E->mu); E->quit = true; }
    E->cv.notify_all(); E->cv0.notify_all();
    if (E->server.joinable()) E->server.join();
    for (Engine* w : E->team) { w->server.join(); { std::lock_guard<std::mutex> lk(w->mu); w->quit = true; } w->cv.notify_all(); for (auto& t : w->th) t.join(); }
    E->team.clear();
    for (auto& t : E->th) t.join();
    E->th.clear();
}
static void serve(Engine* E, int lanes) {
    while ((int)E->lanes.size() < lanes) E->lanes.push_back(new (aligned<Lane>(1)) Lane(E->m, E->nt, E->rope, E->scr));
    E->server = std::thread([E] {
        worker_qos();
        Engine& h = *E->hub;
        for (;;) {
            for (int i = 0; i < 200000 && !h.queued.load(std::memory_order_acquire); i++) {}
            {
                std::unique_lock<std::mutex> lk(h.mu);
                h.cv0.wait(lk, [&] { return h.quit || h.queued.load() > 0; });
                if (h.quit) return;
            }
            E->run();
        }
    });
}
void dora_batch(Engine* E, int workers, int lanes) {
    if (E->server.joinable()) return;
    lanes = std::max(1, std::min(lanes, MAX_LANES));
    E->workers = std::max(1, workers);
    for (int i = 1; i < E->workers; i++) { Engine* w = dora_share(E); w->hub = E; E->team.push_back(w); }
    serve(E, lanes);
    for (Engine* w : E->team) serve(w, lanes);
}
static size_t kv_len(const Cfg& c, int tokens) { return (size_t)((tokens + KVB - 1) / KVB) * KVB * (c.Dc + c.Dr); }
void dora_copy(Engine* E, Session* d, const Session* s) {  // same cap
    const Cfg& c = E->m.c;
    const size_t di = (size_t)c.H * c.P, own = (size_t)2 * KVB * (c.Dc + c.Dr) * sizeof(Half);
    for (int i = 0; i < c.L; i++) {
        if (E->m.layers[i].mamba) {
            memcpy(d->h[i], s->h[i], di * c.N * 4); memcpy(d->px[i], s->px[i], di * PEND * 4);
            for (int t = 0; t < E->nt; t++) { int h0, n; E->lanes[0]->mheads(t, h0, n); memcpy((void*)d->mh[i][t], s->mh[i][t], n * sizeof(MHead)); }
        } else {
            memcpy(d->kv[i], s->kv[i], kv_len(c, s->pos + 1) * sizeof(Half));
            for (int t = 1; t < E->nt; t++) memcpy(d->kvp[i][t], s->kvp[i][t], own);
        }
    }
    d->pos = s->pos; d->sel = s->sel; d->folded = s->folded; d->recent = s->recent; d->cand = s->cand; d->forced = s->forced; d->kth = s->kth;
    memcpy(d->hidden, s->hidden, sizeof s->hidden);
}
Session* dora_new(Engine* E, int cap, uint64_t seed) {
    const Cfg& c = E->m.c;
    Session* s = new Session;
    s->cap = std::min(cap, 4096); s->rng = seed;
    s->h.resize(c.L); s->px.resize(c.L); s->mh.resize(c.L); s->kv.resize(c.L); s->kvp.resize(c.L);
    s->kv_bytes = kv_len(c, s->cap) * sizeof(Half);
    for (int i = 0; i < c.L; i++) {
        if (E->m.layers[i].mamba) {
            s->h[i] = aligned<float>((size_t)c.H * c.P * c.N); s->px[i] = aligned<float>((size_t)c.H * c.P * PEND);
            for (int t = 0; t < E->nt; t++) {
                int h0, n; E->lanes[0]->mheads(t, h0, n);
                MHead* p = aligned<MHead>(n);
                for (int k = 0; k < n; k++) p[k].beta[0] = p[k].beta[1] = 1;
                s->mh[i].push_back(p);
            }
        } else {  // zero pages on demand: a short conversation uses little memory
            s->kv[i] = (Half*)pages(s->kv_bytes);
            for (int t = 0; t < E->nt; t++) s->kvp[i].push_back(t ? aligned<Half>((size_t)2 * KVB * (c.Dc + c.Dr)) : nullptr);
        }
    }
    return s;
}
void dora_free(Session* s) {
    for (auto* p : s->h) free(p);
    for (auto* p : s->px) free(p);
    for (auto& v : s->mh) for (auto* p : v) free(p);
    for (auto& v : s->kvp) for (auto* p : v) free(p);
    for (auto* p : s->kv) if (p) munmap(p, s->kv_bytes);
    delete s;
}
int dora_pos(Session* s) { return s->pos; }
size_t dora_session_bytes(Engine* E, Session* s) {  // memory in use: the filled part of the latent cache, the SSM states
    const Cfg& c = E->m.c;
    size_t heads = 0, n = 0;
    for (int t = 0; t < E->nt; t++) { int h0, k; E->lanes[0]->mheads(t, h0, k); heads += k; }
    for (auto& l : E->m.layers) n += l.mamba ? (size_t)c.H * c.P * (c.N + PEND) * 4 + heads * sizeof(MHead) :
                                               (kv_len(c, s->pos) + (size_t)(E->nt - 1) * 2 * KVB * (c.Dc + c.Dr)) * sizeof(Half);
    return n;
}
void dora_stats(Session* s, long* o) { o[0] = s->steps; o[1] = s->drafts; o[2] = s->accepted; }

int dora_generate(Engine* E, Session* s, const int* prompt, int n_prompt, int max_new, int* out, int eos,
                  const int* ban, int n_ban, float temperature, float top_p, int top_k, float rep, int spec, int* eos_hit,
                  float* all_logits) {
    Job j{s, prompt, n_prompt, max_new, out, eos, ban, n_ban, {temperature, top_p, rep, top_k}, spec != 0, all_logits};
    auto push = [&] { std::lock_guard<std::mutex> lk(E->mu); E->queue.push_back(&j); E->queued++; };
    if (E->server.joinable()) {
        push();
        E->cv0.notify_one();
        std::unique_lock<std::mutex> lk(j.mu);
        j.cv.wait(lk, [&] { return j.done; });
    } else {
        std::lock_guard<std::mutex> g(E->run_mu);
#ifdef __APPLE__
        qos_class_t old = QOS_CLASS_DEFAULT; int rel = 0;
        pthread_get_qos_class_np(pthread_self(), &old, &rel);
        worker_qos();
#endif
        push();
        E->run();
#ifdef __APPLE__
        if (old != QOS_CLASS_UNSPECIFIED) pthread_set_qos_class_self_np(old, rel);
#endif
    }
    if (eos_hit) *eos_hit = j.hit_eos;
    return j.n_out;
}
}

#ifdef DORA_PROF
extern "C" void dora_prof() {
    static const char* name[] = {"between", "draft", "mamba in", "ssm", "mamba out", "mla in", "attention", "mla out", "mlp", "head", "topk", "wait", "-"};
    mach_timebase_info_data_t tb; mach_timebase_info(&tb);
    for (int t = 0; t < 16; t++) {
        int64_t tot = 0;
        for (int i = 0; i < 13; i++) tot += prof_[t].sec[i];
        if (!tot || !prof_passes) continue;
        printf("thread %d, us per pass:", t);
        for (int i = 0; i < 13; i++) printf(" %s %.1f |", name[i], prof_[t].sec[i] * 1e-3 * tb.numer / tb.denom / prof_passes);
        printf(" total %.1f\n", tot * 1e-3 * tb.numer / tb.denom / prof_passes);
        prof_[t] = Prof();
    }
    prof_passes = 0; fflush(stdout);
}
#endif
