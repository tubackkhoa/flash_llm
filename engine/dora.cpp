// Dora engine: token-by-token inference of MiniMind-Flash (Mamba-3 + MLA hybrid) on CPU cores,
// from scratch. Apple silicon uses NEON/SDOT; Ubuntu x86_64 uses AVX2/FMA/F16C.
//
//   * every matrix is int8 (one scale per output row), packed in panels of 32 rows x 4 columns
//     for the SDOT instruction; the input vector is quantized to int8 on the fly;
//   * rows are split statically over the threads, so each core streams the same slice of the weights
//     for every token and the whole model stays in the L2 caches;
//   * threads walk through the layers in lock step (spin barriers, no task queue), a handful of
//     sync points per layer; the per-layer glue (norms, silu, SSM update) is fused into the matmul loops;
//   * a pass over the weights is limited by memory, not arithmetic, so it takes two tokens at once: the
//     MTP head drafts the token after next, the pass checks it (speculative decoding, same distribution);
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
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "checkpoint.h"
#include "dora.h"
#include "half_convert.h"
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
constexpr int DRAFT_VOCAB = 3072;  // drafts come from the first ids: the tokenizer numbers its merges by frequency (93% of the text)

template <class T> T* aligned(size_t n) {
    void* p = nullptr;
    size_t bytes = (n * sizeof(T) + 16383) & ~size_t(16383);
    if (posix_memalign(&p, 16384, bytes)) abort();
    memset(p, 0, bytes);
    return (T*)p;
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
struct Mat {
    int rows = 0, cols = 0, panels = 0, bits = 8;
    int8_t* w8 = nullptr;   // panels x (cols / 4) x R x 4
    float* w32 = nullptr;   // panels x cols x R (reference mode)
    float* scale = nullptr;
#if defined(__AVX2__)
    int32_t* rsum = nullptr;  // int8 row sums, for unsigned-activation dot products
#endif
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
    alignas(LINE) int8_t q[1024];
    alignas(LINE) float f[1024];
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
inline void matvec(const Mat& m, int T, const QVec* x, const float* mul, int p0, int p1, float* const* y) {
    const int8_t* q[MT]; float xs[MT]; float* o[MT];
    for (int t = 0; t < T; t++) { q[t] = x[t].q; xs[t] = x[t].s * (mul ? mul[t] : 1.0f); }
    for (int p = p0; p < p1; p++) {
        for (int t = 0; t < T; t++) o[t] = y[t] + p * R;
        if (m.bits == 8) {
            const int8_t* w = m.w8 + (size_t)p * R * m.cols;
#if defined(__AVX2__)
            if (T == 2) panel_i8<2>(w, q, m.cols, m.scale + p * R, m.rsum + p * R, xs, o);
            else panel_i8<1>(w, q, m.cols, m.scale + p * R, m.rsum + p * R, xs, o);
#else
            if (T == 2) panel_i8<2>(w, q, m.cols, m.scale + p * R, xs, o);
            else panel_i8<1>(w, q, m.cols, m.scale + p * R, xs, o);
#endif
        } else for (int t = 0; t < T; t++) {
            panel_f32(m.w32 + (size_t)p * R * m.cols, x[t].f, m.cols, o[t]);
            for (int i = 0; i < R; i++) o[t][i] *= xs[t];
        }
    }
}

// ---------------------------------------------------------------- threads
struct Barrier {  // every thread raises its own flag and waits for all the others: one line transfer deep
    struct alignas(LINE) Flag { std::atomic<uint32_t> v{0}; };
    Flag f[16];
    int n = 1;
    inline void wait(int t, uint32_t& epoch) {
        if (n == 1) return;
        uint32_t e = ++epoch;
        f[t].v.store(e, std::memory_order_release);
        for (int i = 0; i < n; i++) {
            if (i == t) continue;
            int spins = 0;
            while ((int32_t)(f[i].v.load(std::memory_order_acquire) - e) < 0)
                if (++spins > 20000) { sched_yield(); spins = 0; }
        }
    }
};
inline void split(int n, int t, int nt, int& a, int& b) { a = (int)((long)n * t / nt); b = (int)((long)n * (t + 1) / nt); }

// ---------------------------------------------------------------- model
struct Mamba { Mat z, x, rest, out; float *dt_bias, *Bw, *Cw, *Bb, *Cb, *D, *onorm; };
struct Mla { Mat q, kv, kup, vup, o; float* knorm; };  // kup: per head (Dc x Dn); vup: per head (Dv x Dc)
struct Layer { bool mamba; Mamba m; Mla a; float *n1, *n2; Mat gate, up, down; };
struct Cfg { int V, d, L, I, H, P, N, na, mh, Dn, Dr, Dv, Dc, bits; float theta, A_floor; };

struct Model {
    Cfg c;
    std::vector<Layer> layers;
    float* norm;
    Mat head;
    struct { float *nh, *ne, *n2, *norm; Mat proj, gate, up, down; } mtp;  // drafts
};

struct Loader {
    const Checkpoint& ck;
    int bits;
    float* vec(const std::string& name, int n) {
        auto t = ck.get(name, n);
        float* p = aligned<float>(n + 64);
        memcpy(p, t.data(), n * 4);
        return p;
    }
    Mat mat(const std::string& name, int rows, int cols) { return pack(ck.get(name, (size_t)rows * cols).data(), rows, cols); }
    Mat pack(const float* t, int rows, int cols) {
        Mat m; m.rows = rows; m.cols = cols; m.panels = (rows + R - 1) / R; m.bits = bits;
        m.scale = aligned<float>(m.panels * R);
        if (bits == 8) {
            m.w8 = aligned<int8_t>((size_t)m.panels * R * cols);
#if defined(__AVX2__)
            m.rsum = aligned<int32_t>(m.panels * R);
#endif
        }
        else m.w32 = aligned<float>((size_t)m.panels * R * cols);
        for (int r = 0; r < rows; r++, t += cols) {
            float mx = 1e-9f;
            for (int c = 0; c < cols; c++) mx = std::max(mx, fabsf(t[c]));
            m.scale[r] = bits == 8 ? mx / 127 : 1;
            const size_t base = (size_t)(r / R) * R * cols;
#if defined(__AVX2__)
            int32_t row_sum = 0;
#endif
            for (int c = 0; c < cols; c++) {
                if (bits == 8) {
                    const int8_t q = (int8_t)lrintf(t[c] / m.scale[r]);
                    m.w8[base + (size_t)(c / 4) * R * 4 + (r % R) * 4 + c % 4] = q;
#if defined(__AVX2__)
                    row_sum += q;
#endif
                }
                else m.w32[base + (size_t)c * R + r % R] = t[c];
            }
#if defined(__AVX2__)
            if (bits == 8) m.rsum[r] = row_sum;
#endif
        }
        return m;
    }
};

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

struct Session {
    int pos = 0, cap;
    size_t kv_bytes = 0;
    int hc = 0, kc = 0;                    // which copy of the state is current
    std::vector<float*> h[2], xp[2];       // per Mamba layer: SSM state, previous input
    std::vector<float*> k[3], ang[3];      // previous rotated B, accumulated angle
    std::vector<Half*> kv;                 // latent cache: blocks x (Dc + Dr) x KVB
    std::vector<int> recent;               // last 64 tokens (repetition penalty)
    std::vector<Cand> cand;                // candidates for the next token, best first
    float kth = -INFINITY;                 // score of the last K-th candidate: first guess of the next threshold
    int forced = -1;                       // next token, if already drawn (after a rejected draft)
    float hidden[1024];                    // last hidden state (input of the MTP draft)
    uint64_t rng = 1;
    long steps = 0, drafts = 0, accepted = 0;
};

struct Engine {
    Model m;
    int nt;
    Barrier bar;
    std::vector<std::thread> th;
    std::mutex mu, run_mu;
    std::condition_variable cv;
    uint64_t job = 0;
    bool quit = false;
    // shared scratch of the current pass, one row per token
    alignas(LINE) float x[MT][1024];
    alignas(LINE) float z[MT][1024];
    alignas(LINE) float xi[MT][1024];
    alignas(LINE) float rest[MT][256];
    alignas(LINE) float y[MT][1088];
    alignas(LINE) float aq[MT][1024];
    alignas(LINE) float akv[MT][256];
    struct alignas(LINE) Part { float sum[MT], mx[MT]; int n[MT]; Cand best; Cand c[MT][256]; } part[16];
    float* logits[MT];
    float* dlogits;
    // job
    Session* s = nullptr;
    const int* prompt; int n_prompt;
    int* out; int max_new, eos, n_out; bool hit_eos, spec;
    Params p; std::vector<int> ban;
    float* all_logits = nullptr;  // tests: logits after every prompt token
    // pass
    int T, tok[MT]; bool want[MT], draft, stop;
    float guess;
    float rc[MT][64], rs[MT][64];
    std::vector<int> pen[MT];
    double freq[64];

    void forward(int t, uint32_t& e);
    void drafting(int t, uint32_t& e, QVec* v);
    void mamba(int t, uint32_t& e, int li, QVec* v, int T);
    void mla(int t, uint32_t& e, int li, QVec* v, int T);
    void mlp(int t, uint32_t& e, const float* n2, const Mat& gate, const Mat& up, const Mat& down, QVec* v, int T);
    void topk(int t, int i);
    int scan(const float* lg, int a, int b, float guess, Cand* c) const;
    int K() const { return p.temperature <= 0 ? 1 : p.top_k > 0 ? std::min(p.top_k, 100) : 100; }
    void merge(int i);
    int nucleus(float* pr, float& mass) const;
    float uniform();
    int draw(const float* pr, int n, float mass, int skip);
    void embed(int token, float* o) const;
    void penalties(int i);
    void loop(int t, uint32_t& e);
    void commit(int n);
};

namespace {
inline void rms_quant(QVec& v, const float* x, const float* w, int n, float eps, bool i8) {
    alignas(LINE) float u[1024 + 16];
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

// x[rows of this thread] += mul W v
inline void add_out(Engine& E, const Mat& w, int T, const QVec* v, const float* mul, int t) {
    int a, b; split(w.panels, t, E.nt, a, b);
    alignas(LINE) float o[MT][1024];
    float* op[MT] = {o[0], o[1]};
    matvec(w, T, v, mul, a, b, op);
    for (int k = 0; k < T; k++)
        for (int i = a * R; i < b * R; i += 4) vst1q_f32(E.x[k] + i, vaddq_f32(vld1q_f32(E.x[k] + i), vld1q_f32(o[k] + i)));
}

}  // namespace

void Engine::mlp(int t, uint32_t& e, const float* n2, const Mat& gate, const Mat& up, const Mat& down, QVec* v, int T) {
    const bool i8 = m.c.bits == 8;
    alignas(LINE) float g[MT][1024], u[MT][1024];
    float *gp[MT] = {g[0], g[1]}, *upp[MT] = {u[0], u[1]};
    for (int k = 0; k < T; k++) rms_quant(v[k], x[k], n2, m.c.d, 1e-6f, i8);
    int a, b; split(gate.panels, t, nt, a, b);
    matvec(gate, T, v, nullptr, a, b, gp);
    matvec(up, T, v, nullptr, a, b, upp);
    for (int k = 0; k < T; k++) {
        float32x4_t mx = vdupq_n_f32(0);
        for (int i = a * R; i < b * R; i += 4) {
            float32x4_t r = vmulq_f32(vsilu(vld1q_f32(g[k] + i)), vld1q_f32(u[k] + i));
            mx = vmaxq_f32(mx, vabsq_f32(r));
            vst1q_f32(y[k] + i, r);
        }
        part[t].mx[k] = vmaxvq_f32(mx);
    }
    bar.wait(t, e);
    for (int k = 0; k < T; k++) {
        float mm = 0;
        for (int i = 0; i < nt; i++) mm = std::max(mm, part[i].mx[k]);
        quantize(v[k], y[k], m.c.I, mm, i8);
    }
    add_out(*this, down, T, v, nullptr, t);
    bar.wait(t, e);
}

void Engine::mamba(int t, uint32_t& e, int li, QVec* v, int T) {
    const Layer& l = m.layers[li];
    const Mamba& w = l.m;
    const int H = m.c.H, P = m.c.P, N = m.c.N, na = m.c.na, di = H * P;
    const bool i8 = m.c.bits == 8;
    for (int k = 0; k < T; k++) rms_quant(v[k], x[k], l.n1, m.c.d, 1e-6f, i8);
    float *zp[MT] = {z[0], z[1]}, *xip[MT] = {xi[0], xi[1]}, *rp[MT] = {rest[0], rest[1]};
    int pa, pb; split(w.z.panels, t, nt, pa, pb);
    matvec(w.z, T, v, nullptr, pa, pb, zp);
    matvec(w.x, T, v, nullptr, pa, pb, xip);
    int ra, rb; split(w.rest.panels, t, nt, ra, rb);
    matvec(w.rest, T, v, nullptr, ra, rb, rp);
    bar.wait(t, e);

    const int r0 = pa * R, r1 = pb * R;
    alignas(16) float bn[MT][64], cn[MT][64], tth[MT][32];
    for (int j = 0; j < T; j++) {
        const float *Bp = rest[j], *Cp = Bp + N, *pth = Cp + N + 3 * H;
        float sb = 0, sc = 0;
        for (int n = 0; n < N; n++) { sb += Bp[n] * Bp[n]; sc += Cp[n] * Cp[n]; }
        sb = 1 / sqrtf(sb / N + 1e-5f); sc = 1 / sqrtf(sc / N + 1e-5f);
        for (int n = 0; n < N; n++) { bn[j][n] = Bp[n] * sb * w.Bw[n]; cn[j][n] = Cp[n] * sc * w.Cw[n]; }
        for (int n = 0; n < na; n += 4) vst1q_f32(tth[j] + n, vmulq_n_f32(vtanh_(vld1q_f32(pth + n)), (float)M_PI));
    }
    // one token: the state is updated in place; two: after token 1 in place, after token 2 in the other copy
    float *hs = s->h[s->hc][li], *hd = T == 2 ? s->h[s->hc ^ 1][li] : nullptr;
    float *xp = s->xp[s->hc][li], *xd = T == 2 ? s->xp[s->hc ^ 1][li] : nullptr;
    for (int hh = r0 / P; hh * P < r1; hh++) {
        const int a = std::max(r0, hh * P), b = std::min(r1, (hh + 1) * P);
        alignas(16) float k[MT][64], q[MT][64], an[32], cs[32], sn[32];
        float al[MT], cb[MT], cg[MT];
        const float D = w.D[hh], *kp = s->k[s->kc][li] + hh * N;
        memcpy(an, s->ang[s->kc][li] + hh * na, na * 4);
        for (int j = 0; j < T; j++) {
            const float *pdt = rest[j] + 2 * N, *pA = pdt + H, *pl = pA + H;
            float u = pdt[hh] + w.dt_bias[hh];
            float dt = std::max(u, 0.0f) + log1pf(expf(-fabsf(u)));
            float A = std::min(-(std::max(pA[hh], 0.0f) + 1 / (1 - std::min(pA[hh], 0.0f))), -m.c.A_floor);
            float lam = 1 / (1 + expf(-pl[hh]));
            al[j] = expf(dt * A); cb[j] = al[j] * dt * (1 - lam); cg[j] = lam * dt;
            for (int n = 0; n < na; n += 4) {
                float32x4_t ang = vfmaq_n_f32(vld1q_f32(an + n), vld1q_f32(tth[j] + n), dt);
                ang = vfmsq_n_f32(ang, vrndmq_f32(vmulq_n_f32(ang, (float)(0.5 / M_PI))), (float)(2 * M_PI));
                float32x4_t sv, cv_; vsincos(ang, sv, cv_);
                vst1q_f32(an + n, ang); vst1q_f32(sn + n, sv); vst1q_f32(cs + n, cv_);
            }
            for (int n = 0; n < N; n++) { k[j][n] = bn[j][n] + w.Bb[hh * N + n]; q[j][n] = cn[j][n] + w.Cb[hh * N + n]; }
            for (int n = 0; n < na; n += 4) {
                float32x4_t c = vld1q_f32(cs + n), si = vld1q_f32(sn + n);
                for (float* vec : {k[j], q[j]}) {
                    float32x4x2_t i = vld2q_f32(vec + 2 * n), o;
                    o.val[0] = vfmsq_f32(vmulq_f32(i.val[0], c), i.val[1], si); o.val[1] = vfmaq_f32(vmulq_f32(i.val[0], si), i.val[1], c);
                    vst2q_f32(vec + 2 * n, o);
                }
            }
            if (hh * P >= r0) {  // the owner of the head's first row stores the head's new k and angle
                const int nx = (s->kc + 1 + j) % 3;
                memcpy(s->k[nx][li] + hh * N, k[j], N * 4);
                memcpy(s->ang[nx][li] + hh * na, an, na * 4);
            }
        }
        // h = alpha h + cb x' k'^T + cg x k^T, y = h q: 4 rows at a time
#define UPD(hv, i, j, KP, XP) hv = vfmaq_laneq_f32(vfmaq_laneq_f32(vmulq_n_f32(hv, al[j]), KP, XP, i), kv##j, xg##j, i); s##j##i = vfmaq_f32(s##j##i, hv, qv##j);
#define FIN(j) { float32x4_t acc = vpaddq_f32(vpaddq_f32(s##j##0, s##j##1), vpaddq_f32(s##j##2, s##j##3)); \
                 vst1q_f32(y[j] + r, vmulq_f32(vfmaq_n_f32(acc, xv##j, D), vsilu(vld1q_f32(z[j] + r)))); }
        for (int r = a; r < b; r += 4) {
            float *h0 = hs + (size_t)r * N, *h1 = h0 + N, *h2 = h1 + N, *h3 = h2 + N;
            float32x4_t xp0 = vmulq_n_f32(vld1q_f32(xp + r), cb[0]), xv0 = vld1q_f32(xi[0] + r), xg0 = vmulq_n_f32(xv0, cg[0]);
            float32x4_t s00 = vdupq_n_f32(0), s01 = s00, s02 = s00, s03 = s00;
            if (T == 1) {
                for (int n = 0; n < N; n += 4) {
                    float32x4_t kpv = vld1q_f32(kp + n), kv0 = vld1q_f32(k[0] + n), qv0 = vld1q_f32(q[0] + n);
#define ROW(i) { float32x4_t hv = vld1q_f32(h##i + n); UPD(hv, i, 0, kpv, xp0) vst1q_f32(h##i + n, hv); }
                    ROW(0) ROW(1) ROW(2) ROW(3)
#undef ROW
                }
                FIN(0)
            } else {
                float *d0 = hd + (size_t)r * N, *d1 = d0 + N, *d2 = d1 + N, *d3 = d2 + N;
                float32x4_t xv1 = vld1q_f32(xi[1] + r), xp1 = vmulq_n_f32(xv0, cb[1]), xg1 = vmulq_n_f32(xv1, cg[1]);
                float32x4_t s10 = vdupq_n_f32(0), s11 = s10, s12 = s10, s13 = s10;
                for (int n = 0; n < N; n += 4) {
                    float32x4_t kpv = vld1q_f32(kp + n), kv0 = vld1q_f32(k[0] + n), qv0 = vld1q_f32(q[0] + n);
                    float32x4_t kv1 = vld1q_f32(k[1] + n), qv1 = vld1q_f32(q[1] + n);
#define ROW(i) { float32x4_t hv = vld1q_f32(h##i + n); UPD(hv, i, 0, kpv, xp0) vst1q_f32(h##i + n, hv); UPD(hv, i, 1, kv0, xp1) vst1q_f32(d##i + n, hv); }
                    ROW(0) ROW(1) ROW(2) ROW(3)
#undef ROW
                }
                FIN(0) FIN(1)
                vst1q_f32(xd + r, xv1);
            }
            vst1q_f32(xp + r, xv0);
        }
    }
#undef UPD
#undef FIN
    for (int j = 0; j < T; j++) {
        float32x4_t sq = vdupq_n_f32(0), mx = sq;
        for (int r = r0; r < r1; r += 4) {
            float32x4_t yv = vld1q_f32(y[j] + r);
            sq = vfmaq_f32(sq, yv, yv);
            yv = vmulq_f32(yv, vld1q_f32(w.onorm + r));
            mx = vmaxq_f32(mx, vabsq_f32(yv));
            vst1q_f32(y[j] + r, yv);
        }
        part[t].sum[j] = vaddvq_f32(sq); part[t].mx[j] = vmaxvq_f32(mx);
    }
    bar.wait(t, e);
    float mul[MT] = {1, 1};
    for (int j = 0; j < T; j++) {
        float sum = 0, mm = 0;
        for (int i = 0; i < nt; i++) { sum += part[i].sum[j]; mm = std::max(mm, part[i].mx[j]); }
        quantize(v[j], y[j], di, mm, i8);
        mul[j] = 1 / sqrtf(sum / di + 1e-6f);
    }
    add_out(*this, w.out, T, v, mul, t);
    bar.wait(t, e);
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

inline void mix_query_x86(const Half* kv, int Dc, int D, const float* at, int nb, float* ctx) {
    for (int c = 0; c < Dc; c++) ctx[c] = 0;
    for (int bk = 0; bk < nb; bk++) {
        const Half* block = kv + (size_t)bk * (size_t)D * KVB;
        const float* w = at + bk * KVB;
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
}
#endif

}  // namespace

void Engine::mla(int t, uint32_t& e, int li, QVec* v, int T) {
    const Layer& l = m.layers[li];
    const Mla& w = l.a;
    const int Hn = m.c.mh, Dn = m.c.Dn, Dr = m.c.Dr, Dv = m.c.Dv, Dc = m.c.Dc, D = Dc + Dr, hr = Dr / 2;
    const bool i8 = m.c.bits == 8;
    const float scale = 1 / sqrtf((float)(Dn + Dr));
    for (int j = 0; j < T; j++) rms_quant(v[j], x[j], l.n1, m.c.d, 1e-6f, i8);
    float *aqp[MT] = {aq[0], aq[1]}, *akp[MT] = {akv[0], akv[1]};
    int a, b, np = w.q.panels + w.kv.panels;
    split(np, t, nt, a, b);
    matvec(w.q, T, v, nullptr, std::min(a, w.q.panels), std::min(b, w.q.panels), aqp);
    matvec(w.kv, T, v, nullptr, std::max(a - w.q.panels, 0), std::max(b - w.q.panels, 0), akp);
    bar.wait(t, e);

    Half* kv = s->kv[li];
    if (t == 0) for (int j = 0; j < T; j++) {  // append the latents and rotated keys
        const int pos = s->pos + j;
        const float *akv = this->akv[j], *rc = this->rc[j], *rs = this->rs[j];
        float sq = 0;
        for (int i = 0; i < Dc; i++) sq += akv[i] * akv[i];
        sq = 1 / sqrtf(sq / Dc + 1e-6f);
        Half* p = kv + (size_t)(pos / KVB) * D * KVB + pos % KVB;
        for (int i = 0; i < Dc; i++) p[i * KVB] = to_half(akv[i] * sq * w.knorm[i]);
        const float* r = akv + Dc;
        for (int i = 0; i < hr; i++) {
            p[(Dc + i) * KVB] = to_half(r[i] * rc[i] - r[i + hr] * rs[i]);
            p[(Dc + i + hr) * KVB] = to_half(r[i] * rs[i] + r[i + hr] * rc[i]);
        }
    }
    int h0, h1; split(Hn, t, nt, h0, h1);
#if defined(__ARM_NEON)
    alignas(LINE) float16_t qh[MT][8][256];
#else
    alignas(LINE) float qh[MT][8][256];
#endif
    for (int j = 0; j < T; j++) for (int hh = h0; hh < h1; hh++) {
        const float *q = aq[j] + hh * (Dn + Dr), *rc = this->rc[j], *rs = this->rs[j];
#if defined(__ARM_NEON)
        float16_t* qo = qh[j][hh];
#else
        float* qo = qh[j][hh];
#endif
        alignas(LINE) float ql[128];
        quantize(v[0], q, Dn, maxabs(q, Dn), i8);
        const int pp = Dc / R;
        float* qlp = ql - hh * Dc;
        matvec(w.kup, 1, v, &scale, hh * pp, (hh + 1) * pp, &qlp);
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
    bar.wait(t, e);

#if defined(__ARM_NEON)
    static thread_local struct alignas(LINE) { float16_t sc[4][4096 + 128]; float at[4096 + 128]; float16x8_t mix[4][128]; } w4;
    for (int j = 0; j < T; j++) part[t].mx[j] = 0;
    const int nq = (h1 - h0) * T, nb = (s->pos + T + KVB - 1) / KVB;
    for (int g = 0; g < nq; g += 4) {
        const int Q = std::min(4, nq - g);
        alignas(LINE) float16_t q4[256 * 4] = {0};
        float16_t* sp[4] = {w4.sc[0], w4.sc[1], w4.sc[2], w4.sc[3]};
        for (int i = 0; i < Q; i++) {
            const float16_t* q = qh[(g + i) % T][h0 + (g + i) / T];
            for (int c = 0; c < D; c++) q4[4 * c + i] = q[c];
        }
        for (int bk = 0; bk < nb; bk++) {
            const float16_t* p = kv + (size_t)bk * D * KVB;
            float16_t* o[4] = {sp[0] + bk * KVB, sp[1] + bk * KVB, sp[2] + bk * KVB, sp[3] + bk * KVB};
            if (Q == 4) score_block<4>(p, q4, D, o); else if (Q == 3) score_block<3>(p, q4, D, o);
            else if (Q == 2) score_block<2>(p, q4, D, o); else score_block<1>(p, q4, D, o);
        }
        for (int i = 0; i < Q; i++) {
            const int S = s->pos + (g + i) % T + 1;
            softmax16(sp[i], S, w4.at);
            if (S <= (nb - 1) * KVB) memset(sp[i] + (nb - 1) * KVB, 0, KVB * 2);  // block opened by the second token
            memset(w4.mix[i], 0, sizeof w4.mix[i]);
        }
        for (int bk = 0; bk < nb; bk++) {
            const float16_t* p = kv + (size_t)bk * D * KVB;
            const float16_t* o[4] = {sp[0] + bk * KVB, sp[1] + bk * KVB, sp[2] + bk * KVB, sp[3] + bk * KVB};
            if (Q == 4) mix_block<4>(p, o, Dc, w4.mix); else if (Q == 3) mix_block<3>(p, o, Dc, w4.mix);
            else if (Q == 2) mix_block<2>(p, o, Dc, w4.mix); else mix_block<1>(p, o, Dc, w4.mix);
        }
        for (int i = 0; i < Q; i++) {
        const int j = (g + i) % T, hh = h0 + (g + i) / T;
        alignas(LINE) float ctx[128];
        for (int c = 0; c < Dc; c++) {
            float16x8_t u = w4.mix[i][c];
            ctx[c] = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(u)), vcvt_high_f32_f16(u)));
        }
        quantize(v[0], ctx, Dc, maxabs(ctx, Dc), i8);
        float* yp = y[j];
        matvec(w.vup, 1, v, nullptr, hh * (Dv / R), (hh + 1) * (Dv / R), &yp);
        part[t].mx[j] = std::max(part[t].mx[j], maxabs(yp + hh * Dv, Dv));
        }
    }
#elif defined(__AVX2__)
    static thread_local struct alignas(LINE) {
        float sc[4096 + 128];
        float at[4096 + 128];
    } w4;
    for (int j = 0; j < T; j++) part[t].mx[j] = 0;
    const int nb = (s->pos + T + KVB - 1) / KVB;
    for (int j = 0; j < T; j++) for (int hh = h0; hh < h1; hh++) {
        const float* q = qh[j][hh];
        for (int bk = 0; bk < nb; bk++)
            score_query_x86(kv + (size_t)bk * D * KVB, q, D, w4.sc + bk * KVB);
        const int S = s->pos + j + 1;
        softmax_x86(w4.sc, S, nb * KVB, w4.at);
        alignas(LINE) float ctx[128];
        mix_query_x86(kv, Dc, D, w4.at, nb, ctx);
        quantize(v[0], ctx, Dc, maxabs(ctx, Dc), i8);
        float* yp = y[j];
        matvec(w.vup, 1, v, nullptr, hh * (Dv / R), (hh + 1) * (Dv / R), &yp);
        part[t].mx[j] = std::max(part[t].mx[j], maxabs(yp + hh * Dv, Dv));
    }
#endif
    bar.wait(t, e);
    for (int j = 0; j < T; j++) {
        float mm = 0;
        for (int i = 0; i < nt; i++) mm = std::max(mm, part[i].mx[j]);
        quantize(v[j], y[j], Hn * Dv, mm, i8);
    }
    add_out(*this, w.o, T, v, nullptr, t);
    bar.wait(t, e);
}

void Engine::topk(int t, int j) {  // logits of position j, rows of this thread: ban, penalty, K best above the guess
    int a, b; split(m.head.panels, t, nt, a, b);
    a *= R; b = std::min(b * R, m.c.V);
    float* lg = logits[j];
    for (int id : ban) if (id >= a && id < b) lg[id] = -INFINITY;
    if (p.rep != 1.0f) for (int id : pen[j]) if (id >= a && id < b) lg[id] = lg[id] > 0 ? lg[id] / p.rep : lg[id] * p.rep;
    part[t].n[j] = scan(logits[j], a, b, guess, part[t].c[j]);
}

int Engine::scan(const float* lg, int a, int b, float guess, Cand* c) const {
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

void Engine::merge(int i) {  // the threads' candidates for position i -> s->cand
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

int Engine::nucleus(float* pr, float& mass) const {  // smallest set of candidates with mass >= top_p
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
float Engine::uniform() {
    s->rng += 0x9E3779B97F4A7C15ull;
    uint64_t r = s->rng; r = (r ^ (r >> 30)) * 0xBF58476D1CE4E5B9ull; r = (r ^ (r >> 27)) * 0x94D049BB133111EBull; r ^= r >> 31;
    return (float)((r >> 40) * (1.0 / (1 << 24)));
}
int Engine::draw(const float* pr, int n, float mass, int skip) {  // skip: index left out (a rejected draft)
    if (skip >= 0) mass -= pr[skip];
    float u = uniform() * mass;
    int last = -1;
    for (int i = 0; i < n; i++) { if (i == skip) continue; last = i; u -= pr[i]; if (u < 0) break; }
    return s->cand[last].id;
}

void Engine::embed(int token, float* o) const {
    const int d = m.c.d;
    if (m.head.bits == 8) {
        const int8_t* w = m.head.w8 + (size_t)(token / R) * R * d + (token % R) * 4;
        for (int i = 0; i < d; i += 4, w += 4 * R) for (int j = 0; j < 4; j++) o[i + j] = w[j] * m.head.scale[token];
    } else {
        const float* w = m.head.w32 + (size_t)(token / R) * R * d + token % R;
        for (int i = 0; i < d; i++) o[i] = w[(size_t)i * R];
    }
}

void Engine::penalties(int i) {  // distinct tokens among the last 64 up to position i of this pass
    auto& q = pen[i];
    q = s->recent;
    for (int j = 0; j <= i; j++) q.push_back(tok[j]);
    if (q.size() > 64) q.erase(q.begin(), q.end() - 64);
    std::sort(q.begin(), q.end());
    q.erase(std::unique(q.begin(), q.end()), q.end());
}

void Engine::drafting(int t, uint32_t& e, QVec* v) {  // MTP: hidden state + embedding of tok[0] -> guess of tok[1]
    const int d = m.c.d;
    const bool i8 = m.c.bits == 8;
    static thread_local QVec he;  // [norm(h), norm(embedding)]: two scales, so requantize together
    alignas(LINE) float u[2048];
    float sq[2] = {0, 0};
    for (int i = 0; i < d; i++) { sq[0] += s->hidden[i] * s->hidden[i]; sq[1] += x[0][i] * x[0][i]; }
    for (float& q : sq) q = 1 / sqrtf(q / d + 1e-6f);
    for (int i = 0; i < d; i++) { u[i] = s->hidden[i] * sq[0] * m.mtp.nh[i]; u[d + i] = x[0][i] * sq[1] * m.mtp.ne[i]; }
    quantize(he, u, 2 * d, maxabs(u, 2 * d), i8);
    int a, b; split(m.mtp.proj.panels, t, nt, a, b);
    // x[1] is the work vector of the draft; it becomes the embedding of the drafted token at the end
    float* xp = x[1];
    matvec(m.mtp.proj, 1, &he, nullptr, a, b, &xp);
    bar.wait(t, e);
    rms_quant(v[0], x[1], m.mtp.n2, d, 1e-6f, i8);
    split(m.mtp.gate.panels, t, nt, a, b);
    alignas(LINE) float g[1024], up[1024];
    float *gp = g, *upp = up;
    matvec(m.mtp.gate, 1, v, nullptr, a, b, &gp);
    matvec(m.mtp.up, 1, v, nullptr, a, b, &upp);
    for (int i = a * R; i < b * R; i += 4) vst1q_f32(y[0] + i, vmulq_f32(vsilu(vld1q_f32(g + i)), vld1q_f32(up + i)));
    bar.wait(t, e);
    quantize(v[0], y[0], m.c.I, maxabs(y[0], m.c.I), i8);
    split(m.mtp.down.panels, t, nt, a, b);
    alignas(LINE) float o[1024];
    float* op = o;
    matvec(m.mtp.down, 1, v, nullptr, a, b, &op);
    for (int i = a * R; i < b * R; i++) x[1][i] += o[i];
    bar.wait(t, e);
    rms_quant(v[0], x[1], m.mtp.norm, d, 1e-6f, i8);
    split(std::min(m.head.panels, DRAFT_VOCAB / R), t, nt, a, b);
    matvec(m.head, 1, v, nullptr, a, b, &dlogits);
    Cand best = {-INFINITY, 0};
    for (int i = a * R; i < b * R; i += 16) {
        float32x4_t q = vmaxq_f32(vmaxq_f32(vld1q_f32(dlogits + i), vld1q_f32(dlogits + i + 4)), vmaxq_f32(vld1q_f32(dlogits + i + 8), vld1q_f32(dlogits + i + 12)));
        if (vmaxvq_f32(q) <= best.l) continue;
        for (int j = i; j < i + 16; j++) {
            float lg = dlogits[j];
            if (lg <= best.l) continue;
            if (p.rep != 1.0f && std::binary_search(pen[0].begin(), pen[0].end(), j)) lg = lg > 0 ? lg / p.rep : lg * p.rep;
            if (lg > best.l) best = {lg, j};
        }
    }
    part[t].best = best;
    bar.wait(t, e);
    if (t == 0) {
        for (int i = 1; i < nt; i++) if (part[i].best.l > best.l) best = part[i].best;
        tok[1] = best.id;
        embed(best.id, x[1]);
        penalties(1);
    }
    bar.wait(t, e);
}

void Engine::forward(int t, uint32_t& e) {
    static thread_local QVec v[MT];
    // copies: after the last barrier thread 0 may already prepare the next pass
    const int T = this->T;
    const bool any = want[T - 1] || want[0], first = want[0];
    if (draft) drafting(t, e, v);
    for (int i = 0; i < (int)m.layers.size(); i++) {
        const Layer& l = m.layers[i];
        if (l.mamba) mamba(t, e, i, v, T); else mla(t, e, i, v, T);
        mlp(t, e, l.n2, l.gate, l.up, l.down, v, T);
    }
    if (any) {
        const int j0 = first ? 0 : T - 1, n = T - j0;
        for (int j = j0; j < T; j++) rms_quant(v[j], x[j], m.norm, m.c.d, 1e-6f, m.c.bits == 8);
        int a, b; split(m.head.panels, t, nt, a, b);
        matvec(m.head, n, v + j0, nullptr, a, b, logits + j0);
        if (!all_logits) for (int j = j0; j < T; j++) topk(t, j);
        bar.wait(t, e);
    }
}

void Engine::commit(int n) {  // keep the state after the first n tokens of the pass
    if (T == 2 && n == 2) s->hc ^= 1;
    s->kc = (s->kc + n) % 3;
    s->pos += n;
    for (int i = 0; i < n; i++) s->recent.push_back(tok[i]);
    if (s->recent.size() > 64) s->recent.erase(s->recent.begin(), s->recent.end() - 64);
    memcpy(s->hidden, x[n - 1], m.c.d * 4);
}

void Engine::loop(int t, uint32_t& e) {
    int fed = 0;
    bool first = true;
    for (;;) {
        if (t == 0) {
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
            }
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
                for (int i = 0; i < T; i++) {
                    if (i == 0 || !draft) embed(tok[i], x[i]);
                    if (want[i] && (i == 0 || !draft)) penalties(i);
                    for (int j = 0; j < m.c.Dr / 2; j++) { double a = (s->pos + i) * freq[j]; rc[i][j] = (float)cos(a); rs[i][j] = (float)sin(a); }
                }
            }
        }
        bar.wait(t, e);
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
            {
                std::unique_lock<std::mutex> lk(E->mu);
                E->cv.wait(lk, [&] { return E->quit || E->job != seen; });
                if (E->quit) return;
                seen = E->job;
            }
            E->loop(t, e);
        }
    });
}

}  // namespace

extern "C" {

Engine* dora_load(const char* path, int threads, int bits) try {
    Checkpoint ck(path);
    Loader r{ck, bits == 32 ? 32 : 8};
    Engine* E = new (aligned<Engine>(1)) Engine;
    Cfg& c = E->m.c;
    auto n = [&](const char* k) { return (int)ck.num(k); };
    const std::string pat = ck.str("layer_pattern");
    c.V = n("vocab_size"); c.d = n("hidden_size"); c.L = (int)pat.size(); c.I = n("intermediate_size");
    c.P = n("mamba_head_dim"); c.H = n("expand") * c.d / c.P; c.N = n("d_state"); c.na = (int)(c.N * ck.num("rope_fraction")) / 2;
    c.mh = n("num_heads"); c.Dn = n("qk_nope_dim"); c.Dr = n("qk_rope_dim"); c.Dv = n("v_head_dim"); c.Dc = n("kv_latent_dim");
    c.bits = r.bits; c.theta = (float)ck.num("rope_theta"); c.A_floor = (float)ck.num("A_floor");
    // sizes the fixed buffers and kernels support
    if (c.d > 1024 || c.d % 32 || c.I > 1024 || c.I % 32 || c.H * c.P > 1024 || c.P % 32 || c.N != 64 || c.na % 4 || c.Dn % 16 || c.Dn > 64 ||
        c.Dc != 128 || c.mh > 8 || c.Dr > 64 || c.Dv % 32 || c.mh * c.Dv > 1024 || c.V % 32 || c.V < DRAFT_VOCAB || !ck.num("mtp"))
        throw std::runtime_error("model shape not supported by the engine");
    const int di = c.H * c.P;
    E->m.head = r.mat("embed_tokens.weight", c.V, c.d);
    E->m.norm = r.vec("norm.weight", c.d);
    for (int i = 0; i < c.L; i++) {
        const std::string p = "layers." + std::to_string(i) + ".", x = p + "mixer.";
        Layer l; l.mamba = pat[i] == 'M';
        l.n1 = r.vec(p + "mixer_norm.weight", c.d); l.n2 = r.vec(p + "mlp_norm.weight", c.d);
        if (l.mamba) {
            Mamba& w = l.m;
            const int nr = 2 * c.N + 3 * c.H + c.na;
            auto in = ck.get(x + "in_proj.weight", (size_t)(2 * di + nr) * c.d);
            w.z = r.pack(in.data(), di, c.d); w.x = r.pack(in.data() + (size_t)di * c.d, di, c.d);
            w.rest = r.pack(in.data() + (size_t)2 * di * c.d, nr, c.d);
            w.out = r.mat(x + "out_proj.weight", c.d, di);
            w.dt_bias = r.vec(x + "dt_bias", c.H); w.D = r.vec(x + "D", c.H); w.onorm = r.vec(x + "out_norm.weight", di);
            w.Bw = r.vec(x + "B_norm.weight", c.N); w.Cw = r.vec(x + "C_norm.weight", c.N);
            w.Bb = r.vec(x + "B_bias", c.H * c.N); w.Cb = r.vec(x + "C_bias", c.H * c.N);
        } else {
            Mla& w = l.a;
            w.q = r.mat(x + "q_proj.weight", c.mh * (c.Dn + c.Dr), c.d); w.kv = r.mat(x + "kv_down.weight", c.Dc + c.Dr, c.d);
            w.o = r.mat(x + "o_proj.weight", c.d, c.mh * c.Dv); w.knorm = r.vec(x + "kv_norm.weight", c.Dc);
            // kv_up absorbed into query and output: per head, q -> latent space and latent -> value
            auto up = ck.get(x + "kv_up.weight", (size_t)c.mh * (c.Dn + c.Dv) * c.Dc);
            std::vector<float> k((size_t)c.mh * c.Dc * c.Dn), v((size_t)c.mh * c.Dv * c.Dc);
            for (int h = 0; h < c.mh; h++) {
                const float* u = up.data() + (size_t)h * (c.Dn + c.Dv) * c.Dc;
                for (int a = 0; a < c.Dn; a++) for (int b = 0; b < c.Dc; b++) k[((size_t)h * c.Dc + b) * c.Dn + a] = u[(size_t)a * c.Dc + b];
                memcpy(v.data() + (size_t)h * c.Dv * c.Dc, u + (size_t)c.Dn * c.Dc, (size_t)c.Dv * c.Dc * 4);
            }
            w.kup = r.pack(k.data(), c.mh * c.Dc, c.Dn); w.vup = r.pack(v.data(), c.mh * c.Dv, c.Dc);
        }
        l.gate = r.mat(p + "mlp.gate_proj.weight", c.I, c.d); l.up = r.mat(p + "mlp.up_proj.weight", c.I, c.d);
        l.down = r.mat(p + "mlp.down_proj.weight", c.d, c.I);
        E->m.layers.push_back(l);
    }
    auto& q = E->m.mtp;
    q.nh = r.vec("mtp.norm_h.weight", c.d); q.ne = r.vec("mtp.norm_e.weight", c.d); q.n2 = r.vec("mtp.mlp_norm.weight", c.d);
    q.norm = r.vec("mtp.norm.weight", c.d); q.proj = r.mat("mtp.proj.weight", c.d, 2 * c.d);
    q.gate = r.mat("mtp.mlp.gate_proj.weight", c.I, c.d); q.up = r.mat("mtp.mlp.up_proj.weight", c.I, c.d);
    q.down = r.mat("mtp.mlp.down_proj.weight", c.d, c.I);
    for (auto& l : E->logits) l = aligned<float>(c.V + 64);
    E->dlogits = aligned<float>(DRAFT_VOCAB + 64);
    for (int i = 0; i < c.Dr / 2; i++) E->freq[i] = pow(c.theta, -2.0 * i / c.Dr);
    E->nt = std::max(1, std::min(threads, 16));
    E->bar.n = E->nt;
    start_threads(E);
    return E;
} catch (const std::exception& e) {
    fprintf(stderr, "dora: %s\n", e.what());
    return nullptr;
}
void dora_unload(Engine* E) {  // the weights are kept until the process ends
    { std::lock_guard<std::mutex> lk(E->mu); E->quit = true; }
    E->cv.notify_all();
    for (auto& t : E->th) t.join();
    E->th.clear();
}
static size_t kv_len(const Cfg& c, int tokens) { return (size_t)((tokens + KVB - 1) / KVB) * KVB * (c.Dc + c.Dr); }
void dora_copy(Engine* E, Session* d, const Session* s) {  // same cap
    const Cfg& c = E->m.c;
    for (int i = 0; i < c.L; i++) {
        if (E->m.layers[i].mamba) {
            memcpy(d->h[s->hc][i], s->h[s->hc][i], (size_t)c.H * c.P * c.N * 4); memcpy(d->xp[s->hc][i], s->xp[s->hc][i], c.H * c.P * 4);
            memcpy(d->k[s->kc][i], s->k[s->kc][i], c.H * c.N * 4); memcpy(d->ang[s->kc][i], s->ang[s->kc][i], c.H * c.na * 4);
        } else memcpy(d->kv[i], s->kv[i], kv_len(c, s->pos) * sizeof(Half));
    }
    d->pos = s->pos; d->hc = s->hc; d->kc = s->kc; d->recent = s->recent; d->cand = s->cand; d->forced = s->forced; d->kth = s->kth;
    memcpy(d->hidden, s->hidden, sizeof s->hidden);
}
Session* dora_new(Engine* E, int cap, uint64_t seed) {
    const Cfg& c = E->m.c;
    Session* s = new Session;
    s->cap = std::min(cap, 4096); s->rng = seed;
    s->kv.resize(c.L);
    s->kv_bytes = kv_len(c, s->cap) * sizeof(Half);
    for (auto* v : {s->h, s->xp}) for (int j = 0; j < 2; j++) v[j].resize(c.L);
    for (auto* v : {s->k, s->ang}) for (int j = 0; j < 3; j++) v[j].resize(c.L);
    for (int i = 0; i < c.L; i++) {
        if (E->m.layers[i].mamba) {
            for (int j = 0; j < 2; j++) { s->h[j][i] = aligned<float>((size_t)c.H * c.P * c.N); s->xp[j][i] = aligned<float>(c.H * c.P); }
            for (int j = 0; j < 3; j++) { s->k[j][i] = aligned<float>(c.H * c.N); s->ang[j][i] = aligned<float>(c.H * c.na); }
        } else {  // zero pages on demand: a short conversation uses little memory
            s->kv[i] = (Half*)mmap(nullptr, kv_len(c, s->cap) * sizeof(Half), PROT_READ | PROT_WRITE, MAP_PRIVATE |
#if defined(__APPLE__)
                                   MAP_ANON
#else
                                   MAP_ANONYMOUS
#endif
                                   , -1, 0);
            if (s->kv[i] == MAP_FAILED) abort();
        }
    }
    return s;
}
void dora_free(Session* s) {
    for (auto& v : s->h) for (auto* p : v) free(p);
    for (auto& v : s->xp) for (auto* p : v) free(p);
    for (auto& v : s->k) for (auto* p : v) free(p);
    for (auto& v : s->ang) for (auto* p : v) free(p);
    for (auto* p : s->kv) if (p) munmap(p, s->kv_bytes);
    delete s;
}
int dora_pos(Session* s) { return s->pos; }
size_t dora_session_bytes(Engine* E, Session* s) {  // memory in use: the filled part of the latent cache, the SSM states
    const Cfg& c = E->m.c;
    size_t n = 0;
    for (auto& l : E->m.layers) n += l.mamba ? (size_t)(2 * c.H * c.P * (c.N + 1) + 3 * c.H * (c.N + c.na)) * 4 :
                                               kv_len(c, s->pos) * sizeof(Half);
    return n;
}
void dora_stats(Session* s, long* o) { o[0] = s->steps; o[1] = s->drafts; o[2] = s->accepted; }

int dora_generate(Engine* E, Session* s, const int* prompt, int n_prompt, int max_new, int* out, int eos,
                  const int* ban, int n_ban, float temperature, float top_p, int top_k, float rep, int spec, int* eos_hit,
                  float* all_logits) {
    std::lock_guard<std::mutex> g(E->run_mu);
#ifdef __APPLE__
    qos_class_t old = QOS_CLASS_DEFAULT; int rel = 0;
    pthread_get_qos_class_np(pthread_self(), &old, &rel);
    worker_qos();
#endif
    {
        std::lock_guard<std::mutex> lk(E->mu);
        E->s = s; E->prompt = prompt; E->n_prompt = n_prompt; E->max_new = max_new; E->out = out; E->eos = eos;
        E->ban.assign(ban, ban + n_ban); E->p = {temperature, top_p, rep, top_k}; E->hit_eos = false;
        E->all_logits = all_logits; E->n_out = 0; E->spec = spec;
        if (n_prompt > 0) s->recent.clear();  // the repetition penalty looks at this turn only
        E->job++;
    }
    E->cv.notify_all();
    uint32_t e = E->bar.f[0].v.load();
    E->loop(0, e);
#ifdef __APPLE__
    if (old != QOS_CLASS_UNSPECIFIED) pthread_set_qos_class_self_np(old, rel);
#endif
    if (eos_hit) *eos_hit = E->hit_eos;
    return E->n_out;
}
}
