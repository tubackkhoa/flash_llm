// Alpha-Trans inference engine: one C file, no library needed. It becomes a WebAssembly module of a few tens of KB for the
// browser (build.sh) and the same code compiles natively for a device (NEON on ARM, plain C elsewhere).
//
// The model file (export_engine.py) holds every matrix as int8 with one scale per output row, or (header word 9 = 4) as 4-bit
// numbers with one scale per row and group of 32 inputs (half the download). A 4-bit matrix becomes int8 rows when it is loaded, so
// both run the same code at the same speed. A layer's input is turned into int8 on the fly (one scale per token), the products are
// summed as integers, and the result goes back to float. Attention, normalisation and the rest work in float: they are a small part
// of the time.
//
//   at_alloc(n)                    memory for the model file; the caller copies the file there
//   at_load(ptr, len)              0 = ready, negative = the file is not a model this engine reads
//   at_src() / at_out()            int32 buffers: source token ids in, translated token ids out
//   at_translate(n, beam, limit)   n source ids (tag first, EOS last) -> number of ids written to at_out(); beam 1 = greedy
#include <stdint.h>
#include <stddef.h>

#define MAX_SRC 512
#define MAX_OUT 256
#define MAX_BEAM 8
#define MAX_LAYERS 16
#define MAX_WIDE 8192
enum { BOS = 2, EOS = 3 };

// ---------------------------------------------------------------- memory
#ifdef __wasm__
#include <wasm_simd128.h>
#define EXPORT(name) __attribute__((export_name(#name)))
extern unsigned char __heap_base;
static size_t heap_top;
static void *sys_alloc(size_t n) {                                       // the heap only grows; scratch memory is handed back by moving heap_top
  if (!heap_top) heap_top = (size_t)&__heap_base;
  size_t p = (heap_top + 15) & ~(size_t)15, end = p + n, have = __builtin_wasm_memory_size(0) * 65536;
  if (end > have && __builtin_wasm_memory_grow(0, (end - have + 65535) / 65536) == (size_t)-1) return 0;
  heap_top = end; return (void *)p;
}
static size_t scratch_mark;
static void scratch_begin(void) { if (!heap_top) heap_top = (size_t)&__heap_base; scratch_mark = heap_top; }
static void *salloc(size_t n) { return sys_alloc(n); }
static void scratch_end(void) { heap_top = scratch_mark; }
void *memcpy(void *d, const void *s, size_t n) { char *a = d; const char *b = s; while (n--) *a++ = *b++; return d; }
void *memset(void *d, int c, size_t n) { char *a = d; while (n--) *a++ = (char)c; return d; }
#else
#include <stdlib.h>
#include <string.h>
#define EXPORT(name) __attribute__((visibility("default")))
static void *sys_alloc(size_t n) { void *p = 0; return posix_memalign(&p, 16, n ? n : 16) ? 0 : p; }
static void *scratch[256]; static int scratch_n;
static void scratch_begin(void) { scratch_n = 0; }
static void *salloc(size_t n) { void *p = scratch_n < 256 ? sys_alloc(n) : 0; if (p) scratch[scratch_n++] = p; return p; }
static void scratch_end(void) { while (scratch_n) free(scratch[--scratch_n]); }
#endif

// ---------------------------------------------------------------- math (no libm in the browser build)
static double d_exp(double x) {
  if (x < -700) return 0; if (x > 700) x = 700;
  double kf = x * 1.4426950408889634; int k = (int)(kf + (kf >= 0 ? 0.5 : -0.5)); double r = x - k * 0.6931471805599453;
  double p = 1 + r * (1 + r * (1 / 2. + r * (1 / 6. + r * (1 / 24. + r * (1 / 120. + r * (1 / 720. + r * (1 / 5040. + r * (1 / 40320. + r * (1 / 362880. + r * (1 / 3628800. + r / 39916800.))))))))));
  union { double d; uint64_t u; } s; s.u = (uint64_t)(k + 1023) << 52; return p * s.d;
}
static double d_log(double x) {                                           // x is a normal positive number
  union { double d; uint64_t u; } v; v.d = x; int e = (int)((v.u >> 52) & 2047) - 1023;
  v.u = (v.u & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull; double m = v.d; if (m > 1.4142135623730951) { m *= 0.5; e++; }
  double s = (m - 1) / (m + 1), q = s * s;
  return s * (2 + q * (2 / 3. + q * (2 / 5. + q * (2 / 7. + q * (2 / 9. + q * (2 / 11. + q * (2 / 13. + q * (2 / 15. + q * 2 / 17.)))))))) + e * 0.6931471805599453;
}
static void d_sincos(double x, double *sn, double *cs) {                  // x >= 0
  int k = (int)(x * 0.6366197723675814 + 0.5); double r = x - k * 1.5707963267948966, q = r * r;
  double s = r * (1 + q * (-1 / 6. + q * (1 / 120. + q * (-1 / 5040. + q * (1 / 362880. + q * (-1 / 39916800. + q / 6227020800.))))));
  double c = 1 + q * (-1 / 2. + q * (1 / 24. + q * (-1 / 720. + q * (1 / 40320. + q * (-1 / 3628800. + q * (1 / 479001600. - q / 87178291200.))))));
  switch (k & 3) { case 0: *sn = s; *cs = c; break; case 1: *sn = c; *cs = -s; break; case 2: *sn = -s; *cs = -c; break; default: *sn = -c; *cs = s; }
}

// ---------------------------------------------------------------- int8 products: four rows of a matrix against one input
#if defined(__wasm_simd128__)
typedef v128_t vec;
#define VLOAD(p) wasm_v128_load(p)
#define VZERO() wasm_i32x4_splat(0)
// |w|, |x| <= 127, so two products fit in 16 bits
#define VMAC(acc, x, y) wasm_i32x4_add(acc, wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_add(wasm_i16x8_extmul_low_i8x16(x, y), wasm_i16x8_extmul_high_i8x16(x, y))))
#define VSUM(a) (wasm_i32x4_extract_lane(a, 0) + wasm_i32x4_extract_lane(a, 1) + wasm_i32x4_extract_lane(a, 2) + wasm_i32x4_extract_lane(a, 3))
// four floats at a time; both builds do the same steps in the same order, so they give the same numbers
typedef v128_t f4; typedef v128_t i4;
#define F_LOAD(p) wasm_v128_load(p)
#define F_STORE(p, v) wasm_v128_store(p, v)
#define F_SET(x) wasm_f32x4_splat(x)
#define F_ADD(a, b) wasm_f32x4_add(a, b)
#define F_SUB(a, b) wasm_f32x4_sub(a, b)
#define F_MUL(a, b) wasm_f32x4_mul(a, b)
#define F_MAX(a, b) wasm_f32x4_max(a, b)
#define F_ABS(a) wasm_f32x4_abs(a)
#define F_LANE(a, i) wasm_f32x4_extract_lane(a, i)
#define F_TRUNC(a) wasm_i32x4_trunc_sat_f32x4(a)
#define F_SIGNED_HALF(a) wasm_v128_or(wasm_v128_and(a, wasm_i32x4_splat((int32_t)0x80000000u)), wasm_f32x4_splat(0.5f))
#define I_TOF(a) wasm_f32x4_convert_i32x4(a)
#define I_POW2(k) wasm_i32x4_shl(wasm_i32x4_add(k, wasm_i32x4_splat(127)), 23)
#define I_PACK8(a, b, c, d) wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(a, b), wasm_i16x8_narrow_i32x4(c, d))
#define I_STORE8(p, v) wasm_v128_store(p, v)
#define HAVE_VEC 1
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#define VLOAD(p) vld1q_s8(p)
#define VZERO() vdupq_n_s32(0)
#ifdef __ARM_FEATURE_DOTPROD       // one instruction for sixteen products (ARMv8.2 and later): the same sums, about a third faster
#define VMAC(acc, x, y) vdotq_s32(acc, x, y)
#else
#define VMAC(acc, x, y) vpadalq_s16(acc, vaddq_s16(vmull_s8(vget_low_s8(x), vget_low_s8(y)), vmull_high_s8(x, y)))
#endif
#define VSUM(a) vaddvq_s32(a)
typedef float32x4_t f4; typedef int32x4_t i4;
#define F_LOAD(p) vld1q_f32(p)
#define F_STORE(p, v) vst1q_f32(p, v)
#define F_SET(x) vdupq_n_f32(x)
#define F_ADD(a, b) vaddq_f32(a, b)
#define F_SUB(a, b) vsubq_f32(a, b)
#define F_MUL(a, b) vmulq_f32(a, b)
#define F_MAX(a, b) vmaxq_f32(a, b)
#define F_ABS(a) vabsq_f32(a)
#define F_LANE(a, i) vgetq_lane_f32(a, i)
#define F_TRUNC(a) vcvtq_s32_f32(a)
#define F_SIGNED_HALF(a) vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(a), vdupq_n_u32(0x80000000u)), vreinterpretq_u32_f32(vdupq_n_f32(0.5f))))
#define I_TOF(a) vcvtq_f32_s32(a)
#define I_POW2(k) vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23))
#define I_PACK8(a, b, c, d) vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))), vqmovn_s16(vcombine_s16(vqmovn_s32(c), vqmovn_s32(d))))
#define I_STORE8(p, v) vst1q_s8(p, v)
#define HAVE_VEC 1
#endif

static inline void dot4(const int8_t *w, size_t stride, const int8_t *x, int n, int32_t out[4]) {      // n is a multiple of 16
  const int8_t *w1 = w + stride, *w2 = w1 + stride, *w3 = w2 + stride;
#ifdef HAVE_VEC
#if defined(__wasm_simd128__)
  v128_t a0 = VZERO(), a1 = VZERO(), a2 = VZERO(), a3 = VZERO();
  for (int i = 0; i < n; i += 16) { v128_t v = VLOAD(x + i);
#else
  int32x4_t a0 = VZERO(), a1 = VZERO(), a2 = VZERO(), a3 = VZERO();
  for (int i = 0; i < n; i += 16) { int8x16_t v = VLOAD(x + i);
#endif
    a0 = VMAC(a0, VLOAD(w + i), v); a1 = VMAC(a1, VLOAD(w1 + i), v); a2 = VMAC(a2, VLOAD(w2 + i), v); a3 = VMAC(a3, VLOAD(w3 + i), v); }
  out[0] = VSUM(a0); out[1] = VSUM(a1); out[2] = VSUM(a2); out[3] = VSUM(a3);
#else
  int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  for (int i = 0; i < n; i++) { int32_t v = x[i]; a0 += w[i] * v; a1 += w1[i] * v; a2 += w2[i] * v; a3 += w3[i] * v; }
  out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
#endif
}

#ifdef HAVE_VEC
static inline float f_sum(f4 a) { return (F_LANE(a, 0) + F_LANE(a, 1)) + (F_LANE(a, 2) + F_LANE(a, 3)); }
static inline float f_max(f4 a) { float m = F_LANE(a, 0), b = F_LANE(a, 1), c = F_LANE(a, 2), e = F_LANE(a, 3); if (b > m) m = b; if (c > m) m = c; if (e > m) m = e; return m; }
// e^x for x <= 0, to about 1e-7 relative: x = k ln 2 + r, a polynomial in r, times 2^k
static inline f4 f_exp(f4 x) {
  x = F_MAX(x, F_SET(-87.0f)); i4 k = F_TRUNC(F_SUB(F_MUL(x, F_SET(1.44269504f)), F_SET(0.5f))); f4 kf = I_TOF(k);
  f4 r = F_SUB(F_SUB(x, F_MUL(kf, F_SET(0.693359375f))), F_MUL(kf, F_SET(-2.12194440e-4f)));
  f4 p = F_SET(1.9875691500e-4f); p = F_ADD(F_MUL(p, r), F_SET(1.3981999507e-3f)); p = F_ADD(F_MUL(p, r), F_SET(8.3334519073e-3f)); p = F_ADD(F_MUL(p, r), F_SET(4.1665795894e-2f));
  p = F_ADD(F_MUL(p, r), F_SET(1.6666665459e-1f)); p = F_ADD(F_MUL(p, r), F_SET(5.0000001201e-1f)); p = F_ADD(F_ADD(F_MUL(p, F_MUL(r, r)), r), F_SET(1.0f));
  return F_MUL(p, I_POW2(k));
}
#endif
static float vmax(const float *x, int n) {                                 // n is a multiple of 16
#ifdef HAVE_VEC
  f4 m = F_LOAD(x); for (int i = 4; i < n; i += 4) m = F_MAX(m, F_LOAD(x + i)); return f_max(m);
#else
  float m = x[0]; for (int i = 1; i < n; i++) if (x[i] > m) m = x[i]; return m;
#endif
}
static float dotf(const float *a, const float *b, int n) {                 // n is a multiple of 4
#ifdef HAVE_VEC
  f4 s = F_SET(0); for (int i = 0; i < n; i += 4) s = F_ADD(s, F_MUL(F_LOAD(a + i), F_LOAD(b + i))); return f_sum(s);
#else
  float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s;
#endif
}

// ---------------------------------------------------------------- model
typedef struct { int out, in; const float *scale, *bias; const int8_t *w; } Lin;
typedef struct { const float *g, *b; } Norm;
typedef struct { Lin q, k, v, o; } Att;
typedef struct { Norm n1, n2; Att att; Lin a, b; } EncLayer;
typedef struct { Norm n1, n2, n3; Att att, cross; Lin a, b; } DecLayer;
static struct {
  int ready, V, d, h, enc_ff, dec_ff, nenc, ndec, max_len, wide, bits, bad;  // wide = the largest layer input; bits 8 or 4
  float *row;                                                              // one row of a 4-bit matrix while it is turned into int8
  Lin emb;                                                                 // V x d: a row is a token's embedding, and the matrix is the output layer
  EncLayer enc[MAX_LAYERS]; DecLayer dec[MAX_LAYERS]; Norm enc_norm, dec_norm; float *pe;
} M;
static int32_t SRC[MAX_SRC], OUT[MAX_OUT];

static const uint8_t *rp, *rend;
static const float *rf(size_t n) { const float *p = (const float *)rp; rp += 4 * n; return p; }
static const int8_t *rb(size_t n) { const int8_t *p = (const int8_t *)rp; rp += (n + 3) & ~(size_t)3; return p; }
static float half(uint16_t h) {                                          // IEEE half -> float
  uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023; union { uint32_t u; float f; } v;
  if (e == 0) { float f = m * (1.0f / 16777216.0f); return s ? -f : f; }
  v.u = s | (e == 31 ? 0x7F800000u | (m << 13) : ((e + 112) << 23) | (m << 13)); return v.f;
}
// A 4-bit row, byte k of a group of 32 = (input k + 8) | (input k + 16 + 8) << 4 with one float16 scale per group, is turned into
// int8 with one scale for the row: the value of each weight is kept to within half an int8 step.
static void rlin(Lin *l, int out, int in) {
  l->out = out; l->in = in;
  if (M.bits != 4) { l->scale = rf(out); l->bias = rf(out); l->w = rb((size_t)out * in); return; }
  int G = in / 32; l->bias = rf(out); const uint16_t *h = (const uint16_t *)rb(2 * (size_t)out * G); const uint8_t *p = (const uint8_t *)rb((size_t)out * in / 2);
  float *sc = sys_alloc((size_t)out * sizeof(float)); int8_t *w = sys_alloc((size_t)out * in); float *row = M.row;
  if (!sc || !w) { M.bad = 1; return; }
  for (int o = 0; o < out; o++, p += in / 2, h += G) {
    float m = 0;
    for (int g = 0; g < G; g++) { float s = half(h[g]); const uint8_t *b = p + g * 16;
      for (int j = 0; j < 16; j++) { row[g * 32 + j] = ((b[j] & 15) - 8) * s; row[g * 32 + 16 + j] = ((b[j] >> 4) - 8) * s; } }
    for (int i = 0; i < in; i++) { float a = row[i] < 0 ? -row[i] : row[i]; if (a > m) m = a; }
    float k = m > 0 ? 127.0f / m : 0; sc[o] = m > 0 ? m / 127.0f : 1;
    for (int i = 0; i < in; i++) { float f = row[i] * k; w[(size_t)o * in + i] = (int8_t)(int)(f + (f >= 0 ? 0.5f : -0.5f)); }
  }
  l->scale = sc; l->w = w;
}
static void rnorm(Norm *n, int d) { n->g = rf(d); n->b = rf(d); }
static void ratt(Att *a, int d) { rlin(&a->q, d, d); rlin(&a->k, d, d); rlin(&a->v, d, d); rlin(&a->o, d, d); }

EXPORT(at_alloc) void *at_alloc(uint32_t n) { return sys_alloc(n); }
EXPORT(at_src) int32_t *at_src(void) { return SRC; }
EXPORT(at_out) int32_t *at_out(void) { return OUT; }

EXPORT(at_load) int at_load(const uint8_t *blob, uint32_t len) {
  const uint32_t *h = (const uint32_t *)blob; M.ready = 0;
  if (len < 64 || h[0] != 0x314D5441u) return -1;                          // "ATM1"
  M.V = h[1]; M.d = h[2]; M.h = h[3]; M.enc_ff = h[4]; M.dec_ff = h[5]; M.nenc = h[6]; M.ndec = h[7]; M.max_len = h[8]; M.bits = h[9] ? (int)h[9] : 8; M.bad = 0;
  int q = M.bits == 4 ? 32 : 16;
  if ((M.bits != 8 && M.bits != 4) || M.nenc > MAX_LAYERS || M.ndec > MAX_LAYERS || M.d % q || M.enc_ff % q || M.dec_ff % q || M.d % M.h || (M.d / M.h) % 4 || M.V % 16 || M.max_len < MAX_OUT) return -2;
  rp = blob + 64; rend = blob + len; int d = M.d;
  M.wide = M.enc_ff > M.dec_ff ? M.enc_ff : M.dec_ff; if (d > M.wide) M.wide = d;
  if (M.bits == 4 && !M.row && !(M.row = sys_alloc((size_t)MAX_WIDE * sizeof(float)))) return -4;
  if (M.wide > MAX_WIDE) return -2;
  rlin(&M.emb, M.V, d);
  for (int i = 0; i < M.nenc; i++) { EncLayer *l = &M.enc[i]; rnorm(&l->n1, d); ratt(&l->att, d); rnorm(&l->n2, d); rlin(&l->a, M.enc_ff, d); rlin(&l->b, d, M.enc_ff); }
  rnorm(&M.enc_norm, d);
  for (int i = 0; i < M.ndec; i++) { DecLayer *l = &M.dec[i]; rnorm(&l->n1, d); ratt(&l->att, d); rnorm(&l->n2, d); ratt(&l->cross, d); rnorm(&l->n3, d); rlin(&l->a, M.dec_ff, d); rlin(&l->b, d, M.dec_ff); }
  rnorm(&M.dec_norm, d);
  if (M.bad) return -4; if (rp != rend) return -3;
  M.pe = sys_alloc((size_t)M.max_len * d * sizeof(float)); if (!M.pe) return -4;
  for (int i = 0; i < d; i += 2) {                                         // the same float32 steps as the training code
    float div = (float)d_exp((double)((float)i * (float)(-9.210340371976184 / d)));
    for (int p = 0; p < M.max_len; p++) { double s, c; d_sincos((double)((float)p * div), &s, &c); M.pe[(size_t)p * d + i] = (float)s; M.pe[(size_t)p * d + i + 1] = (float)c; }
  }
  M.ready = 1; return 0;
}

// ---------------------------------------------------------------- layers
// x: T rows of n floats -> q: int8 rows, s[t]: what one int8 step is worth in row t
static void quantize(const float *x, int T, int n, int8_t *q, float *s) {
  for (int t = 0; t < T; t++, x += n, q += n) {
#ifdef HAVE_VEC                                                            // n is a multiple of 16
    f4 mv = F_SET(0); for (int i = 0; i < n; i += 4) mv = F_MAX(mv, F_ABS(F_LOAD(x + i))); float m = f_max(mv);
    if (m == 0) { for (int i = 0; i < n; i++) q[i] = 0; s[t] = 0; continue; }
    float k = 127.0f / m; s[t] = m / 127.0f; f4 kv = F_SET(k);
#define QR(j) ({ f4 f = F_MUL(F_LOAD(x + i + j), kv); F_TRUNC(F_ADD(f, F_SIGNED_HALF(f))); })
    for (int i = 0; i < n; i += 16) I_STORE8(q + i, I_PACK8(QR(0), QR(4), QR(8), QR(12)));
#undef QR
#else
    float m = 0; for (int i = 0; i < n; i++) { float a = x[i] < 0 ? -x[i] : x[i]; if (a > m) m = a; }
    if (m == 0) { for (int i = 0; i < n; i++) q[i] = 0; s[t] = 0; continue; }
    float k = 127.0f / m; s[t] = m / 127.0f;
    for (int i = 0; i < n; i++) { float f = x[i] * k; q[i] = (int8_t)(int)(f + (f >= 0 ? 0.5f : -0.5f)); }
#endif
  }
}
// y[t] (+)= W xq[t] + b, four output rows at a time (they and the inputs stay in the cache)
static void linear(const Lin *l, const int8_t *xq, const float *s, int T, float *y, int add) {
  int out = l->out, in = l->in; int32_t r[4];
  for (int o = 0; o < out; o += 4) {
    const int8_t *w = l->w + (size_t)o * in; const float *sc = l->scale + o, *b = l->bias + o;
    for (int t = 0; t < T; t++) {
      dot4(w, in, xq + (size_t)t * in, in, r); float *yo = y + (size_t)t * out + o, st = s[t];
      if (add) { yo[0] += r[0] * (sc[0] * st) + b[0]; yo[1] += r[1] * (sc[1] * st) + b[1]; yo[2] += r[2] * (sc[2] * st) + b[2]; yo[3] += r[3] * (sc[3] * st) + b[3]; }
      else { yo[0] = r[0] * (sc[0] * st) + b[0]; yo[1] = r[1] * (sc[1] * st) + b[1]; yo[2] = r[2] * (sc[2] * st) + b[2]; yo[3] = r[3] * (sc[3] * st) + b[3]; }
    }
  }
}
static void norm(const Norm *n, const float *x, int T, int d, float *y) {
  for (int t = 0; t < T; t++, x += d, y += d) {
#ifdef HAVE_VEC                                                            // d is a multiple of 16
    f4 a = F_SET(0), v = F_SET(0); for (int i = 0; i < d; i += 4) a = F_ADD(a, F_LOAD(x + i)); float mean = f_sum(a) / d; f4 mv = F_SET(mean);
    for (int i = 0; i < d; i += 4) { f4 c = F_SUB(F_LOAD(x + i), mv); v = F_ADD(v, F_MUL(c, c)); }
    float r = 1.0f / __builtin_sqrtf(f_sum(v) / d + 1e-5f); f4 rv = F_SET(r);
    for (int i = 0; i < d; i += 4) F_STORE(y + i, F_ADD(F_MUL(F_MUL(F_SUB(F_LOAD(x + i), mv), rv), F_LOAD(n->g + i)), F_LOAD(n->b + i)));
#else
    float mean = 0, var = 0; for (int i = 0; i < d; i++) mean += x[i]; mean /= d;
    for (int i = 0; i < d; i++) { float c = x[i] - mean; var += c * c; }
    float r = 1.0f / __builtin_sqrtf(var / d + 1e-5f); for (int i = 0; i < d; i++) y[i] = (x[i] - mean) * r * n->g[i] + n->b[i];
#endif
  }
}
// out[Tq x d] = attention of the queries over Tk keys and values, head by head
static void attend(const float *q, int Tq, const float *k, const float *v, int Tk, float *out, float *p) {
  int d = M.d, h = M.h, dh = d / h; float is = 1.0f / __builtin_sqrtf((float)dh);
  for (int t = 0; t < Tq; t++) for (int a = 0; a < h; a++) {
    const float *qh = q + (size_t)t * d + a * dh; float *o = out + (size_t)t * d + a * dh, max = -1e30f, sum = 0;
    for (int j = 0; j < Tk; j++) { p[j] = dotf(qh, k + (size_t)j * d + a * dh, dh) * is; if (p[j] > max) max = p[j]; }
    for (int j = 0; j < Tk; j++) { p[j] = (float)d_exp((double)(p[j] - max)); sum += p[j]; }
    for (int i = 0; i < dh; i++) o[i] = 0;
    for (int j = 0; j < Tk; j++) { const float *vh = v + (size_t)j * d + a * dh; float w = p[j] / sum; for (int i = 0; i < dh; i++) o[i] += w * vh[i]; }
  }
}
static void embed(int tok, int pos, float *x) {
  const int8_t *e = M.emb.w + (size_t)tok * M.d; const float *pe = M.pe + (size_t)pos * M.d; float s = M.emb.scale[tok] * __builtin_sqrtf((float)M.d);
  for (int i = 0; i < M.d; i++) x[i] = e[i] * s + pe[i];
}
// x += b(relu(a(norm(x))))
static void ffn(const Norm *n, const Lin *a, const Lin *b, float *x, int T, float *y, float *hid, int8_t *xq, float *s) {
  norm(n, x, T, M.d, y); quantize(y, T, M.d, xq, s); linear(a, xq, s, T, hid, 0);
  size_t m = (size_t)T * a->out;
#ifdef HAVE_VEC
  f4 z = F_SET(0); for (size_t i = 0; i < m; i += 4) F_STORE(hid + i, F_MAX(F_LOAD(hid + i), z));
#else
  for (size_t i = 0; i < m; i++) if (hid[i] < 0) hid[i] = 0;
#endif
  quantize(hid, T, a->out, xq, s); linear(b, xq, s, T, x, 1);
}

typedef struct { float *y, *q, *k, *v, *a, *hid, *p, *s; int8_t *xq; } Work;
static int work(Work *w, int T) {
  size_t n = (size_t)T * M.d * sizeof(float);
  w->y = salloc(n); w->q = salloc(n); w->k = salloc(n); w->v = salloc(n); w->a = salloc(n); w->hid = salloc((size_t)T * M.wide * sizeof(float));
  w->p = salloc((MAX_SRC + MAX_OUT) * sizeof(float)); w->s = salloc(T * sizeof(float)); w->xq = salloc((size_t)T * M.wide);
  return w->y && w->q && w->k && w->v && w->a && w->hid && w->p && w->s && w->xq;
}

// source ids -> for every decoder layer the keys and values its cross-attention reads (ck[l], cv[l]: S x d)
static int encode(int S, float **ck, float **cv) {
  int d = M.d; Work w; float *x = salloc((size_t)S * d * sizeof(float)); if (!x || !work(&w, S)) return 0;
  for (int t = 0; t < S; t++) embed(SRC[t], t, x + (size_t)t * d);
  for (int i = 0; i < M.nenc; i++) { const EncLayer *l = &M.enc[i];
    norm(&l->n1, x, S, d, w.y); quantize(w.y, S, d, w.xq, w.s);
    linear(&l->att.q, w.xq, w.s, S, w.q, 0); linear(&l->att.k, w.xq, w.s, S, w.k, 0); linear(&l->att.v, w.xq, w.s, S, w.v, 0);
    attend(w.q, S, w.k, w.v, S, w.a, w.p); quantize(w.a, S, d, w.xq, w.s); linear(&l->att.o, w.xq, w.s, S, x, 1);
    ffn(&l->n2, &l->a, &l->b, x, S, w.y, w.hid, w.xq, w.s);
  }
  norm(&M.enc_norm, x, S, d, w.y); quantize(w.y, S, d, w.xq, w.s);
  for (int i = 0; i < M.ndec; i++) {
    ck[i] = salloc((size_t)S * d * sizeof(float)); cv[i] = salloc((size_t)S * d * sizeof(float)); if (!ck[i] || !cv[i]) return 0;
    linear(&M.dec[i].cross.k, w.xq, w.s, S, ck[i], 0); linear(&M.dec[i].cross.v, w.xq, w.s, S, cv[i], 0);
  }
  return 1;
}
// One target token in, the scores of the next one out. sk[l], sv[l]: this hypothesis's own keys and values so far; row pos is added.
static void step(int tok, int pos, int S, float **ck, float **cv, float **sk, float **sv, Work *w, float *x, float *logits) {
  int d = M.d; embed(tok, pos, x);
  for (int i = 0; i < M.ndec; i++) { const DecLayer *l = &M.dec[i];
    norm(&l->n1, x, 1, d, w->y); quantize(w->y, 1, d, w->xq, w->s);
    linear(&l->att.q, w->xq, w->s, 1, w->q, 0); linear(&l->att.k, w->xq, w->s, 1, sk[i] + (size_t)pos * d, 0); linear(&l->att.v, w->xq, w->s, 1, sv[i] + (size_t)pos * d, 0);
    attend(w->q, 1, sk[i], sv[i], pos + 1, w->a, w->p); quantize(w->a, 1, d, w->xq, w->s); linear(&l->att.o, w->xq, w->s, 1, x, 1);
    norm(&l->n2, x, 1, d, w->y); quantize(w->y, 1, d, w->xq, w->s); linear(&l->cross.q, w->xq, w->s, 1, w->q, 0);
    attend(w->q, 1, ck[i], cv[i], S, w->a, w->p); quantize(w->a, 1, d, w->xq, w->s); linear(&l->cross.o, w->xq, w->s, 1, x, 1);
    ffn(&l->n3, &l->a, &l->b, x, 1, w->y, w->hid, w->xq, w->s);
  }
  norm(&M.dec_norm, x, 1, d, w->y); quantize(w->y, 1, d, w->xq, w->s); linear(&M.emb, w->xq, w->s, 1, logits, 0);
}

// ---------------------------------------------------------------- search
typedef struct { int32_t *tok; int len, last; double score; float *sk[MAX_LAYERS], *sv[MAX_LAYERS]; } Hyp;
typedef struct { int parent, tok; double score; } Cand;

static int translate(int S, int B, int limit) {
  int d = M.d, V = M.V, L = M.ndec; float *ck[MAX_LAYERS], *cv[MAX_LAYERS]; Work w;
  if (!encode(S, ck, cv) || !work(&w, 1)) return -1;
  float *x = salloc(d * sizeof(float)), *logits = salloc(V * sizeof(float)); if (!x || !logits) return -1;
  Hyp hyp[2][MAX_BEAM]; size_t rows = (size_t)limit * d * sizeof(float);
  for (int s = 0; s < (B > 1 ? 2 : 1); s++) for (int b = 0; b < B; b++) {
    Hyp *h = &hyp[s][b]; h->tok = salloc(limit * sizeof(int32_t)); if (!h->tok) return -1;
    for (int l = 0; l < L; l++) { h->sk[l] = salloc(rows); h->sv[l] = salloc(rows); if (!h->sk[l] || !h->sv[l]) return -1; }
  }
  if (B == 1) {                                                            // greedy
    Hyp *h = &hyp[0][0]; int tok = BOS, n = 0;
    for (int pos = 0; pos < limit; pos++) {
      step(tok, pos, S, ck, cv, h->sk, h->sv, &w, x, logits); float top = vmax(logits, V); int best = 0; while (best < V - 1 && logits[best] != top) best++;
      if (best == EOS) break; OUT[n++] = tok = best;
    }
    return n;
  }
  // Beam search. A finished hypothesis is scored by its log probability per token (EOS counted); the search stops when B have finished.
  int32_t *dtok = salloc((size_t)2 * B * limit * sizeof(int32_t)); int dlen[2 * MAX_BEAM], dn = 0; double dscore[2 * MAX_BEAM]; if (!dtok) return -1;
  Cand cand[MAX_BEAM * MAX_BEAM]; int cur = 0, live = 1; hyp[0][0].len = 0; hyp[0][0].last = BOS; hyp[0][0].score = 0;
  for (int pos = 0; pos < limit && live && dn < B; pos++) {
    int cn = 0;
    for (int b = 0; b < live; b++) { Hyp *h = &hyp[cur][b];
      step(h->last, pos, S, ck, cv, h->sk, h->sv, &w, x, logits);
      float max = vmax(logits, V);
#ifdef HAVE_VEC
      f4 sv = F_SET(0), mx = F_SET(max); for (int i = 0; i < V; i += 4) sv = F_ADD(sv, f_exp(F_SUB(F_LOAD(logits + i), mx))); double sum = f_sum(sv);
#else
      double sum = 0; for (int i = 0; i < V; i++) sum += d_exp((double)logits[i] - max);
#endif
      double lse = max + d_log(sum); int top[MAX_BEAM], tn = 0;
      for (int i = 0; i < V; i++) if (tn < B || logits[i] > logits[top[tn - 1]]) {           // the B best tokens, best first
        int j = tn < B ? tn++ : B - 1; while (j > 0 && logits[i] > logits[top[j - 1]]) { top[j] = top[j - 1]; j--; } top[j] = i; }
      for (int j = 0; j < tn; j++) { Cand c = { b, top[j], h->score + logits[top[j]] - lse }; int k = cn++;     // all candidates, best first
        while (k > 0 && c.score > cand[k - 1].score) { cand[k] = cand[k - 1]; k--; } cand[k] = c; }
    }
    int nl = 0;
    for (int j = 0; j < cn && j < B; j++) { Cand *c = &cand[j]; Hyp *p = &hyp[cur][c->parent];
      if (c->tok == EOS) { memcpy(dtok + (size_t)dn * limit, p->tok, p->len * sizeof(int32_t)); dlen[dn] = p->len; dscore[dn++] = c->score / (p->len + 1); continue; }
      Hyp *n = &hyp[cur ^ 1][nl++]; memcpy(n->tok, p->tok, p->len * sizeof(int32_t)); n->tok[p->len] = c->tok; n->len = p->len + 1; n->last = c->tok; n->score = c->score;
      for (int l = 0; l < L; l++) { memcpy(n->sk[l], p->sk[l], (size_t)(pos + 1) * d * sizeof(float)); memcpy(n->sv[l], p->sv[l], (size_t)(pos + 1) * d * sizeof(float)); }
    }
    cur ^= 1; live = nl;
  }
  const int32_t *best = hyp[cur][0].tok; int n = live ? hyp[cur][0].len : 0;                    // nothing finished: the best unfinished one
  if (dn) { int k = 0; for (int i = 1; i < dn; i++) if (dscore[i] > dscore[k]) k = i; best = dtok + (size_t)k * limit; n = dlen[k]; }
  memcpy(OUT, best, n * sizeof(int32_t)); return n;
}

EXPORT(at_translate) int at_translate(int n, int beam, int limit) {
  if (!M.ready || n < 1 || n > MAX_SRC || n > M.max_len) return -1;
  for (int i = 0; i < n; i++) if (SRC[i] < 0 || SRC[i] >= M.V) return -1;
  if (beam < 1) beam = 1; if (beam > MAX_BEAM) beam = MAX_BEAM; if (limit < 1) limit = 1; if (limit > MAX_OUT) limit = MAX_OUT;
  scratch_begin(); int r = translate(n, beam, limit); scratch_end(); return r;
}
