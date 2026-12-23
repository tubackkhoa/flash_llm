#pragma once
#include <immintrin.h>
#include <cmath>
#include <cstdint>

// 4-lane compatibility layer matching the NEON names used by dora.cpp.
using float32x4_t = __m128;
using int32x4_t = __m128i;
using uint32x4_t = __m128i;
using int8x16_t = __m128i;

struct float32x4x2_t {
    float32x4_t val[2];
};

inline float32x4_t vdupq_n_f32(float x) { return _mm_set1_ps(x); }
inline int32x4_t vdupq_n_s32(int32_t x) { return _mm_set1_epi32(x); }
inline float32x4_t vld1q_f32(const float* p) { return _mm_loadu_ps(p); }
inline void vst1q_f32(float* p, float32x4_t v) { _mm_storeu_ps(p, v); }
inline int8x16_t vld1q_s8(const int8_t* p) { return _mm_loadu_si128((const __m128i*)p); }
inline void vst1q_s8(int8_t* p, int8x16_t v) { _mm_storeu_si128((__m128i*)p, v); }

inline float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) { return _mm_add_ps(a, b); }
inline float32x4_t vsubq_f32(float32x4_t a, float32x4_t b) { return _mm_sub_ps(a, b); }
inline float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) { return _mm_mul_ps(a, b); }
inline float32x4_t vmulq_n_f32(float32x4_t a, float x) { return _mm_mul_ps(a, _mm_set1_ps(x)); }
inline float32x4_t vdivq_f32(float32x4_t a, float32x4_t b) { return _mm_div_ps(a, b); }
inline float32x4_t vmaxq_f32(float32x4_t a, float32x4_t b) { return _mm_max_ps(a, b); }
inline float32x4_t vminq_f32(float32x4_t a, float32x4_t b) { return _mm_min_ps(a, b); }
inline float32x4_t vabsq_f32(float32x4_t a) {
    return _mm_andnot_ps(_mm_set1_ps(-0.0f), a);
}
inline float32x4_t vnegq_f32(float32x4_t a) { return _mm_xor_ps(a, _mm_set1_ps(-0.0f)); }
inline int32x4_t vaddq_s32(int32x4_t a, int32x4_t b) { return _mm_add_epi32(a, b); }
inline int32x4_t vshlq_n_s32(int32x4_t a, int n) { return _mm_slli_epi32(a, n); }
inline uint32x4_t vorrq_u32(uint32x4_t a, uint32x4_t b) { return _mm_or_si128(a, b); }
inline float32x4_t vreinterpretq_f32_s32(int32x4_t a) { return _mm_castsi128_ps(a); }

// NEON FMA names are a + b*c, with fms being a - b*c.
inline float32x4_t vfmaq_f32(float32x4_t a, float32x4_t b, float32x4_t c) {
    return _mm_fmadd_ps(b, c, a);
}
inline float32x4_t vfmaq_n_f32(float32x4_t a, float32x4_t b, float x) {
    return _mm_fmadd_ps(b, _mm_set1_ps(x), a);
}
inline float32x4_t vfmsq_f32(float32x4_t a, float32x4_t b, float32x4_t c) {
    return _mm_fnmadd_ps(b, c, a);
}
inline float32x4_t vfmsq_n_f32(float32x4_t a, float32x4_t b, float x) {
    return _mm_fnmadd_ps(b, _mm_set1_ps(x), a);
}
inline float32x4_t vfmaq_laneq_f32(float32x4_t a, float32x4_t b, float32x4_t v, int lane) {
    __m128 q;
    switch (lane) {
        case 1: q = _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 1, 1, 1)); break;
        case 2: q = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 2, 2, 2)); break;
        case 3: q = _mm_shuffle_ps(v, v, _MM_SHUFFLE(3, 3, 3, 3)); break;
        default: q = _mm_shuffle_ps(v, v, _MM_SHUFFLE(0, 0, 0, 0)); break;
    }
    return _mm_fmadd_ps(b, q, a);
}

inline int32x4_t vcvtq_s32_f32(float32x4_t a) { return _mm_cvttps_epi32(a); }
inline int32x4_t vcvtnq_s32_f32(float32x4_t a) { return _mm_cvtps_epi32(a); }
inline float32x4_t vcvtq_f32_s32(int32x4_t a) { return _mm_cvtepi32_ps(a); }
inline float32x4_t vrndnq_f32(float32x4_t a) {
    return _mm_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
inline float32x4_t vrndmq_f32(float32x4_t a) {
    return _mm_round_ps(a, _MM_FROUND_FLOOR | _MM_FROUND_NO_EXC);
}
inline float32x4_t vbslq_f32(uint32x4_t mask, float32x4_t a, float32x4_t b) {
    return _mm_blendv_ps(b, a, _mm_castsi128_ps(mask));
}
inline uint32x4_t vcltq_f32(float32x4_t a, float32x4_t b) { return _mm_castps_si128(_mm_cmplt_ps(a, b)); }
inline uint32x4_t vcgtq_f32(float32x4_t a, float32x4_t b) { return _mm_castps_si128(_mm_cmpgt_ps(a, b)); }
inline uint32x4_t vtstq_s32(int32x4_t a, int32x4_t b) {
    const __m128i nz = _mm_and_si128(a, b);
    return _mm_xor_si128(_mm_cmpeq_epi32(nz, _mm_setzero_si128()), _mm_set1_epi32(-1));
}

inline float vaddvq_f32(float32x4_t v) {
    float32x4_t t = _mm_add_ps(v, _mm_movehl_ps(v, v));
    t = _mm_add_ss(t, _mm_shuffle_ps(t, t, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtss_f32(t);
}
inline float vmaxvq_f32(float32x4_t v) {
    float32x4_t t = _mm_max_ps(v, _mm_movehl_ps(v, v));
    t = _mm_max_ss(t, _mm_shuffle_ps(t, t, _MM_SHUFFLE(1, 1, 1, 1)));
    return _mm_cvtss_f32(t);
}
inline uint32_t vmaxvq_u32(uint32x4_t v) {
    __m128i t = _mm_max_epu32(v, _mm_srli_si128(v, 8));
    t = _mm_max_epu32(t, _mm_srli_si128(t, 4));
    return (uint32_t)_mm_cvtsi128_si32(t);
}
inline float32x4_t vpaddq_f32(float32x4_t a, float32x4_t b) { return _mm_hadd_ps(a, b); }

inline float32x4x2_t vld2q_f32(const float* p) {
    const __m128 a = _mm_loadu_ps(p), b = _mm_loadu_ps(p + 4);
    float32x4x2_t r;
    r.val[0] = _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
    r.val[1] = _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
    return r;
}
inline void vst2q_f32(float* p, float32x4x2_t v) {
    _mm_storeu_ps(p, _mm_unpacklo_ps(v.val[0], v.val[1]));
    _mm_storeu_ps(p + 4, _mm_unpackhi_ps(v.val[0], v.val[1]));
}
