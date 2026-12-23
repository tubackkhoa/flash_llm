#pragma once
#include <cstdint>
#include <cstring>

#if defined(__ARM_NEON)
#include <arm_neon.h>
inline float half_to_f32(uint16_t h) {
    float16_t x;
    memcpy(&x, &h, sizeof h);
    return (float)x;
}
inline uint16_t f32_to_half(float f) {
    float16_t x = (float16_t)f;
    uint16_t h;
    memcpy(&h, &x, sizeof h);
    return h;
}
#elif defined(__F16C__)
#include <immintrin.h>
inline float half_to_f32(uint16_t h) { return _cvtsh_ss(h); }
inline uint16_t f32_to_half(float f) {
    return (uint16_t)_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
#else
// Portable IEEE-754 binary16 fallback for machines without F16C.
inline float half_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, frac = h & 0x3ffu, out;
    if (exp == 0) {
        if (!frac) out = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(frac & 0x400u)) { frac <<= 1; exp--; }
            frac &= 0x3ffu;
            out = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (frac << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &out, sizeof f);
    return f;
}
inline uint16_t f32_to_half(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t frac = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        frac |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | ((frac + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u | (frac ? 0x200u : 0));
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((frac + 0x1000u) >> 13));
}
#endif
