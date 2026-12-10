// SPDX-License-Identifier: Apache-2.0
// OCP MXFP4 (E2M1 + UE8M0) ungated ReLU^2 expert kernels for Amazon Ergo 1.1T.
// Supports runtime-dispatched AVX-512 (EPYC 9655 Zen 5), AVX2+FMA, and scalar reference.
//
// Exact Ergo expert math (verified against Amazon-FMR/Ergo & ergo_exlr8_ep8_sm89.cu):
//   h[0..4095]   = W_up[4096, 8192] @ x_bf16[8192]
//   a[0..4095]   = bf16_round(max(h, 0)^2)
//   y[0..8191]   = bf16_round(W_dn[8192, 4096] @ a[4096])
// Per-expert RMSNorm (expert_output_norm.scale) and router weighting stay on GPU
// in exlr8_ep8_local_finalize_bf16 so hot and cold routes share identical finalize math.
#pragma once

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace ergo_cpu {

struct Mxfp4Luts {
    float e2m1[16];
    float ue8m0[256];

    Mxfp4Luts() {
        static constexpr float kE2M1[16] = {
             0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
        };
        for (int i = 0; i < 16; ++i) e2m1[i] = kE2M1[i];
        for (int s = 0; s < 255; ++s) ue8m0[s] = ldexpf(1.0f, s - 127);
        ue8m0[255] = 0.0f;
    }
};

inline const Mxfp4Luts& mxfp4_luts() {
    static const Mxfp4Luts kLuts;
    return kLuts;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    // Preserve NaN payload cleanly, RNE otherwise.
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float bf16_round_f32(float f) {
    return bf16_to_f32(f32_to_bf16_rne(f));
}

// Deinterleave BF16 input vector x[K] into even[K/2] and odd[K/2] FP32 arrays
// so MXFP4 nibble extraction (lo=even, hi=odd) needs zero inner-loop shuffles.
static inline void deinterleave_bf16_to_f32(
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ x_even,
    float* __restrict__ x_odd,
    uint32_t K
) {
    const uint32_t half = K >> 1;
    for (uint32_t i = 0; i < half; ++i) {
        x_even[i] = bf16_to_f32(x_bf16[2u * i]);
        x_odd[i]  = bf16_to_f32(x_bf16[2u * i + 1u]);
    }
}

static inline void deinterleave_f32_relu2_bf16(
    const float* __restrict__ h_f32,
    float* __restrict__ a_even,
    float* __restrict__ a_odd,
    uint32_t K
) {
    const uint32_t half = K >> 1;
    for (uint32_t i = 0; i < half; ++i) {
        float v0 = h_f32[2u * i];
        float v1 = h_f32[2u * i + 1u];
        v0 = v0 > 0.0f ? bf16_round_f32(v0 * v0) : 0.0f;
        v1 = v1 > 0.0f ? bf16_round_f32(v1 * v1) : 0.0f;
        a_even[i] = v0;
        a_odd[i]  = v1;
    }
}

// ---------------------------------------------------------------------------
// Scalar reference kernel (for exact self-testing / verification)
// Computes y[m, row_begin..row_end) = W_mxfp4[row_begin..row_end, 0..K) @ x[m, 0..K)
// ---------------------------------------------------------------------------
static inline void mxfp4_gemm_rows_scalar(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_s,
    const float* const* __restrict__ x_even_ptrs,
    const float* const* __restrict__ x_odd_ptrs,
    float* const* __restrict__ y_ptrs,
    uint32_t M,
    uint32_t row_begin,
    uint32_t row_end,
    uint32_t K
) {
    const auto& luts = mxfp4_luts();
    const uint32_t half_K = K >> 1;
    const uint32_t n_blocks = K >> 5;
    for (uint32_t r = row_begin; r < row_end; ++r) {
        const uint8_t* rq = w_q + static_cast<size_t>(r) * half_K;
        const uint8_t* rs = w_s + static_cast<size_t>(r) * n_blocks;
        for (uint32_t m = 0; m < M; ++m) {
            const float* xe = x_even_ptrs[m];
            const float* xo = x_odd_ptrs[m];
            float acc = 0.0f;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                const float sc = luts.ue8m0[rs[b]];
                const uint8_t* bq = rq + b * 16u;
                const float* bxe = xe + b * 16u;
                const float* bxo = xo + b * 16u;
                float bsum = 0.0f;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint8_t byte = bq[j];
                    bsum += luts.e2m1[byte & 0x0Fu] * bxe[j] + luts.e2m1[byte >> 4] * bxo[j];
                }
                acc += bsum * sc;
            }
            y_ptrs[m][r] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// AVX-512 kernel (EPYC 9655 Zen 5 full-width 512-bit FMA + 1-cycle vpermps LUT)
// Processes strips of up to 4 tokens per weight load so 34 MiB DDR5 reads are
// reused across tokens sharing the same cold expert.
// ---------------------------------------------------------------------------
__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
static void mxfp4_gemm_rows_avx512(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_s,
    const float* const* __restrict__ x_even_ptrs,
    const float* const* __restrict__ x_odd_ptrs,
    float* const* __restrict__ y_ptrs,
    uint32_t M,
    uint32_t row_begin,
    uint32_t row_end,
    uint32_t K
) {
    const auto& luts = mxfp4_luts();
    const __m512 lut_zmm = _mm512_loadu_ps(luts.e2m1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const uint32_t half_K = K >> 1;
    const uint32_t n_blocks = K >> 5;

    for (uint32_t m0 = 0; m0 < M; m0 += 4u) {
        const uint32_t mb = (M - m0 < 4u) ? (M - m0) : 4u;
        if (mb == 1u) {
            const float* xe0 = x_even_ptrs[m0];
            const float* xo0 = x_odd_ptrs[m0];
            float* y0 = y_ptrs[m0];
            for (uint32_t r = row_begin; r < row_end; ++r) {
                const uint8_t* rq = w_q + static_cast<size_t>(r) * half_K;
                const uint8_t* rs = w_s + static_cast<size_t>(r) * n_blocks;
                __m512 acc0 = _mm512_setzero_ps();
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rq + b * 16u));
                    const __m512i ie = _mm512_cvtepu8_epi32(_mm_and_si128(raw, mask0f));
                    const __m512i io = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                    const __m512 we = _mm512_permutexvar_ps(ie, lut_zmm);
                    const __m512 wo = _mm512_permutexvar_ps(io, lut_zmm);
                    const __m512 sc = _mm512_set1_ps(luts.ue8m0[rs[b]]);
                    __m512 p = _mm512_mul_ps(we, _mm512_loadu_ps(xe0 + b * 16u));
                    p = _mm512_fmadd_ps(wo, _mm512_loadu_ps(xo0 + b * 16u), p);
                    acc0 = _mm512_fmadd_ps(p, sc, acc0);
                }
                y0[r] = _mm512_reduce_add_ps(acc0);
            }
        } else if (mb == 2u) {
            const float* xe0 = x_even_ptrs[m0];     const float* xo0 = x_odd_ptrs[m0];
            const float* xe1 = x_even_ptrs[m0 + 1]; const float* xo1 = x_odd_ptrs[m0 + 1];
            float* y0 = y_ptrs[m0]; float* y1 = y_ptrs[m0 + 1];
            for (uint32_t r = row_begin; r < row_end; ++r) {
                const uint8_t* rq = w_q + static_cast<size_t>(r) * half_K;
                const uint8_t* rs = w_s + static_cast<size_t>(r) * n_blocks;
                __m512 acc0 = _mm512_setzero_ps();
                __m512 acc1 = _mm512_setzero_ps();
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rq + b * 16u));
                    const __m512i ie = _mm512_cvtepu8_epi32(_mm_and_si128(raw, mask0f));
                    const __m512i io = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                    const __m512 we = _mm512_permutexvar_ps(ie, lut_zmm);
                    const __m512 wo = _mm512_permutexvar_ps(io, lut_zmm);
                    const __m512 sc = _mm512_set1_ps(luts.ue8m0[rs[b]]);
                    const uint32_t off = b * 16u;
                    __m512 p0 = _mm512_fmadd_ps(wo, _mm512_loadu_ps(xo0 + off), _mm512_mul_ps(we, _mm512_loadu_ps(xe0 + off)));
                    __m512 p1 = _mm512_fmadd_ps(wo, _mm512_loadu_ps(xo1 + off), _mm512_mul_ps(we, _mm512_loadu_ps(xe1 + off)));
                    acc0 = _mm512_fmadd_ps(p0, sc, acc0);
                    acc1 = _mm512_fmadd_ps(p1, sc, acc1);
                }
                y0[r] = _mm512_reduce_add_ps(acc0);
                y1[r] = _mm512_reduce_add_ps(acc1);
            }
        } else if (mb == 3u) {
            const float* xe0 = x_even_ptrs[m0];     const float* xo0 = x_odd_ptrs[m0];
            const float* xe1 = x_even_ptrs[m0 + 1]; const float* xo1 = x_odd_ptrs[m0 + 1];
            const float* xe2 = x_even_ptrs[m0 + 2]; const float* xo2 = x_odd_ptrs[m0 + 2];
            float* y0 = y_ptrs[m0]; float* y1 = y_ptrs[m0 + 1]; float* y2 = y_ptrs[m0 + 2];
            for (uint32_t r = row_begin; r < row_end; ++r) {
                const uint8_t* rq = w_q + static_cast<size_t>(r) * half_K;
                const uint8_t* rs = w_s + static_cast<size_t>(r) * n_blocks;
                __m512 acc0 = _mm512_setzero_ps();
                __m512 acc1 = _mm512_setzero_ps();
                __m512 acc2 = _mm512_setzero_ps();
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rq + b * 16u));
                    const __m512i ie = _mm512_cvtepu8_epi32(_mm_and_si128(raw, mask0f));
                    const __m512i io = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                    const __m512 we = _mm512_permutexvar_ps(ie, lut_zmm);
                    const __m512 wo = _mm512_permutexvar_ps(io, lut_zmm);
                    const __m512 sc = _mm512_set1_ps(luts.ue8m0[rs[b]]);
                    const uint32_t off = b * 16u;
                    __m512 p0 = _mm512_fmadd_ps(wo, _mm512_loadu_ps(xo0 + off), _mm512_mul_ps(we, _mm512_loadu_ps(xe0 + off)));
                    __m512 p1 = _mm512_fmadd_ps(wo, _mm512_loadu_ps(xo1 + off), _mm512_mul_ps(we, _mm512_loadu_ps(xe1 + off)));
                    __m512 p2 = _mm512_fmadd_ps(wo, _mm512_loadu_ps(xo2 + off), _mm512_mul_ps(we, _mm512_loadu_ps(xe2 + off)));
                    acc0 = _mm512_fmadd_ps(p0, sc, acc0);
                    acc1 = _mm512_fmadd_ps(p1, sc, acc1);
                    acc2 = _mm512_fmadd_ps(p2, sc, acc2);
                }
                y0[r] = _mm512_reduce_add_ps(acc0);
                y1[r] = _mm512_reduce_add_ps(acc1);
                y2[r] = _mm512_reduce_add_ps(acc2);
            }
        } else {
            const float* xe0 = x_even_ptrs[m0];     const float* xo0 = x_odd_ptrs[m0];
            const float* xe1 = x_even_ptrs[m0 + 1]; const float* xo1 = x_odd_ptrs[m0 + 1];
            const float* xe2 = x_even_ptrs[m0 + 2]; const float* xo2 = x_odd_ptrs[m0 + 2];
            const float* xe3 = x_even_ptrs[m0 + 3]; const float* xo3 = x_odd_ptrs[m0 + 3];
            float* y0 = y_ptrs[m0]; float* y1 = y_ptrs[m0 + 1];
            float* y2 = y_ptrs[m0 + 2]; float* y3 = y_ptrs[m0 + 3];
            for (uint32_t r = row_begin; r < row_end; ++r) {
                const uint8_t* rq = w_q + static_cast<size_t>(r) * half_K;
                const uint8_t* rs = w_s + static_cast<size_t>(r) * n_blocks;
                __m512 acc0 = _mm512_setzero_ps();
                __m512 acc1 = _mm512_setzero_ps();
                __m512 acc2 = _mm512_setzero_ps();
                __m512 acc3 = _mm512_setzero_ps();
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rq + b * 16u));
                    const __m512i ie = _mm512_cvtepu8_epi32(_mm_and_si128(raw, mask0f));
                    const __m512i io = _mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                    const __m512 we = _mm512_permutexvar_ps(ie, lut_zmm);
                    const __m512 wo = _mm512_permutexvar_ps(io, lut_zmm);
                    const __m512 sc = _mm512_set1_ps(luts.ue8m0[rs[b]]);
                    const uint32_t off = b * 16u;
                    __m512 p0 = _mm512_fmadd_ps(wo, _mm512_loadu_ps(xo0 + off), _mm512_mul_ps(we, _mm512_loadu_ps(xe0 + off)));
                    __m512 p1 = _mm512_fmadd_ps(wo, _mm512_loadu_ps(xo1 + off), _mm512_mul_ps(we, _mm512_loadu_ps(xe1 + off)));
                    __m512 p2 = _mm512_fmadd_ps(wo, _mm512_loadu_ps(xo2 + off), _mm512_mul_ps(we, _mm512_loadu_ps(xe2 + off)));
                    __m512 p3 = _mm512_fmadd_ps(wo, _mm512_loadu_ps(xo3 + off), _mm512_mul_ps(we, _mm512_loadu_ps(xe3 + off)));
                    acc0 = _mm512_fmadd_ps(p0, sc, acc0);
                    acc1 = _mm512_fmadd_ps(p1, sc, acc1);
                    acc2 = _mm512_fmadd_ps(p2, sc, acc2);
                    acc3 = _mm512_fmadd_ps(p3, sc, acc3);
                }
                y0[r] = _mm512_reduce_add_ps(acc0);
                y1[r] = _mm512_reduce_add_ps(acc1);
                y2[r] = _mm512_reduce_add_ps(acc2);
                y3[r] = _mm512_reduce_add_ps(acc3);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 + FMA kernel (portable fast path for testing on non-AVX512 x86_64)
// Uses vpshufb 16-entry int8 LUT of (2 * E2M1) in [-12, +12], multiplies by
// 0.5 * ue8m0[s] cleanly.
// ---------------------------------------------------------------------------
__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
static void mxfp4_gemm_rows_avx2(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_s,
    const float* const* __restrict__ x_even_ptrs,
    const float* const* __restrict__ x_odd_ptrs,
    float* const* __restrict__ y_ptrs,
    uint32_t M,
    uint32_t row_begin,
    uint32_t row_end,
    uint32_t K
) {
    const auto& luts = mxfp4_luts();
    // 2 * E2M1 exact signed integers in [-12, +12]
    const __m128i lut_i8 = _mm_setr_epi8(
         0,  1,  2,  3,  4,  6,  8, 12,
         0, -1, -2, -3, -4, -6, -8, -12
    );
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const uint32_t half_K = K >> 1;
    const uint32_t n_blocks = K >> 5;

    for (uint32_t m0 = 0; m0 < M; m0 += 2u) {
        const uint32_t mb = (M - m0 < 2u) ? 1u : 2u;
        const float* xe0 = x_even_ptrs[m0];
        const float* xo0 = x_odd_ptrs[m0];
        const float* xe1 = (mb == 2u) ? x_even_ptrs[m0 + 1] : xe0;
        const float* xo1 = (mb == 2u) ? x_odd_ptrs[m0 + 1] : xo0;
        float* y0 = y_ptrs[m0];
        float* y1 = (mb == 2u) ? y_ptrs[m0 + 1] : y0;

        for (uint32_t r = row_begin; r < row_end; ++r) {
            const uint8_t* rq = w_q + static_cast<size_t>(r) * half_K;
            const uint8_t* rs = w_s + static_cast<size_t>(r) * n_blocks;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            for (uint32_t b = 0; b < n_blocks; ++b) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rq + b * 16u));
                const __m128i ev_i8 = _mm_shuffle_epi8(lut_i8, _mm_and_si128(raw, mask0f));
                const __m128i od_i8 = _mm_shuffle_epi8(lut_i8, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                const __m256 we_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ev_i8));
                const __m256 we_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ev_i8, 8)));
                const __m256 wo_lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(od_i8));
                const __m256 wo_hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(od_i8, 8)));
                // Half factor cancels the 2* in lut_i8
                const __m256 sc = _mm256_set1_ps(0.5f * luts.ue8m0[rs[b]]);
                const uint32_t off = b * 16u;

                __m256 p0 = _mm256_mul_ps(we_lo, _mm256_loadu_ps(xe0 + off));
                p0 = _mm256_fmadd_ps(we_hi, _mm256_loadu_ps(xe0 + off + 8u), p0);
                p0 = _mm256_fmadd_ps(wo_lo, _mm256_loadu_ps(xo0 + off), p0);
                p0 = _mm256_fmadd_ps(wo_hi, _mm256_loadu_ps(xo0 + off + 8u), p0);
                acc0 = _mm256_fmadd_ps(p0, sc, acc0);

                if (mb == 2u) {
                    __m256 p1 = _mm256_mul_ps(we_lo, _mm256_loadu_ps(xe1 + off));
                    p1 = _mm256_fmadd_ps(we_hi, _mm256_loadu_ps(xe1 + off + 8u), p1);
                    p1 = _mm256_fmadd_ps(wo_lo, _mm256_loadu_ps(xo1 + off), p1);
                    p1 = _mm256_fmadd_ps(wo_hi, _mm256_loadu_ps(xo1 + off + 8u), p1);
                    acc1 = _mm256_fmadd_ps(p1, sc, acc1);
                }
            }
            y0[r] = hsum256_ps(acc0);
            if (mb == 2u) y1[r] = hsum256_ps(acc1);
        }
    }
}

enum class CpuIsa { Scalar = 0, Avx2 = 1, Avx512 = 2 };

static inline CpuIsa detect_cpu_isa() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("fma")) {
        return CpuIsa::Avx512;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return CpuIsa::Avx2;
    }
#endif
    return CpuIsa::Scalar;
}

static inline const char* isa_name(CpuIsa isa) {
    switch (isa) {
        case CpuIsa::Avx512: return "AVX-512+FMA";
        case CpuIsa::Avx2:   return "AVX2+FMA";
        default:             return "Scalar";
    }
}

static inline void mxfp4_gemm_rows(
    CpuIsa isa,
    const uint8_t* w_q,
    const uint8_t* w_s,
    const float* const* x_even_ptrs,
    const float* const* x_odd_ptrs,
    float* const* y_ptrs,
    uint32_t M,
    uint32_t row_begin,
    uint32_t row_end,
    uint32_t K
) {
    switch (isa) {
        case CpuIsa::Avx512:
            mxfp4_gemm_rows_avx512(w_q, w_s, x_even_ptrs, x_odd_ptrs, y_ptrs, M, row_begin, row_end, K);
            break;
        case CpuIsa::Avx2:
            mxfp4_gemm_rows_avx2(w_q, w_s, x_even_ptrs, x_odd_ptrs, y_ptrs, M, row_begin, row_end, K);
            break;
        default:
            mxfp4_gemm_rows_scalar(w_q, w_s, x_even_ptrs, x_odd_ptrs, y_ptrs, M, row_begin, row_end, K);
            break;
    }
}

} // namespace ergo_cpu
