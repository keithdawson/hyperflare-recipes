// SPDX-License-Identifier: Apache-2.0
// ExLlamaV3 `mcg` (codebook 1, multiplier 0xCBAC1FED) trellis expert kernels for Amazon Ergo 1.1T
// on the CPU sidecar (Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks, up_proj 2 bpw / down_proj 3 bpw, 4 bpw
// re-quantized layers supported).
//
// Format (exllamav3 quant/exl3_dq.cuh `dq`, quant/codebook.cuh `decode_3inst<1>`, quant/reconstruct.cu):
//   * A matrix W~ [K, N] (y = x @ W~) is stored as trellis[K/16][N/16][16*bits] int16: one 16x16 tile per
//     entry. Each tile is a tail-biting bitstream of 256*bits bits read as little-endian uint32 words, bits
//     MSB-first inside each word.
//   * State t (0..255) is the 16-bit window ending at bit (t+1)*bits (cyclic). Its value is
//         x = idx * 0xCBAC1FED;  x = (x & 0x8FFF8FFF) ^ 0x3B603B60;  w = fp16(x.lo) + fp16(x.hi)  (fp16 RNE add)
//   * State t = lane*8 + j sits at tile row k = 2*(lane&3) + {0,1,8,9}[j&3],
//     column n = 2*((lane>>3) + 4*(j>=4)) + ((lane>>2)&1).
//   * The full linear is y = H128(H128(x * suh) @ W~) * svh, with H128 the orthonormal (1/sqrt(128))
//     natural-order Sylvester Hadamard applied per 128-element block.
//
// Verified against Amazon-FMR/Ergo MXFP4 for real Mia experts (tools: exl3ref/fetch_and_check.py):
//   L6/E37 cos(up)=0.933 (2 bpw), cos(down)=0.978 (3 bpw); patched L5/E200 cos(up)=0.991 (4 bpw);
//   a transposed-tile negative control gives cos=0.06.
//
// CPU layout: each expert half (intermediate split 2048 + 2048, same as the MXFP4 path) stores its tiles
// column-major: tile column c (16 outputs) is n_kt consecutive tiles, so one 128-output block is 8
// contiguous streams. Inside a tile the uint32 words are stored in REVERSE order. That turns the MSB-first
// stream into an LSB-first (little-endian) one with identical window values: state t becomes the 16 bits
// starting at bit (N - (t+1)*bits) mod N, N = 256*bits. A 64-byte gather (vpermt2b) plus one
// vpmultishiftqb then extracts 32 windows at once, and the 32-bit mcg product is formed from 16-bit
// multiplies that directly yield the two fp16 halves.
//
// Groups of 16 states share structure: within group g (states 16g..16g+15) every lane l has
// k = 4*(g&1) + 2*(l>>3) + {0,1,8,9}[l&3] and n = (g>>1) + 8*((l>>2)&1). So one tile needs only two input
// permutations (g even / g odd) and eight accumulators (p = g>>1): output n = p takes lanes {0-3, 8-11}
// of accumulator p and n = p + 8 takes lanes {4-7, 12-15}.
#pragma once

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace ergo_cpu {

static constexpr uint32_t kExl3McgMultiplier = 0xCBAC1FEDu;
static constexpr uint32_t kExl3McgMask       = 0x8FFF8FFFu;
static constexpr uint32_t kExl3McgBias       = 0x3B603B60u;
static constexpr uint32_t kExl3Block         = 128u;   // Hadamard block and CPU output block

// ---------------------------------------------------------------------------
// fp16 helpers (scalar, exact for all finite inputs)
// ---------------------------------------------------------------------------
static inline float exl3_half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {                                   // subnormal: normalize
            int e = -1;
            do { ++e; man <<= 1; } while ((man & 0x400u) == 0);
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t exl3_float_to_half_rne(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t ax = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) return static_cast<uint16_t>(sign | 0x7C00u | (ax > 0x7F800000u ? 0x200u : 0u));
    if (ax >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);            // overflow -> inf
    if (ax < 0x38800000u) {                                                           // subnormal / zero
        if (ax < 0x33000000u) return sign;
        const uint32_t e = ax >> 23;
        const uint32_t m = (ax & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126u - e;                                              // 14..24
        uint32_t half_m = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half_m & 1u))) ++half_m;
        return static_cast<uint16_t>(sign | half_m);
    }
    uint32_t r = ax - 0x38000000u;                                                    // rebias 127 -> 15
    r += 0xFFFu + ((r >> 13) & 1u);
    return static_cast<uint16_t>(sign | (r >> 13));
}

// One mcg codebook value, bit-identical to exllamav3 decode_3inst<1> (fp16 add, round to nearest even).
static inline float exl3_mcg_value(uint32_t idx16) {
    uint32_t x = (idx16 & 0xFFFFu) * kExl3McgMultiplier;
    x = (x & kExl3McgMask) ^ kExl3McgBias;
    const float lo = exl3_half_to_float(static_cast<uint16_t>(x & 0xFFFFu));
    const float hi = exl3_half_to_float(static_cast<uint16_t>(x >> 16));
    return exl3_half_to_float(exl3_float_to_half_rne(lo + hi));   // lo + hi is exact in fp32
}

// ---------------------------------------------------------------------------
// Scalar reference: decode one tile and run the tiled GEMM (independent of the SIMD tables)
// ---------------------------------------------------------------------------
// Little-endian uint32 word `i` of a tile stored as int16 pairs. `cpu_layout` tiles hold the words in
// reverse order (see exl3_repack_columns); this returns the checkpoint's word i either way.
static inline uint32_t exl3_tile_word(const uint16_t* tile, uint32_t i, uint32_t bits, bool cpu_layout) {
    const uint32_t w = cpu_layout ? (8u * bits - 1u - i) : i;
    return static_cast<uint32_t>(tile[2u * w]) | (static_cast<uint32_t>(tile[2u * w + 1u]) << 16);
}

// out[k*16 + n] = W~ tile value at row k (input), column n (output). Bit-by-bit, straight from the
// exllamav3 definition, so it is independent of every SIMD table below.
static inline void exl3_decode_tile_scalar(const uint16_t* tile, uint32_t bits, float* out, bool cpu_layout) {
    const uint32_t nbits = 256u * bits;
    for (uint32_t t = 0; t < 256u; ++t) {
        const uint32_t b0 = (t * bits + bits + nbits - 16u) % nbits;
        uint32_t idx = 0;
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint32_t b = (b0 + i) % nbits;
            const uint32_t bit = (exl3_tile_word(tile, b >> 5, bits, cpu_layout) >> (31u - (b & 31u))) & 1u;
            idx = (idx << 1) | bit;
        }
        const uint32_t lane = t >> 3, j = t & 7u;
        static constexpr uint32_t kRowOff[4] = {0u, 1u, 8u, 9u};
        const uint32_t k = 2u * (lane & 3u) + kRowOff[j & 3u];
        const uint32_t n = 2u * ((lane >> 3) + (j >= 4u ? 4u : 0u)) + ((lane >> 2) & 1u);
        out[k * 16u + n] = exl3_mcg_value(idx);
    }
}

// Column-major tile layout: column c (0..n_cols) is n_kt consecutive tiles of 16*bits uint16.
// y[m][c*16 + n] = sum_k x[m][k] * W~[k][c*16 + n] for c in [col_begin, col_end).
static inline void exl3_gemm_cols_scalar(
    const uint16_t* cols, uint32_t bits, uint32_t n_kt,
    const float* const* x, float* const* y, uint32_t M,
    uint32_t col_begin, uint32_t col_end, bool cpu_layout = true
) {
    const size_t tile_u16 = 16u * bits;
    float w[256];
    for (uint32_t c = col_begin; c < col_end; ++c) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < 16u; ++n) y[m][c * 16u + n] = 0.0f;
        }
        for (uint32_t kt = 0; kt < n_kt; ++kt) {
            exl3_decode_tile_scalar(cols + (static_cast<size_t>(c) * n_kt + kt) * tile_u16, bits, w, cpu_layout);
            for (uint32_t m = 0; m < M; ++m) {
                const float* xk = x[m] + kt * 16u;
                float* yc = y[m] + c * 16u;
                for (uint32_t k = 0; k < 16u; ++k) {
                    const float xv = xk[k];
                    for (uint32_t n = 0; n < 16u; ++n) yc[n] += xv * w[k * 16u + n];
                }
            }
        }
    }
}

// Orthonormal natural-order Sylvester Hadamard on one 128-element block (matches exlr8_fwht128_contig4).
static inline void exl3_fwht128(float* v) {
    for (uint32_t h = 1; h < kExl3Block; h <<= 1) {
        for (uint32_t i = 0; i < kExl3Block; i += 2u * h) {
            for (uint32_t j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const float inv = 0.08838834764831845f;
    for (uint32_t i = 0; i < kExl3Block; ++i) v[i] *= inv;
}

// ---------------------------------------------------------------------------
// Repack checkpoint trellis [K16][N16][16*bits] into the CPU column-major sub-matrix for
// kt in [kt0, kt1) and nt in [nt0, nt1): dst[(nt - nt0)][(kt - kt0)][16*bits], uint32 words reversed.
// ---------------------------------------------------------------------------
static inline void exl3_repack_columns(
    const uint16_t* src, uint32_t n16_total, uint32_t bits,
    uint32_t kt0, uint32_t kt1, uint32_t nt0, uint32_t nt1, uint16_t* dst
) {
    const size_t tile_u16 = 16u * bits;
    const uint32_t words = 8u * bits;
    const uint32_t n_kt = kt1 - kt0;
    for (uint32_t nt = nt0; nt < nt1; ++nt) {
        for (uint32_t kt = kt0; kt < kt1; ++kt) {
            const uint16_t* s = src + (static_cast<size_t>(kt) * n16_total + nt) * tile_u16;
            uint16_t* d = dst + (static_cast<size_t>(nt - nt0) * n_kt + (kt - kt0)) * tile_u16;
            for (uint32_t w = 0; w < words; ++w) {
                d[2u * w]      = s[2u * (words - 1u - w)];
                d[2u * w + 1u] = s[2u * (words - 1u - w) + 1u];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AVX-512 (F + BW + DQ + VBMI) kernel for EPYC 9655 / Zen 4-5 / Ice Lake+
// ---------------------------------------------------------------------------
struct alignas(64) Exl3PairTable {
    uint8_t gather[8][64];   // per 32-state pair q: vpermt2b byte indices (8 qwords x 8 source bytes)
    uint8_t shift[8][64];    // per q: vpmultishiftqb bit offsets ([lo, hi] byte of 4 windows per qword)
};

struct alignas(64) Exl3Tables {
    Exl3PairTable bits[5];     // indexed by bits (2..4 used)
    uint32_t kperm[2][16];     // input-row permutation for even / odd groups

    Exl3Tables() {
        memset(this, 0, sizeof(*this));
        for (uint32_t b = 2; b <= 4; ++b) {
            const uint32_t nbits = 256u * b, nbytes = nbits / 8u;
            auto start = [&](uint32_t t) { return (nbits - ((t + 1u) * b) % nbits) % nbits; };
            for (uint32_t q = 0; q < 8u; ++q) {
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint32_t t0 = 32u * q + 4u * j;
                    const uint32_t lowest = start(t0 + 3u);                  // starts fall by `b` per state
                    const uint32_t s0 = lowest >> 3;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        bits[b].gather[q][8u * j + i] = static_cast<uint8_t>((s0 + i) % nbytes);
                    }
                    for (uint32_t s = 0; s < 4u; ++s) {
                        const uint32_t off = (lowest & 7u) + (3u - s) * b;   // bit offset of window t0+s
                        bits[b].shift[q][8u * j + 2u * s]      = static_cast<uint8_t>(off);
                        bits[b].shift[q][8u * j + 2u * s + 1u] = static_cast<uint8_t>(off + 8u);
                    }
                }
            }
        }
        static constexpr uint32_t kRowOff[4] = {0u, 1u, 8u, 9u};
        for (uint32_t par = 0; par < 2u; ++par) {
            for (uint32_t l = 0; l < 16u; ++l) {
                kperm[par][l] = 4u * par + 2u * (l >> 3) + kRowOff[l & 3u];
            }
        }
    }
};

inline const Exl3Tables& exl3_tables() {
    static const Exl3Tables kTables;
    return kTables;
}

#define EXL3_AVX512_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512dq,fma,f16c")))

// Software prefetch distance in tiles along a column stream (each tile = 32*bits bytes, decoded in
// ~10-15 ns on Zen 5): far enough ahead to cover DRAM latency when weights stream from RAM.
#ifndef EXL3_PREFETCH_TILES
#define EXL3_PREFETCH_TILES 32
#endif

// Decode the 32 states of pair q (groups 2q and 2q+1) from the tile bytes (t0 = bytes 0..63,
// t1 = bytes 64..127). Returns fp32 weights of group 2q in `even` and group 2q+1 in `odd`.
template <bool kExactF16>
EXL3_AVX512_TARGET static inline void exl3_decode_pair_avx512(
    __m512i t0, __m512i t1, const Exl3PairTable& tb, uint32_t q, __m512& even, __m512& odd
) {
    const __m512i src = _mm512_permutex2var_epi8(t0, _mm512_load_si512(tb.gather[q]), t1);
    const __m512i idx = _mm512_multishift_epi64_epi8(_mm512_load_si512(tb.shift[q]), src);  // 32 windows
    // x = idx * 0xCBAC1FED (mod 2^32) as two 16-bit halves: lo = lo16(idx*0x1FED),
    // hi = hi16(idx*0x1FED) + lo16(idx*0xCBAC)
    const __m512i clo = _mm512_set1_epi16(static_cast<short>(0x1FED));
    const __m512i chi = _mm512_set1_epi16(static_cast<short>(0xCBAC));
    __m512i lo = _mm512_mullo_epi16(idx, clo);
    __m512i hi = _mm512_add_epi16(_mm512_mulhi_epu16(idx, clo), _mm512_mullo_epi16(idx, chi));
    const __m512i mask = _mm512_set1_epi32(static_cast<int>(kExl3McgMask));
    const __m512i bias = _mm512_set1_epi32(static_cast<int>(kExl3McgBias));
    lo = _mm512_ternarylogic_epi32(lo, mask, bias, 0x6A);          // (x & 0x8FFF) ^ 0x3B60 per half
    hi = _mm512_ternarylogic_epi32(hi, mask, bias, 0x6A);
    __m512 ve = _mm512_add_ps(_mm512_cvtph_ps(_mm512_castsi512_si256(lo)),
                              _mm512_cvtph_ps(_mm512_castsi512_si256(hi)));
    __m512 vo = _mm512_add_ps(_mm512_cvtph_ps(_mm512_extracti64x4_epi64(lo, 1)),
                              _mm512_cvtph_ps(_mm512_extracti64x4_epi64(hi, 1)));
    if constexpr (kExactF16) {                                     // fp16 RNE of the sum, as exllamav3
        ve = _mm512_cvtph_ps(_mm512_cvtps_ph(ve, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        vo = _mm512_cvtph_ps(_mm512_cvtps_ph(vo, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
    even = ve;
    odd = vo;
}

// One tile column (16 outputs) over n_kt tiles for MB (1 or 2) tokens; accumulators live in registers.
template <uint32_t BITS, uint32_t MB, bool kExactF16>
EXL3_AVX512_TARGET static void exl3_column_avx512(
    const uint16_t* col, uint32_t n_kt, const float* const* x, float* const* y
) {
    static_assert(BITS >= 2 && BITS <= 4, "EXL3 CPU path supports 2, 3 and 4 bpw");
    static_assert(MB == 1 || MB == 2, "register accumulators for 1 or 2 tokens");
    constexpr uint32_t kTileBytes = 32u * BITS;           // 64, 96, 128
    const Exl3Tables& T = exl3_tables();
    const Exl3PairTable& tb = T.bits[BITS];
    const __m512i kperm_e = _mm512_loadu_si512(T.kperm[0]);
    const __m512i kperm_o = _mm512_loadu_si512(T.kperm[1]);
    const __mmask64 t1_mask = (kTileBytes > 64u) ? (~0ull >> ((128u - kTileBytes) & 63u)) : 0ull;

    __m512 acc[MB][8];
    for (uint32_t m = 0; m < MB; ++m) {
        for (uint32_t p = 0; p < 8u; ++p) acc[m][p] = _mm512_setzero_ps();
    }

    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(col);
    for (uint32_t kt = 0; kt < n_kt; ++kt) {
        const uint8_t* tp = bytes + static_cast<size_t>(kt) * kTileBytes;
        _mm_prefetch(reinterpret_cast<const char*>(tp) + EXL3_PREFETCH_TILES * kTileBytes, _MM_HINT_T0);
        if constexpr (kTileBytes > 64u) {
            _mm_prefetch(reinterpret_cast<const char*>(tp) + EXL3_PREFETCH_TILES * kTileBytes + 64, _MM_HINT_T0);
        }
        const __m512i t0 = _mm512_loadu_si512(tp);
        const __m512i t1 = (kTileBytes > 64u) ? _mm512_maskz_loadu_epi8(t1_mask, tp + 64) : _mm512_setzero_si512();
        __m512 xe[MB], xo[MB];
        for (uint32_t m = 0; m < MB; ++m) {
            const __m512 xr = _mm512_loadu_ps(x[m] + kt * 16u);
            xe[m] = _mm512_permutexvar_ps(kperm_e, xr);
            xo[m] = _mm512_permutexvar_ps(kperm_o, xr);
        }
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8u; ++q) {
            __m512 ve, vo;
            exl3_decode_pair_avx512<kExactF16>(t0, t1, tb, q, ve, vo);
            for (uint32_t m = 0; m < MB; ++m) {
                acc[m][q] = _mm512_fmadd_ps(ve, xe[m], acc[m][q]);
                acc[m][q] = _mm512_fmadd_ps(vo, xo[m], acc[m][q]);
            }
        }
    }

    // Lanes {0-3, 8-11} of accumulator p belong to output p, lanes {4-7, 12-15} to output p + 8.
    const __mmask16 lo_lanes = 0x0F0F;
    for (uint32_t m = 0; m < MB; ++m) {
        for (uint32_t p = 0; p < 8u; ++p) {
            y[m][p]      = _mm512_mask_reduce_add_ps(lo_lanes, acc[m][p]);
            y[m][p + 8u] = _mm512_mask_reduce_add_ps(static_cast<__mmask16>(~lo_lanes), acc[m][p]);
        }
    }
}

template <uint32_t BITS, bool kExactF16>
EXL3_AVX512_TARGET static void exl3_gemm_cols_avx512_bits(
    const uint16_t* cols, uint32_t n_kt, const float* const* x, float* const* y, uint32_t M,
    uint32_t col_begin, uint32_t col_end
) {
    const size_t col_u16 = static_cast<size_t>(n_kt) * 16u * BITS;
    for (uint32_t c = col_begin; c < col_end; ++c) {
        const uint16_t* col = cols + c * col_u16;
        for (uint32_t m0 = 0; m0 < M; m0 += 2u) {
            float* yy[2] = {y[m0] + c * 16u, (m0 + 1u < M) ? y[m0 + 1u] + c * 16u : nullptr};
            if (m0 + 1u < M) {
                exl3_column_avx512<BITS, 2, kExactF16>(col, n_kt, x + m0, yy);
            } else {
                exl3_column_avx512<BITS, 1, kExactF16>(col, n_kt, x + m0, yy);
            }
        }
    }
}

static inline bool exl3_cpu_has_avx512_path() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi") &&
           __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

// Dispatch on CPU-layout tiles: SIMD when available (exact fp16 weight rounding unless exact_f16 = false),
// else the scalar reference.
static inline void exl3_gemm_cols(
    bool use_avx512, const uint16_t* cols, uint32_t bits, uint32_t n_kt,
    const float* const* x, float* const* y, uint32_t M, uint32_t col_begin, uint32_t col_end,
    bool exact_f16 = true
) {
    if (!use_avx512) {
        exl3_gemm_cols_scalar(cols, bits, n_kt, x, y, M, col_begin, col_end, true);
        return;
    }
    switch (bits * 2u + (exact_f16 ? 1u : 0u)) {
        case 5: exl3_gemm_cols_avx512_bits<2, true >(cols, n_kt, x, y, M, col_begin, col_end); break;
        case 4: exl3_gemm_cols_avx512_bits<2, false>(cols, n_kt, x, y, M, col_begin, col_end); break;
        case 7: exl3_gemm_cols_avx512_bits<3, true >(cols, n_kt, x, y, M, col_begin, col_end); break;
        case 6: exl3_gemm_cols_avx512_bits<3, false>(cols, n_kt, x, y, M, col_begin, col_end); break;
        case 9: exl3_gemm_cols_avx512_bits<4, true >(cols, n_kt, x, y, M, col_begin, col_end); break;
        case 8: exl3_gemm_cols_avx512_bits<4, false>(cols, n_kt, x, y, M, col_begin, col_end); break;
        default: exl3_gemm_cols_scalar(cols, bits, n_kt, x, y, M, col_begin, col_end, true); break;
    }
}

} // namespace ergo_cpu
