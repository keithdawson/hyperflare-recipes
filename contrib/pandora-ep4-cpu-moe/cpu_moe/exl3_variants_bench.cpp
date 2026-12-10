// Microbenchmark of EXL3 CPU decode variants (desktop Zen 5 stand-in for EPYC 9655).
//   mcg     : shipped kernel (16-bit split multiply, 4x vcvtph2ps + 2x add, fp32 FMA)
//   lutf32  : 65536-entry fp32 table (256 KB) + 2x vgatherdps per 32 weights
//   lutf16  : 65536-entry fp16 table (128 KB) + 2x vpgatherdd + vpmovdw + vcvtph2ps
//   bf16dot : shipped mcg decode, then vcvtne2ps2bf16 + vdpbf16ps (AVX512-BF16) instead of 2 FMAs
//   mul1    : HawkBearPig-style mul1 codebook (x*0x83DCD12D, byte sum) via vpmaddubsw + fp16 trick
// Build: g++ -std=c++20 -O3 -pthread -I<cpu_moe> exl3_variants_bench.cpp
//
// Usage:
//   exl3-variants-bench check                                  correctness of every variant vs scalar reference
//   exl3-variants-bench bench <cache|dram> <cpus> <bits> [seconds] [variants]
//       e.g. bench cache 8 2,3                (one thread: per-core decode speed)
//            bench cache 8,200 2,3 1 mcg,mul1 (one core, both SMT threads; on Pandora cpu N and N+192 are siblings,
//                                              check: cat /sys/devices/system/cpu/cpu8/topology/thread_siblings_list)
//            bench dram 8-95,200-287 2,3 1 mcg,mul1   (whole socket 0 sidecar set, weights streamed from RAM)
//   exl3-variants-bench probe <cpu> <seconds>                  core clock (run it beside a bench on a loaded core's sibling)
// Desktop 9800X3D results (2026-12-09, Docker on WSL2, G weights/s): 1 thread mcg 19.2, mul1 24.0, lutf32/lutf16 4.0,
// bf16dot 18.3 (and 10x the rounding error); clean rerun 2026-12-10 on an idle machine: 7 cores x1 mcg 116 / mul1 146 at
// 5.1 GHz, 7 cores x2 SMT mcg 153 / mul1 189 at ~4.5 GHz, so real SMT gain is ~1.3x. (The "1 core x2 SMT" case scales
// 2.0x because WSL2 schedules the two guest siblings onto different physical cores, so ignore it.)
#include "exl3_kernels.hpp"

#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace ergo_cpu;

#define VAR_TARGET __attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512dq,avx512bf16,fma,f16c")))

alignas(64) static float g_lut_f32[65536];
alignas(64) static uint16_t g_lut_f16[65536 + 64];

static float g_mul1_inv, g_mul1_bias;

static inline uint32_t mul1_bytesum(uint32_t idx) {
    const uint32_t x = (idx & 0xFFFFu) * 0x83DCD12Du;
    return (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
}
static inline float mul1_value_f32(uint32_t idx) { return std::fma(1024.0f + mul1_bytesum(idx), g_mul1_inv, g_mul1_bias); }
static inline float mul1_value_exact(uint32_t idx) {   // exllamav3: __hfma(half(1024+s), k_inv, k_bias), one rounding
    const double v = (1024.0 + mul1_bytesum(idx)) * static_cast<double>(g_mul1_inv) + static_cast<double>(g_mul1_bias);
    return exl3_half_to_float(exl3_float_to_half_rne(static_cast<float>(v)));
}

// Scalar tile decode with an arbitrary codebook (CPU layout, same window/position rules as the shipped one).
template <class F>
static void decode_tile_generic(const uint16_t* tile, uint32_t bits, float* out, F val) {
    const uint32_t nbits = 256u * bits;
    for (uint32_t t = 0; t < 256u; ++t) {
        const uint32_t b0 = (t * bits + bits + nbits - 16u) % nbits;
        uint32_t idx = 0;
        for (uint32_t i = 0; i < 16u; ++i) {
            const uint32_t b = (b0 + i) % nbits;
            idx = (idx << 1) | ((exl3_tile_word(tile, b >> 5, bits, true) >> (31u - (b & 31u))) & 1u);
        }
        const uint32_t lane = t >> 3, j = t & 7u;
        static constexpr uint32_t kRowOff[4] = {0u, 1u, 8u, 9u};
        const uint32_t k = 2u * (lane & 3u) + kRowOff[j & 3u];
        const uint32_t n = 2u * ((lane >> 3) + (j >= 4u ? 4u : 0u)) + ((lane >> 2) & 1u);
        out[k * 16u + n] = val(idx);
    }
}

template <class F>
static void ref_gemm(const uint16_t* cols, uint32_t bits, uint32_t n_kt, uint32_t ncols, const float* x, float* y, F val) {
    float w[256];
    for (uint32_t c = 0; c < ncols; ++c) {
        double acc[16] = {0};
        for (uint32_t kt = 0; kt < n_kt; ++kt) {
            decode_tile_generic(cols + (static_cast<size_t>(c) * n_kt + kt) * 16u * bits, bits, w, val);
            for (uint32_t k = 0; k < 16u; ++k)
                for (uint32_t n = 0; n < 16u; ++n) acc[n] += static_cast<double>(x[kt * 16u + k]) * w[k * 16u + n];
        }
        for (uint32_t n = 0; n < 16u; ++n) y[c * 16u + n] = static_cast<float>(acc[n]);
    }
}

VAR_TARGET static inline __m512i windows32(__m512i t0, __m512i t1, const Exl3PairTable& tb, uint32_t q) {
    const __m512i src = _mm512_permutex2var_epi8(t0, _mm512_load_si512(tb.gather[q]), t1);
    return _mm512_multishift_epi64_epi8(_mm512_load_si512(tb.shift[q]), src);
}

struct DecMcg {
    static constexpr bool kMul1 = false;
    VAR_TARGET static inline void dec(__m512i t0, __m512i t1, const Exl3PairTable& tb, uint32_t q, __m512& ve, __m512& vo) {
        exl3_decode_pair_avx512<false>(t0, t1, tb, q, ve, vo);
    }
};
struct DecLutF32 {
    static constexpr bool kMul1 = false;
    VAR_TARGET static inline void dec(__m512i t0, __m512i t1, const Exl3PairTable& tb, uint32_t q, __m512& ve, __m512& vo) {
        const __m512i idx = windows32(t0, t1, tb, q);
        ve = _mm512_i32gather_ps(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(idx)), g_lut_f32, 4);
        vo = _mm512_i32gather_ps(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(idx, 1)), g_lut_f32, 4);
    }
};
struct DecLutF16 {
    static constexpr bool kMul1 = false;
    VAR_TARGET static inline void dec(__m512i t0, __m512i t1, const Exl3PairTable& tb, uint32_t q, __m512& ve, __m512& vo) {
        const __m512i idx = windows32(t0, t1, tb, q);
        const __m512i ge = _mm512_i32gather_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(idx)), g_lut_f16, 2);
        const __m512i go = _mm512_i32gather_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(idx, 1)), g_lut_f16, 2);
        ve = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(ge));
        vo = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(go));
    }
};
struct DecMul1 {   // value = k_inv * (1024 + bytesum) + k_bias; accumulate x*(1024+s), fix up per column
    static constexpr bool kMul1 = true;
    VAR_TARGET static inline void dec(__m512i t0, __m512i t1, const Exl3PairTable& tb, uint32_t q, __m512& ve, __m512& vo) {
        const __m512i idx = windows32(t0, t1, tb, q);
        const __m512i clo = _mm512_set1_epi16(static_cast<short>(0xD12D));
        const __m512i chi = _mm512_set1_epi16(static_cast<short>(0x83DC));
        const __m512i lo = _mm512_mullo_epi16(idx, clo);
        const __m512i hi = _mm512_add_epi16(_mm512_mulhi_epu16(idx, clo), _mm512_mullo_epi16(idx, chi));
        const __m512i ones = _mm512_set1_epi8(1);
        __m512i s = _mm512_add_epi16(_mm512_maddubs_epi16(lo, ones), _mm512_maddubs_epi16(hi, ones));
        s = _mm512_add_epi16(s, _mm512_set1_epi16(0x6400));                 // fp16 bits of 1024 + s (exact)
        ve = _mm512_cvtph_ps(_mm512_castsi512_si256(s));
        vo = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(s, 1));
    }
};

template <class D, uint32_t BITS>
VAR_TARGET static void column_fp32(const uint16_t* col, uint32_t n_kt, const float* x, float* y) {
    constexpr uint32_t kTileBytes = 32u * BITS;
    const Exl3Tables& T = exl3_tables();
    const Exl3PairTable& tb = T.bits[BITS];
    const __m512i kperm_e = _mm512_loadu_si512(T.kperm[0]);
    const __m512i kperm_o = _mm512_loadu_si512(T.kperm[1]);
    const __mmask64 t1_mask = (kTileBytes > 64u) ? (~0ull >> ((128u - kTileBytes) & 63u)) : 0ull;
    __m512 acc[8];
    for (uint32_t p = 0; p < 8u; ++p) acc[p] = _mm512_setzero_ps();
    __m512 xsum = _mm512_setzero_ps();
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(col);
    for (uint32_t kt = 0; kt < n_kt; ++kt) {
        const uint8_t* tp = bytes + static_cast<size_t>(kt) * kTileBytes;
        _mm_prefetch(reinterpret_cast<const char*>(tp) + EXL3_PREFETCH_TILES * kTileBytes, _MM_HINT_T0);
        if constexpr (kTileBytes > 64u) _mm_prefetch(reinterpret_cast<const char*>(tp) + EXL3_PREFETCH_TILES * kTileBytes + 64, _MM_HINT_T0);
        const __m512i t0 = _mm512_loadu_si512(tp);
        const __m512i t1 = (kTileBytes > 64u) ? _mm512_maskz_loadu_epi8(t1_mask, tp + 64) : _mm512_setzero_si512();
        const __m512 xr = _mm512_loadu_ps(x + kt * 16u);
        if constexpr (D::kMul1) xsum = _mm512_add_ps(xsum, xr);
        const __m512 xe = _mm512_permutexvar_ps(kperm_e, xr);
        const __m512 xo = _mm512_permutexvar_ps(kperm_o, xr);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8u; ++q) {
            __m512 ve, vo;
            D::dec(t0, t1, tb, q, ve, vo);
            acc[q] = _mm512_fmadd_ps(ve, xe, acc[q]);
            acc[q] = _mm512_fmadd_ps(vo, xo, acc[q]);
        }
    }
    const __mmask16 lo_lanes = 0x0F0F;
    float sx = 0.0f;
    if constexpr (D::kMul1) sx = _mm512_reduce_add_ps(xsum) * g_mul1_bias;
    for (uint32_t p = 0; p < 8u; ++p) {
        float a = _mm512_mask_reduce_add_ps(lo_lanes, acc[p]);
        float b = _mm512_mask_reduce_add_ps(static_cast<__mmask16>(~lo_lanes), acc[p]);
        if constexpr (D::kMul1) { a = a * g_mul1_inv + sx; b = b * g_mul1_inv + sx; }
        y[p] = a;
        y[p + 8u] = b;
    }
}

template <uint32_t BITS>
VAR_TARGET static void column_bf16(const uint16_t* col, uint32_t n_kt, const float* x, float* y) {
    constexpr uint32_t kTileBytes = 32u * BITS;
    const Exl3Tables& T = exl3_tables();
    const Exl3PairTable& tb = T.bits[BITS];
    const __m512i kperm_e = _mm512_loadu_si512(T.kperm[0]);
    const __m512i kperm_o = _mm512_loadu_si512(T.kperm[1]);
    const __mmask64 t1_mask = (kTileBytes > 64u) ? (~0ull >> ((128u - kTileBytes) & 63u)) : 0ull;
    __m512 acc[8];
    for (uint32_t p = 0; p < 8u; ++p) acc[p] = _mm512_setzero_ps();
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(col);
    for (uint32_t kt = 0; kt < n_kt; ++kt) {
        const uint8_t* tp = bytes + static_cast<size_t>(kt) * kTileBytes;
        _mm_prefetch(reinterpret_cast<const char*>(tp) + EXL3_PREFETCH_TILES * kTileBytes, _MM_HINT_T0);
        if constexpr (kTileBytes > 64u) _mm_prefetch(reinterpret_cast<const char*>(tp) + EXL3_PREFETCH_TILES * kTileBytes + 64, _MM_HINT_T0);
        const __m512i t0 = _mm512_loadu_si512(tp);
        const __m512i t1 = (kTileBytes > 64u) ? _mm512_maskz_loadu_epi8(t1_mask, tp + 64) : _mm512_setzero_si512();
        const __m512 xr = _mm512_loadu_ps(x + kt * 16u);
        const __m512bh xb = _mm512_cvtne2ps_pbh(_mm512_permutexvar_ps(kperm_o, xr), _mm512_permutexvar_ps(kperm_e, xr));
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8u; ++q) {
            __m512 ve, vo;
            exl3_decode_pair_avx512<false>(t0, t1, tb, q, ve, vo);
            acc[q] = _mm512_dpbf16_ps(acc[q], _mm512_cvtne2ps_pbh(vo, ve), xb);
        }
    }
    for (uint32_t p = 0; p < 8u; ++p) {
        y[p] = _mm512_mask_reduce_add_ps(0x3333, acc[p]);
        y[p + 8u] = _mm512_mask_reduce_add_ps(0xCCCC, acc[p]);
    }
}

using ColFn = void (*)(const uint16_t*, uint32_t, const float*, float*);

struct Variant { const char* name; ColFn fn[5]; bool mul1; };

static std::vector<Variant> variants() {
    return {
        {"mcg",     {nullptr, nullptr, column_fp32<DecMcg, 2>,    column_fp32<DecMcg, 3>,    column_fp32<DecMcg, 4>},    false},
        {"lutf32",  {nullptr, nullptr, column_fp32<DecLutF32, 2>, column_fp32<DecLutF32, 3>, column_fp32<DecLutF32, 4>}, false},
        {"lutf16",  {nullptr, nullptr, column_fp32<DecLutF16, 2>, column_fp32<DecLutF16, 3>, column_fp32<DecLutF16, 4>}, false},
        {"bf16dot", {nullptr, nullptr, column_bf16<2>,            column_bf16<3>,            column_bf16<4>},            false},
        {"mul1",    {nullptr, nullptr, column_fp32<DecMul1, 2>,   column_fp32<DecMul1, 3>,   column_fp32<DecMul1, 4>},   true},
    };
}

static void pin(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    sched_setaffinity(0, sizeof(s), &s);
}

static double rel_l2(const float* a, const float* b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) { num += double(a[i] - b[i]) * (a[i] - b[i]); den += double(b[i]) * b[i]; }
    return std::sqrt(num / (den + 1e-30));
}

static int correctness() {
    std::mt19937_64 rng(7);
    const uint32_t n_kt = 16, ncols = 8;
    int fails = 0;
    double max_ulp = 0;
    for (uint32_t i = 0; i < 65536u; ++i) {
        const float d = std::fabs(mul1_value_f32(i) - mul1_value_exact(i));
        const float ulp = std::ldexp(1.0f, std::ilogb(std::fabs(mul1_value_exact(i)) + 1e-30f) - 10);
        max_ulp = std::max(max_ulp, double(d / ulp));
    }
    std::printf("mul1 fp32 affine value vs exllamav3 fp16 hfma: max |diff| = %.3f fp16 ulp\n", max_ulp);
    for (uint32_t bits = 2; bits <= 4; ++bits) {
        std::vector<uint16_t> cols(static_cast<size_t>(ncols) * n_kt * 16u * bits);
        for (auto& v : cols) v = static_cast<uint16_t>(rng());
        std::vector<float> x(n_kt * 16u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : x) v = nd(rng);
        std::vector<float> ref_mcg(ncols * 16u), ref_mul1(ncols * 16u), y(ncols * 16u);
        ref_gemm(cols.data(), bits, n_kt, ncols, x.data(), ref_mcg.data(), exl3_mcg_value);
        ref_gemm(cols.data(), bits, n_kt, ncols, x.data(), ref_mul1.data(), mul1_value_exact);
        for (const Variant& v : variants()) {
            for (uint32_t c = 0; c < ncols; ++c)
                v.fn[bits](cols.data() + static_cast<size_t>(c) * n_kt * 16u * bits, n_kt, x.data(), y.data() + c * 16u);
            const double e = rel_l2(y.data(), v.mul1 ? ref_mul1.data() : ref_mcg.data(), y.size());
            const double tol = (std::string(v.name) == "bf16dot") ? 2e-2 : 2e-3;
            const bool ok = e < tol;
            fails += !ok;
            std::printf("check %-8s K=%u rel_l2 vs scalar reference = %.2e %s\n", v.name, bits, e, ok ? "ok" : "FAIL");
        }
    }
    return fails;
}

// Each thread streams its own region (DRAM) or loops over a small private matrix (cache).
static double bench(ColFn fn, uint32_t bits, const std::vector<int>& cpus, bool dram, double seconds) {
    const uint32_t n_kt = 512;                                     // up_proj: K = 8192
    const size_t col_u16 = static_cast<size_t>(n_kt) * 16u * bits;
    const size_t col_bytes = col_u16 * 2u;
    // DRAM: >= 64 MiB per thread (and >= 1.5 GiB total) so 9655's 32 MB-per-CCD L3 cannot hold it; first touch
    // happens on the pinned thread, so pages are NUMA-local. Cache: 192 KB per thread (L2-resident).
    const size_t dram_total = std::max(size_t(1536) << 20, cpus.size() * (size_t(64) << 20));
    const size_t per_thread_cols = dram ? (dram_total / cpus.size()) / col_bytes : (size_t(192) << 10) / col_bytes;
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<double> wps(cpus.size());
    std::vector<std::thread> th;
    for (size_t ti = 0; ti < cpus.size(); ++ti) {
        th.emplace_back([&, ti] {
            pin(cpus[ti]);
            std::vector<uint16_t> buf(per_thread_cols * col_u16);
            uint64_t s = 0x9E3779B97F4A7C15ull * (ti + 1);
            for (size_t i = 0; i + 4 <= buf.size(); i += 4) {           // xorshift fill (fast, random enough)
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                std::memcpy(&buf[i], &s, 8);
            }
            std::vector<float> x(n_kt * 16u, 0.5f), y(per_thread_cols * 16u);
            ready.fetch_add(1);
            while (!go.load()) {}
            const auto t0 = std::chrono::steady_clock::now();
            double el = 0;
            size_t cols_done = 0;
            do {
                for (size_t c = 0; c < per_thread_cols; ++c) fn(buf.data() + c * col_u16, n_kt, x.data(), y.data() + c * 16u);
                cols_done += per_thread_cols;
                el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            } while (el < seconds);
            wps[ti] = double(cols_done) * n_kt * 256.0 / el;
            volatile float sink = y[0];
            (void)sink;
        });
    }
    while (ready.load() < static_cast<int>(cpus.size())) {}
    go = true;
    for (auto& t : th) t.join();
    double total = 0;
    for (double w : wps) total += w;
    return total;
}

static std::vector<int> parse_cpus(const char* s) {
    std::vector<int> v;
    std::string str(s);
    size_t pos = 0;
    while (pos < str.size()) {
        size_t comma = str.find(',', pos);
        std::string tok = str.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        size_t dash = tok.find('-');
        if (dash == std::string::npos) v.push_back(std::stoi(tok));
        else for (int c = std::stoi(tok.substr(0, dash)); c <= std::stoi(tok.substr(dash + 1)); ++c) v.push_back(c);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return v;
}

int main(int argc, char** argv) {
    if (!exl3_cpu_has_avx512_path() || !__builtin_cpu_supports("avx512bf16")) { std::printf("need AVX-512 VBMI + BF16\n"); return 2; }
    g_mul1_inv = exl3_half_to_float(0x1eee);
    g_mul1_bias = exl3_half_to_float(0xc931);
    for (uint32_t i = 0; i < 65536u; ++i) {
        g_lut_f32[i] = exl3_mcg_value(i);
        g_lut_f16[i] = exl3_float_to_half_rne(g_lut_f32[i]);
    }
    if (argc < 2 || std::string(argv[1]) == "check") return correctness() ? 1 : 0;
    if (std::string(argv[1]) == "probe") {   // probe <cpu> <seconds>: dependent add chain = 1 add / cycle
        pin(std::atoi(argv[2]));
        const double secs = std::atof(argv[3]);
        uint64_t x = 0, iters = 0;
        const auto t0 = std::chrono::steady_clock::now();
        double el = 0;
        do {
            for (int i = 0; i < 1000000; ++i) {
                asm volatile("add $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\t"
                             "add $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0" : "+r"(x));
            }
            iters += 10000000ull;
            el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } while (el < secs);
        std::printf("probe cpu%s: %.2f GHz\n", argv[2], double(iters) / el / 1e9);
        return 0;
    }
    // usage: bench <cache|dram> <cpu list> <bits list e.g. 2,3,4> [seconds] [variant filter]
    const bool dram = std::string(argv[2]) == "dram";
    const std::vector<int> cpus = parse_cpus(argv[3]);
    const std::vector<int> bitsv = parse_cpus(argv[4]);
    const double secs = argc > 5 ? std::atof(argv[5]) : 0.6;
    const std::string filt = argc > 6 ? argv[6] : "";
    for (int bits : bitsv) {
        for (const Variant& v : variants()) {
            if (!filt.empty() && filt.find(v.name) == std::string::npos) continue;
            double best = 0;
            for (int rep = 0; rep < 2; ++rep) best = std::max(best, bench(v.fn[bits], bits, cpus, dram, secs));
            std::printf("%-5s threads=%-3zu K=%d %-8s %7.1f G weights/s  (%5.2f per thread)\n", dram ? "dram" : "cache",
                        cpus.size(), bits, v.name, best / 1e9, best / 1e9 / cpus.size());
            std::fflush(stdout);
        }
    }
    return 0;
}
