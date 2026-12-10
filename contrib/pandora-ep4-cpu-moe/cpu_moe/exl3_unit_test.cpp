// SPDX-License-Identifier: Apache-2.0
// Standalone checks for exl3_kernels.hpp:
//   1. AVX-512 tile GEMM vs scalar reference on random tiles (2/3/4 bpw, M = 1..5)
//   2. Real Mia expert fixtures (exl3ref/fetch_and_check.py) vs the independent numpy reference
//   3. Single-thread decode throughput (weights/s per core, M = 1, 2, 4)
// Usage: exl3-unit-test [fixture_dir ...]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "exl3_kernels.hpp"

using namespace ergo_cpu;

static int g_fail = 0;

static std::vector<char> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static float bf16f(uint16_t b) { uint32_t u = static_cast<uint32_t>(b) << 16; float f; memcpy(&f, &u, 4); return f; }
static float bf16_round(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    memcpy(&f, &u, 4);
    return f;
}

static void compare(const char* label, const std::vector<float>& a, const std::vector<float>& b, double max_rel) {
    double d2 = 0, r2 = 0, g2 = 0, dot = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a[i]) - b[i];
        d2 += d * d; r2 += static_cast<double>(b[i]) * b[i]; g2 += static_cast<double>(a[i]) * a[i]; dot += static_cast<double>(a[i]) * b[i];
    }
    const double rel = std::sqrt(d2) / (std::sqrt(r2) + 1e-30), cosv = dot / (std::sqrt(g2 * r2) + 1e-30);
    const bool ok = rel <= max_rel;
    std::printf("  %-58s rel_l2=%.3e cos=%.9f %s\n", label, rel, cosv, ok ? "OK" : "FAIL");
    if (!ok) ++g_fail;
}

// Full (unsplit) expert through the kernels: y = H(H(z) W~dn) * svh_dn, z = H(bf16(relu(H(H(x*suh) W~up) * svh)^2) * suh_dn)
static void expert_forward(bool simd, const std::vector<uint16_t>& up_cols, uint32_t bu,
                           const std::vector<uint16_t>& dn_cols, uint32_t bd,
                           const std::vector<float>& suh_up, const std::vector<float>& svh_up,
                           const std::vector<float>& suh_dn, const std::vector<float>& svh_dn,
                           const std::vector<float>& x, uint32_t M, std::vector<float>& y) {
    const uint32_t H = 8192, I = 4096;
    std::vector<float> xr(static_cast<size_t>(M) * H), h(static_cast<size_t>(M) * I), yy(static_cast<size_t>(M) * H);
    std::vector<const float*> xp(M), zp(M);
    std::vector<float*> hp(M), yp(M);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t i = 0; i < H; ++i) xr[m * H + i] = x[m * H + i] * suh_up[i];
        for (uint32_t b = 0; b < H; b += 128) exl3_fwht128(&xr[m * H + b]);
        xp[m] = &xr[m * H]; hp[m] = &h[m * I]; zp[m] = &h[m * I]; yp[m] = &yy[m * H];
    }
    exl3_gemm_cols(simd, up_cols.data(), bu, H / 16, xp.data(), hp.data(), M, 0, I / 16);
    for (uint32_t m = 0; m < M; ++m) {
        float* hm = &h[m * I];
        for (uint32_t b = 0; b < I; b += 128) exl3_fwht128(hm + b);
        for (uint32_t i = 0; i < I; ++i) {
            float v = hm[i] * svh_up[i];
            v = v > 0.0f ? bf16_round(v * v) : 0.0f;
            hm[i] = v * suh_dn[i];
        }
        for (uint32_t b = 0; b < I; b += 128) exl3_fwht128(hm + b);
    }
    exl3_gemm_cols(simd, dn_cols.data(), bd, I / 16, zp.data(), yp.data(), M, 0, H / 16);
    y.assign(static_cast<size_t>(M) * H, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t b = 0; b < H; b += 128) exl3_fwht128(&yy[m * H + b]);
        for (uint32_t i = 0; i < H; ++i) y[m * H + i] = yy[m * H + i] * svh_dn[i];
    }
}

static std::vector<float> f16vec(const std::vector<char>& raw) {
    std::vector<float> v(raw.size() / 2);
    for (size_t i = 0; i < v.size(); ++i) {
        uint16_t h; memcpy(&h, raw.data() + 2 * i, 2);
        v[i] = exl3_half_to_float(h);
    }
    return v;
}

static void run_fixture(const std::string& dir, bool simd) {
    auto meta = read_file(dir + "/meta.json");
    std::string ms(meta.begin(), meta.end());
    auto num = [&](const char* key) { size_t p = ms.find(key); return static_cast<uint32_t>(std::stoul(ms.substr(ms.find(':', p) + 1))); };
    const uint32_t M = num("\"M\""), bu = num("\"bits_up\""), bd = num("\"bits_dn\"");
    auto up_raw = read_file(dir + "/up_proj.trellis.i16"), dn_raw = read_file(dir + "/down_proj.trellis.i16");
    std::vector<uint16_t> up_src(up_raw.size() / 2), dn_src(dn_raw.size() / 2);
    memcpy(up_src.data(), up_raw.data(), up_raw.size());
    memcpy(dn_src.data(), dn_raw.data(), dn_raw.size());
    std::vector<uint16_t> up_cols(up_src.size()), dn_cols(dn_src.size());
    exl3_repack_columns(up_src.data(), 256, bu, 0, 512, 0, 256, up_cols.data());
    exl3_repack_columns(dn_src.data(), 512, bd, 0, 256, 0, 512, dn_cols.data());
    auto suh_up = f16vec(read_file(dir + "/up_proj.suh.f16")), svh_up = f16vec(read_file(dir + "/up_proj.svh.f16"));
    auto suh_dn = f16vec(read_file(dir + "/down_proj.suh.f16")), svh_dn = f16vec(read_file(dir + "/down_proj.svh.f16"));
    auto xr = read_file(dir + "/x.bf16"), yr = read_file(dir + "/y_ref.f32");
    std::vector<float> x(xr.size() / 2), yref(yr.size() / 4), y;
    for (size_t i = 0; i < x.size(); ++i) { uint16_t b; memcpy(&b, xr.data() + 2 * i, 2); x[i] = bf16f(b); }
    memcpy(yref.data(), yr.data(), yr.size());
    expert_forward(simd, up_cols, bu, dn_cols, bd, suh_up, svh_up, suh_dn, svh_dn, x, M, y);
    char label[256];
    std::snprintf(label, sizeof(label), "fixture %s (up %u bpw, down %u bpw, M=%u) %s",
                  dir.substr(dir.find_last_of("/\\") + 1).c_str(), bu, bd, M, simd ? "AVX-512" : "scalar");
    compare(label, y, yref, 2e-3);
}

// Single-thread decode speed with weights streamed from DRAM (1 GiB working set, beyond any L3).
static void dram_bench() {
    std::mt19937 rng(11);
    for (uint32_t bits : {2u, 3u}) {
        const uint32_t n_kt = 512;
        const size_t col_u16 = static_cast<size_t>(n_kt) * 16u * bits;
        const size_t n_cols = (1ull << 30) / (col_u16 * 2u);
        std::vector<uint16_t> cols(n_cols * col_u16);
        for (size_t i = 0; i < cols.size(); i += 7) cols[i] = static_cast<uint16_t>(rng());
        for (uint32_t M : {1u, 2u}) {
            std::vector<std::vector<float>> xs(M, std::vector<float>(n_kt * 16u, 0.5f)), ys(M, std::vector<float>(16u * n_cols));
            std::vector<const float*> xp(M); std::vector<float*> yp(M);
            for (uint32_t m = 0; m < M; ++m) { xp[m] = xs[m].data(); yp[m] = ys[m].data(); }
            auto t0 = std::chrono::steady_clock::now();
            exl3_gemm_cols(true, cols.data(), bits, n_kt, xp.data(), yp.data(), M, 0, static_cast<uint32_t>(n_cols), false);
            auto t1 = std::chrono::steady_clock::now();
            const double s = std::chrono::duration<double>(t1 - t0).count();
            const double w = static_cast<double>(n_cols) * 16u * n_kt * 16u;
            std::printf("  DRAM %u bpw M=%u prefetch=%d tiles: %6.2f G weights/s (%5.2f GB/s) single thread\n",
                        bits, M, EXL3_PREFETCH_TILES, w / s / 1e9, w * bits / 8.0 / s / 1e9);
        }
    }
}

int main(int argc, char** argv) {
    const bool simd = exl3_cpu_has_avx512_path();
    std::printf("[exl3-unit] AVX-512 VBMI2 path available: %s\n", simd ? "yes" : "no (scalar only)");
    if (argc > 1 && std::string(argv[1]) == "--dram") {
        if (simd) dram_bench();
        return 0;
    }

    // 0. codebook spot checks against hand-computed exllamav3 values
    {
        // idx 0 -> x = 0 -> (0 & mask) ^ bias = 0x3B603B60 -> fp16 0x3B60 + 0x3B60 = 2 * 0.9219 = 1.84375
        const float v0 = exl3_mcg_value(0);
        std::printf("  mcg(0) = %.6f (expect 1.843750) %s\n", v0, std::fabs(v0 - 1.84375f) < 1e-6f ? "OK" : "FAIL");
        if (std::fabs(v0 - 1.84375f) >= 1e-6f) ++g_fail;
    }

    // 1. SIMD vs scalar on random tiles
    std::mt19937 rng(7);
    if (simd) {
        for (uint32_t bits : {2u, 3u, 4u}) {
            const uint32_t n_kt = 24, n_cols = 6;
            std::vector<uint16_t> cols(static_cast<size_t>(n_cols) * n_kt * 16u * bits);
            for (auto& w : cols) w = static_cast<uint16_t>(rng());
            for (uint32_t M : {1u, 2u, 3u, 5u}) {
                std::vector<std::vector<float>> xs(M, std::vector<float>(n_kt * 16u));
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (auto& v : xs) for (auto& e : v) e = nd(rng);
                std::vector<std::vector<float>> y0(M, std::vector<float>(n_cols * 16u)), y1 = y0;
                std::vector<const float*> xp(M); std::vector<float*> p0(M), p1(M);
                for (uint32_t m = 0; m < M; ++m) { xp[m] = xs[m].data(); p0[m] = y0[m].data(); p1[m] = y1[m].data(); }
                exl3_gemm_cols(false, cols.data(), bits, n_kt, xp.data(), p0.data(), M, 0, n_cols);
                exl3_gemm_cols(true, cols.data(), bits, n_kt, xp.data(), p1.data(), M, 0, n_cols);
                std::vector<float> a, b;
                for (uint32_t m = 0; m < M; ++m) { a.insert(a.end(), y1[m].begin(), y1[m].end()); b.insert(b.end(), y0[m].begin(), y0[m].end()); }
                char label[128];
                std::snprintf(label, sizeof(label), "random tiles %u bpw M=%u: AVX-512 vs scalar", bits, M);
                compare(label, a, b, 1e-6);
            }
        }
    }

    // 2. Real Mia expert fixtures
    for (int i = 1; i < argc; ++i) {
        run_fixture(argv[i], false);
        if (simd) run_fixture(argv[i], true);
    }

    // 3. Single-thread throughput: one 128-output block of a 2048-input matrix (like a down task) and
    //    of an 8192-input matrix (like an up task), per bit width and token count.
    if (simd) {
        for (uint32_t bits : {2u, 3u, 4u}) {
            for (uint32_t K : {8192u}) {
                const uint32_t n_kt = K / 16u, n_cols = 8;
                std::vector<uint16_t> cols(static_cast<size_t>(n_cols) * n_kt * 16u * bits);
                for (auto& w : cols) w = static_cast<uint16_t>(rng());
                for (uint32_t M : {1u, 2u, 4u}) {
                    for (bool exact : {true, false}) {
                        std::vector<std::vector<float>> xs(M, std::vector<float>(K, 0.5f)), ys(M, std::vector<float>(n_cols * 16u));
                        std::vector<const float*> xp(M); std::vector<float*> yp(M);
                        for (uint32_t m = 0; m < M; ++m) { xp[m] = xs[m].data(); yp[m] = ys[m].data(); }
                        exl3_gemm_cols(true, cols.data(), bits, n_kt, xp.data(), yp.data(), M, 0, n_cols, exact);
                        const int iters = 200;
                        auto t0 = std::chrono::steady_clock::now();
                        for (int it = 0; it < iters; ++it) exl3_gemm_cols(true, cols.data(), bits, n_kt, xp.data(), yp.data(), M, 0, n_cols, exact);
                        auto t1 = std::chrono::steady_clock::now();
                        const double s = std::chrono::duration<double>(t1 - t0).count() / iters;
                        const double weights = static_cast<double>(K) * n_cols * 16u;
                        std::printf("  speed %u bpw K=%u M=%u %-9s: %6.2f G weights/s/core  (%5.2f GB/s/core of trellis)\n",
                                    bits, K, M, exact ? "exact" : "no-round", weights / s / 1e9, weights * bits / 8.0 / s / 1e9);
                    }
                }
            }
        }
    }

    std::printf("[exl3-unit] %s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
