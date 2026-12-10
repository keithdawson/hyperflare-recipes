// SPDX-License-Identifier: Apache-2.0
// NUMA-aware loader for Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks (ExLlamaV3 `mcg`) routed experts.
//
// Checkpoint: <dir>/model-experts-NN.safetensors (NN = checkpoint layer 01..63), tensors
//   model.layers.L.mlp.experts.E.{up_proj,down_proj}.{trellis (I16 [K16, N16, 16*bits]), suh (F16 [K]),
//   svh (F16 [N]), mcg (I32 scalar = 0xCBAC1FED)}.
// Bit widths are read per layer from the trellis shapes, so re-quantized layers (e.g. a 4 bpw up_proj in
// layer 5) load without config changes; all experts of a layer must share them.
//
// Improvement 1 split, as in the MXFP4 path: socket h holds intermediate [2048h, 2048h + 2048):
//   up   : tile columns [128h, 128h + 128) x all 512 k-tiles   (2 MiB per bpw)
//   down : all 512 tile columns x k-tiles [128h, 128h + 128)   (2 MiB per bpw)
//   plus fp32 svh_up[2048] and suh_dn[2048] for its half and a copy of svh_dn[8192] (48 KiB).
// up_proj.suh must be identical across a layer's experts (true for Mia; the GPU loader enforces the same)
// and is kept once per layer.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "ergo_cpu_moe_abi.h"
#include "exl3_kernels.hpp"
#include "safetensors_loader.hpp"

namespace ergo_cpu {

static constexpr uint32_t kExl3UpKt    = ERGO_CPU_MOE_HIDDEN / 16u;      // 512 k-tiles (up input)
static constexpr uint32_t kExl3UpNt    = ERGO_CPU_MOE_INTER / 16u;       // 256 n-tiles (up output)
static constexpr uint32_t kExl3DnKt    = ERGO_CPU_MOE_INTER / 16u;       // 256 k-tiles (down input)
static constexpr uint32_t kExl3DnNt    = ERGO_CPU_MOE_HIDDEN / 16u;      // 512 n-tiles (down output)
static constexpr uint32_t kExl3HalfUpCols = kExl3UpNt / 2u;              // 128 columns per socket
static constexpr uint32_t kExl3HalfDnKt   = kExl3DnKt / 2u;              // 128 k-tiles per socket

static inline size_t exl3_half_up_bytes(uint32_t bits) { return static_cast<size_t>(kExl3HalfUpCols) * kExl3UpKt * 32u * bits; }
static inline size_t exl3_half_dn_bytes(uint32_t bits) { return static_cast<size_t>(kExl3DnNt) * kExl3HalfDnKt * 32u * bits; }
static constexpr size_t kExl3HalfScaleBytes =
    (ERGO_CPU_MOE_HALF_INTER + ERGO_CPU_MOE_HALF_INTER + ERGO_CPU_MOE_HIDDEN) * sizeof(float);   // 48 KiB

struct Exl3HalfView {
    const uint16_t* up_cols = nullptr;   // [128 cols][512 kt][16*bits_up]  (CPU tile layout)
    const uint16_t* dn_cols = nullptr;   // [512 cols][128 kt][16*bits_dn]
    const float* svh_up = nullptr;       // [2048] this half's slice
    const float* suh_dn = nullptr;       // [2048] this half's slice
    const float* svh_dn = nullptr;       // [8192] full
};

struct Exl3ExpertView {
    Exl3HalfView half[2];
};

struct Exl3LayerInfo {
    uint32_t bits_up = 0;
    uint32_t bits_dn = 0;
    size_t half_expert_bytes = 0;
    size_t arena_offset = 0;             // byte offset of (layer, expert 0, half) in each arena
    std::vector<float> suh_up;           // [8192] shared by all experts of the layer
};

// ---------------------------------------------------------------------------
// One-pass safetensors header index (the expert shards carry ~2,000 tensors each)
// ---------------------------------------------------------------------------
struct SafetensorsIndex {
    std::string path;
    uint64_t data_base = 0;
    std::unordered_map<std::string, TensorSpan> tensors;

    bool load(const std::string& p) {
        path = p;
        tensors.clear();
        int fd = open(p.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t hdr_len = 0;
        if (pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0 || hdr_len > (256ull << 20)) { close(fd); return false; }
        std::string h(hdr_len, '\0');
        const bool ok = pread_exact(fd, reinterpret_cast<uint8_t*>(h.data()), hdr_len, 8);
        close(fd);
        if (!ok) return false;
        data_base = 8ull + hdr_len;
        size_t i = 0;
        auto ws = [&]() { while (i < h.size() && (h[i] == ' ' || h[i] == '\n' || h[i] == '\r' || h[i] == '\t')) ++i; };
        auto str = [&](std::string& out) -> bool {
            ws();
            if (i >= h.size() || h[i] != '"') return false;
            ++i;
            out.clear();
            while (i < h.size() && h[i] != '"') {
                if (h[i] == '\\' && i + 1 < h.size()) ++i;
                out.push_back(h[i++]);
            }
            if (i >= h.size()) return false;
            ++i;
            return true;
        };
        auto num = [&](uint64_t& v) -> bool {
            ws();
            if (i >= h.size() || h[i] < '0' || h[i] > '9') return false;
            v = 0;
            while (i < h.size() && h[i] >= '0' && h[i] <= '9') v = v * 10u + static_cast<uint64_t>(h[i++] - '0');
            return true;
        };
        auto skip_value = [&](auto&& self) -> bool {       // generic skip for __metadata__ etc.
            ws();
            if (i >= h.size()) return false;
            if (h[i] == '"') { std::string tmp; return str(tmp); }
            if (h[i] == '{' || h[i] == '[') {
                const char close_c = (h[i] == '{') ? '}' : ']';
                ++i;
                ws();
                if (i < h.size() && h[i] == close_c) { ++i; return true; }
                for (;;) {
                    if (close_c == '}') { std::string k; if (!str(k)) return false; ws(); if (h[i] != ':') return false; ++i; }
                    if (!self(self)) return false;
                    ws();
                    if (i < h.size() && h[i] == ',') { ++i; continue; }
                    if (i < h.size() && h[i] == close_c) { ++i; return true; }
                    return false;
                }
            }
            while (i < h.size() && h[i] != ',' && h[i] != '}' && h[i] != ']') ++i;   // number / literal
            return true;
        };
        ws();
        if (i >= h.size() || h[i] != '{') return false;
        ++i;
        for (;;) {
            ws();
            if (i < h.size() && h[i] == '}') break;
            std::string name;
            if (!str(name)) return false;
            ws();
            if (i >= h.size() || h[i] != ':') return false;
            ++i;
            ws();
            if (name == "__metadata__") {
                if (!skip_value(skip_value)) return false;
            } else {
                if (i >= h.size() || h[i] != '{') return false;
                ++i;
                TensorSpan sp;
                sp.file_path = p;
                uint64_t off0 = 0, off1 = 0;
                bool have_off = false;
                for (;;) {
                    ws();
                    if (i < h.size() && h[i] == '}') { ++i; break; }
                    std::string key;
                    if (!str(key)) return false;
                    ws();
                    if (i >= h.size() || h[i] != ':') return false;
                    ++i;
                    if (key == "dtype") {
                        if (!str(sp.dtype)) return false;
                    } else if (key == "shape" || key == "data_offsets") {
                        ws();
                        if (i >= h.size() || h[i] != '[') return false;
                        ++i;
                        std::vector<uint64_t> vals;
                        ws();
                        while (i < h.size() && h[i] != ']') {
                            uint64_t v = 0;
                            if (!num(v)) return false;
                            vals.push_back(v);
                            ws();
                            if (i < h.size() && h[i] == ',') ++i;
                            ws();
                        }
                        if (i >= h.size()) return false;
                        ++i;
                        if (key == "shape") {
                            sp.shape = vals;
                        } else {
                            if (vals.size() != 2 || vals[1] < vals[0]) return false;
                            off0 = vals[0];
                            off1 = vals[1];
                            have_off = true;
                        }
                    } else if (!skip_value(skip_value)) {
                        return false;
                    }
                    ws();
                    if (i < h.size() && h[i] == ',') ++i;
                }
                if (!have_off) return false;
                sp.data_offset = data_base + off0;
                sp.nbytes = off1 - off0;
                tensors.emplace(std::move(name), std::move(sp));
            }
            ws();
            if (i < h.size() && h[i] == ',') { ++i; continue; }
            ws();
            if (i < h.size() && h[i] == '}') break;
            return false;
        }
        return true;
    }

    const TensorSpan* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

struct ErgoExl3Weights {
    uint32_t num_layers = 0;
    uint32_t first_layer_id = 1;
    uint32_t num_experts = ERGO_CPU_MOE_NUM_EXPERTS;
    bool dual_numa = true;

    NumaArena arena[2];
    std::vector<Exl3LayerInfo> layers;
    std::vector<Exl3ExpertView> table;   // [layer_idx * num_experts + expert_id]

    const Exl3ExpertView& get(uint32_t layer_idx, uint32_t expert_id) const {
        return table[static_cast<size_t>(layer_idx) * num_experts + expert_id];
    }

    size_t bytes_per_node() const { return arena[0].bytes; }

    // bits[l] = {bits_up, bits_dn}
    bool allocate_arenas(
        const std::vector<std::pair<uint32_t, uint32_t>>& bits, uint32_t experts, bool use_dual_numa,
        bool bind_numa = true, bool allow_numa_fallback = false
    ) {
        num_layers = static_cast<uint32_t>(bits.size());
        num_experts = experts;
        dual_numa = use_dual_numa;
        layers.assign(num_layers, Exl3LayerInfo{});
        table.assign(static_cast<size_t>(num_layers) * num_experts, Exl3ExpertView{});
        size_t off = 0;
        for (uint32_t l = 0; l < num_layers; ++l) {
            auto& L = layers[l];
            L.bits_up = bits[l].first;
            L.bits_dn = bits[l].second;
            L.half_expert_bytes = exl3_half_up_bytes(L.bits_up) + exl3_half_dn_bytes(L.bits_dn) + kExl3HalfScaleBytes;
            L.arena_offset = off;
            L.suh_up.assign(ERGO_CPU_MOE_HIDDEN, 1.0f);
            off += L.half_expert_bytes * num_experts * (dual_numa ? 1u : 2u);
        }
        std::fprintf(stderr, "[ergo-cpu-moe] EXL3: allocating %.2f GiB %s (%u layers x %u experts, intermediate split)...\n",
                     static_cast<double>(off) / (1024.0 * 1024.0 * 1024.0),
                     dual_numa ? "per NUMA node across 2 nodes" : "on NUMA node 0", num_layers, num_experts);
        if (!arena[0].allocate(off, 0, bind_numa, allow_numa_fallback)) return false;
        if (dual_numa && !arena[1].allocate(off, 1, bind_numa, allow_numa_fallback)) return false;
        for (uint32_t l = 0; l < num_layers; ++l) {
            const auto& L = layers[l];
            for (uint32_t e = 0; e < num_experts; ++e) {
                for (int h = 0; h < 2; ++h) {
                    uint8_t* base = dual_numa
                        ? arena[h].base + L.arena_offset + static_cast<size_t>(e) * L.half_expert_bytes
                        : arena[0].base + L.arena_offset + (static_cast<size_t>(e) * 2u + static_cast<size_t>(h)) * L.half_expert_bytes;
                    auto& v = table[static_cast<size_t>(l) * num_experts + e].half[h];
                    v.up_cols = reinterpret_cast<const uint16_t*>(base);
                    v.dn_cols = reinterpret_cast<const uint16_t*>(base + exl3_half_up_bytes(L.bits_up));
                    const float* sc = reinterpret_cast<const float*>(base + exl3_half_up_bytes(L.bits_up) + exl3_half_dn_bytes(L.bits_dn));
                    v.svh_up = sc;
                    v.suh_dn = sc + ERGO_CPU_MOE_HALF_INTER;
                    v.svh_dn = sc + 2u * ERGO_CPU_MOE_HALF_INTER;
                }
            }
        }
        return true;
    }

    // Install one expert from checkpoint-layout tensors (trellis as stored, scales already in fp32).
    void install_expert(
        uint32_t l, uint32_t e,
        const uint16_t* up_trellis, const uint16_t* dn_trellis,
        const float* svh_up, const float* suh_dn, const float* svh_dn
    ) {
        const auto& L = layers[l];
        for (uint32_t h = 0; h < 2u; ++h) {
            const auto& v = get(l, e).half[h];
            exl3_repack_columns(up_trellis, kExl3UpNt, L.bits_up, 0, kExl3UpKt,
                                h * kExl3HalfUpCols, (h + 1u) * kExl3HalfUpCols, const_cast<uint16_t*>(v.up_cols));
            exl3_repack_columns(dn_trellis, kExl3DnNt, L.bits_dn, h * kExl3HalfDnKt, (h + 1u) * kExl3HalfDnKt,
                                0, kExl3DnNt, const_cast<uint16_t*>(v.dn_cols));
            memcpy(const_cast<float*>(v.svh_up), svh_up + h * ERGO_CPU_MOE_HALF_INTER, ERGO_CPU_MOE_HALF_INTER * sizeof(float));
            memcpy(const_cast<float*>(v.suh_dn), suh_dn + h * ERGO_CPU_MOE_HALF_INTER, ERGO_CPU_MOE_HALF_INTER * sizeof(float));
            memcpy(const_cast<float*>(v.svh_dn), svh_dn, ERGO_CPU_MOE_HIDDEN * sizeof(float));
        }
    }

    static std::string shard_path(const std::string& dir, uint32_t ckpt_layer) {
        char name[64];
        std::snprintf(name, sizeof(name), "/model-experts-%02u.safetensors", ckpt_layer);
        return dir + name;
    }

    static std::string key(uint32_t ckpt_layer, uint32_t e, const char* proj, const char* what) {
        return "model.layers." + std::to_string(ckpt_layer) + ".mlp.experts." + std::to_string(e) + "." + proj + "." + what;
    }

    bool load_from_dir(
        const std::string& dir,
        uint32_t layers_to_load,
        bool use_dual_numa,
        uint32_t io_threads = 16,
        bool bind_numa = true,
        bool allow_numa_fallback = false,
        bool do_mlock = true,
        bool require_mlock = false,
        const std::vector<int>& loader_cpus = {}
    ) {
        // Pass 1: index every shard header and read each layer's bit widths from expert 0.
        std::vector<SafetensorsIndex> idx(layers_to_load);
        std::vector<std::pair<uint32_t, uint32_t>> bits(layers_to_load);
        for (uint32_t l = 0; l < layers_to_load; ++l) {
            const uint32_t cl = first_layer_id + l;
            if (!idx[l].load(shard_path(dir, cl))) {
                std::fprintf(stderr, "[ergo-cpu-moe] ERROR: cannot read safetensors header %s\n", shard_path(dir, cl).c_str());
                return false;
            }
            const TensorSpan* up = idx[l].find(key(cl, 0, "up_proj", "trellis"));
            const TensorSpan* dn = idx[l].find(key(cl, 0, "down_proj", "trellis"));
            if (!up || !dn || up->shape.size() != 3 || dn->shape.size() != 3 ||
                up->shape[2] % 16u != 0 || dn->shape[2] % 16u != 0) {
                std::fprintf(stderr, "[ergo-cpu-moe] ERROR: layer %u: missing or malformed expert-0 trellis tensors\n", cl);
                return false;
            }
            bits[l] = {static_cast<uint32_t>(up->shape[2] / 16u), static_cast<uint32_t>(dn->shape[2] / 16u)};
            if (bits[l].first < 2u || bits[l].first > 4u || bits[l].second < 2u || bits[l].second > 4u) {
                std::fprintf(stderr, "[ergo-cpu-moe] ERROR: layer %u: EXL3 CPU path supports 2-4 bpw, got up=%u down=%u\n",
                             cl, bits[l].first, bits[l].second);
                return false;
            }
            if (l == 0 || bits[l] != bits[l - 1]) {
                std::fprintf(stderr, "[ergo-cpu-moe] EXL3 layer %u: up_proj %u bpw, down_proj %u bpw\n",
                             cl, bits[l].first, bits[l].second);
            }
        }
        if (!allocate_arenas(bits, ERGO_CPU_MOE_NUM_EXPERTS, use_dual_numa, bind_numa, allow_numa_fallback)) {
            std::fprintf(stderr, "[ergo-cpu-moe] ERROR: EXL3 arena allocation failed\n");
            return false;
        }

        // Pass 2: stream experts into the arenas, one layer per loader thread.
        std::atomic<uint32_t> next_layer{0};
        std::atomic<bool> failed{false};
        const uint32_t nthr = std::min(io_threads, std::max(1u, num_layers));
        std::vector<std::thread> loaders;
        loaders.reserve(nthr);
        for (uint32_t t = 0; t < nthr; ++t) {
            loaders.emplace_back([&]() {
                if (!loader_cpus.empty()) {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    for (int c : loader_cpus) if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
                    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                }
                std::vector<uint16_t> up_tmp, dn_tmp, f16_tmp(ERGO_CPU_MOE_HIDDEN);
                std::vector<float> svh_up(ERGO_CPU_MOE_INTER), suh_dn(ERGO_CPU_MOE_INTER), svh_dn(ERGO_CPU_MOE_HIDDEN);
                std::vector<float> suh_up(ERGO_CPU_MOE_HIDDEN);
                for (;;) {
                    const uint32_t l = next_layer.fetch_add(1);
                    if (l >= num_layers || failed.load(std::memory_order_relaxed)) break;
                    const uint32_t cl = first_layer_id + l;
                    auto& L = layers[l];
                    const auto& ix = idx[l];
                    const std::vector<uint64_t> up_shape = {kExl3UpKt, kExl3UpNt, 16u * L.bits_up};
                    const std::vector<uint64_t> dn_shape = {kExl3DnKt, kExl3DnNt, 16u * L.bits_dn};
                    up_tmp.resize(static_cast<size_t>(kExl3UpKt) * kExl3UpNt * 16u * L.bits_up);
                    dn_tmp.resize(static_cast<size_t>(kExl3DnKt) * kExl3DnNt * 16u * L.bits_dn);
                    const int fd = open(ix.path.c_str(), O_RDONLY);
                    if (fd < 0) { failed.store(true); break; }
                    auto fail = [&](uint32_t e, const char* what) {
                        std::fprintf(stderr, "[ergo-cpu-moe] ERROR: layer %u expert %u: %s\n", cl, e, what);
                        failed.store(true);
                    };
                    auto read_f16 = [&](const TensorSpan* sp, uint64_t n, float* dst) -> bool {
                        if (!sp || sp->dtype != "F16" || sp->shape != std::vector<uint64_t>{n} || sp->nbytes != n * 2u) return false;
                        if (!pread_exact(fd, reinterpret_cast<uint8_t*>(f16_tmp.data()), n * 2u, sp->data_offset)) return false;
                        for (uint64_t i = 0; i < n; ++i) {
                            dst[i] = exl3_half_to_float(f16_tmp[i]);
                            if (!std::isfinite(dst[i])) return false;
                        }
                        return true;
                    };
                    for (uint32_t e = 0; e < num_experts && !failed.load(std::memory_order_relaxed); ++e) {
                        const TensorSpan* ut = ix.find(key(cl, e, "up_proj", "trellis"));
                        const TensorSpan* dt = ix.find(key(cl, e, "down_proj", "trellis"));
                        if (!ut || ut->dtype != "I16" || ut->shape != up_shape || ut->nbytes != up_tmp.size() * 2u ||
                            !dt || dt->dtype != "I16" || dt->shape != dn_shape || dt->nbytes != dn_tmp.size() * 2u) {
                            fail(e, "trellis dtype/shape mismatch (all experts of a layer must share bit widths)");
                            break;
                        }
                        for (const char* proj : {"up_proj", "down_proj"}) {
                            const TensorSpan* mc = ix.find(key(cl, e, proj, "mcg"));
                            int32_t mcg = 0;
                            if (!mc || mc->dtype != "I32" || mc->nbytes != 4u ||
                                !pread_exact(fd, reinterpret_cast<uint8_t*>(&mcg), 4u, mc->data_offset) ||
                                static_cast<uint32_t>(mcg) != kExl3McgMultiplier) {
                                fail(e, "missing or wrong mcg codebook sentinel (expected 0xCBAC1FED)");
                                break;
                            }
                        }
                        if (failed.load()) break;
                        if (!read_f16(ix.find(key(cl, e, "up_proj", "suh")), ERGO_CPU_MOE_HIDDEN, suh_up.data()) ||
                            !read_f16(ix.find(key(cl, e, "up_proj", "svh")), ERGO_CPU_MOE_INTER, svh_up.data()) ||
                            !read_f16(ix.find(key(cl, e, "down_proj", "suh")), ERGO_CPU_MOE_INTER, suh_dn.data()) ||
                            !read_f16(ix.find(key(cl, e, "down_proj", "svh")), ERGO_CPU_MOE_HIDDEN, svh_dn.data())) {
                            fail(e, "suh/svh tensor missing, wrong shape, or non-finite");
                            break;
                        }
                        if (e == 0) {
                            L.suh_up = suh_up;
                        } else if (memcmp(L.suh_up.data(), suh_up.data(), ERGO_CPU_MOE_HIDDEN * sizeof(float)) != 0) {
                            fail(e, "up_proj.suh differs from expert 0 (the CPU path needs one shared input rotation per layer)");
                            break;
                        }
                        if (!pread_exact(fd, reinterpret_cast<uint8_t*>(up_tmp.data()), up_tmp.size() * 2u, ut->data_offset) ||
                            !pread_exact(fd, reinterpret_cast<uint8_t*>(dn_tmp.data()), dn_tmp.size() * 2u, dt->data_offset)) {
                            fail(e, "short read");
                            break;
                        }
#if defined(__linux__)
                        (void)posix_fadvise(fd, static_cast<off_t>(ut->data_offset), static_cast<off_t>(ut->nbytes), POSIX_FADV_DONTNEED);
                        (void)posix_fadvise(fd, static_cast<off_t>(dt->data_offset), static_cast<off_t>(dt->nbytes), POSIX_FADV_DONTNEED);
#endif
                        install_expert(l, e, up_tmp.data(), dn_tmp.data(), svh_up.data(), suh_dn.data(), svh_dn.data());
                    }
                    close(fd);
                    if (!failed.load() && ((l + 1) % 8 == 0 || l + 1 == num_layers)) {
                        std::fprintf(stderr, "[ergo-cpu-moe] Loaded EXL3 layer %u / %u (split across %d NUMA node%s)...\n",
                                     l + 1, num_layers, dual_numa ? 2 : 1, dual_numa ? "s" : "");
                    }
                }
            });
        }
        for (auto& th : loaders) th.join();
        if (failed.load()) return false;
        if (!arena[0].lock_and_verify_residency(do_mlock, require_mlock, "exl3-arena0")) return false;
        if (dual_numa && !arena[1].lock_and_verify_residency(do_mlock, require_mlock, "exl3-arena1")) return false;
        return true;
    }
};

// Auto-detect a Mia-style EXL3 expert directory (first expert shard present).
static inline bool exl3_dir_looks_like_mia(const std::string& dir) {
    return access((dir + "/model-experts-01.safetensors").c_str(), R_OK) == 0;
}

} // namespace ergo_cpu
