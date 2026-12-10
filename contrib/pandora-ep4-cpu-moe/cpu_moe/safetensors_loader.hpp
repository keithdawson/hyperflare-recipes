// SPDX-License-Identifier: Apache-2.0
// Zero-dependency NUMA-aware streaming loader for Amazon-FMR/Ergo MXFP4 safetensors.
//
// Improvement 1 (Intermediate-Dimension Dual-Socket Split):
// Every expert is split 50/50 across BOTH NUMA nodes along intermediate dim (4096 -> 2 x 2048):
//   - Node 0 holds: W_up rows [0..2047] (8 MiB + 0.5 MiB scales),
//                   W_down cols [0..2047] per row (bytes [0..1024), scales [0..64) -> 8.5 MiB)
//   - Node 1 holds: W_up rows [2048..4095] (8 MiB + 0.5 MiB scales),
//                   W_down cols [2048..4095] per row (bytes [1024..2048), scales [64..128) -> 8.5 MiB)
// Both halves land on an exact 32-element MXFP4 scale boundary (2048 / 32 = 64 blocks).
//
// Hardening (H3, H4, L1):
//   - Validates exact safetensors `dtype` ("U8") and 3D `shape` for every loaded tensor.
//   - Enforces strict MPOL_BIND by default (fails loudly unless --allow-numa-fallback / --fake-numa).
//   - Drops page cache via posix_fadvise(..., POSIX_FADV_DONTNEED) during streaming load.
//   - mlock()s arenas (unless --no-mlock / --fake-numa) and verifies page residency via move_pages().
//   - Counts & logs any OCP UE8M0 0xFF (NaN) scale bytes encountered at load time.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "ergo_cpu_moe_abi.h"

namespace ergo_cpu {

// Full expert sizes (in checkpoint safetensors)
static constexpr size_t kUpQBytes    = static_cast<size_t>(ERGO_CPU_MOE_INTER)  * (ERGO_CPU_MOE_HIDDEN / 2);  // 16 MiB
static constexpr size_t kUpSBytes    = static_cast<size_t>(ERGO_CPU_MOE_INTER)  * (ERGO_CPU_MOE_HIDDEN / 32); // 1 MiB
static constexpr size_t kDnQBytes    = static_cast<size_t>(ERGO_CPU_MOE_HIDDEN) * (ERGO_CPU_MOE_INTER / 2);   // 16 MiB
static constexpr size_t kDnSBytes    = static_cast<size_t>(ERGO_CPU_MOE_HIDDEN) * (ERGO_CPU_MOE_INTER / 32);  // 1 MiB
static constexpr size_t kExpertBytes = kUpQBytes + kUpSBytes + kDnQBytes + kDnSBytes;                         // 34 MiB

// Per-socket half-expert sizes (intermediate dim = 2048 per half)
static constexpr size_t kHalfUpQBytes    = kUpQBytes / 2; // 8 MiB: [2048, 4096]
static constexpr size_t kHalfUpSBytes    = kUpSBytes / 2; // 0.5 MiB: [2048, 256]
static constexpr size_t kHalfDnQBytes    = kDnQBytes / 2; // 8 MiB: [8192, 1024]
static constexpr size_t kHalfDnSBytes    = kDnSBytes / 2; // 0.5 MiB: [8192, 64]
static constexpr size_t kHalfExpertBytes = kHalfUpQBytes + kHalfUpSBytes + kHalfDnQBytes + kHalfDnSBytes; // 17 MiB

static constexpr size_t kDnRowQBytes     = ERGO_CPU_MOE_INTER / 2;      // 2048 B/row full
static constexpr size_t kDnRowSBytes     = ERGO_CPU_MOE_INTER / 32;     // 128 B/row full
static constexpr size_t kHalfDnRowQBytes = ERGO_CPU_MOE_HALF_INTER / 2; // 1024 B/row per half
static constexpr size_t kHalfDnRowSBytes = ERGO_CPU_MOE_HALF_INTER / 32;// 64 B/row per half

struct ExpertHalfView {
    const uint8_t* up_q = nullptr; // [2048, 4096] U8
    const uint8_t* up_s = nullptr; // [2048, 256]  U8
    const uint8_t* dn_q = nullptr; // [8192, 1024] U8 (contiguous half-columns per hidden row!)
    const uint8_t* dn_s = nullptr; // [8192, 64]   U8
};

struct ExpertWeightsView {
    ExpertHalfView half[2];
};

// Split a contiguous full-expert buffer into node-0 and node-1 half slabs
static inline void split_full_expert_into_halves(
    const uint8_t* full_up_q,
    const uint8_t* full_up_s,
    const uint8_t* full_dn_q,
    const uint8_t* full_dn_s,
    uint8_t* dst_half0,
    uint8_t* dst_half1
) {
    std::memcpy(dst_half0, full_up_q, kHalfUpQBytes);
    std::memcpy(dst_half1, full_up_q + kHalfUpQBytes, kHalfUpQBytes);
    std::memcpy(dst_half0 + kHalfUpQBytes, full_up_s, kHalfUpSBytes);
    std::memcpy(dst_half1 + kHalfUpQBytes, full_up_s + kHalfUpSBytes, kHalfUpSBytes);

    uint8_t* dq0 = dst_half0 + kHalfUpQBytes + kHalfUpSBytes;
    uint8_t* dq1 = dst_half1 + kHalfUpQBytes + kHalfUpSBytes;
    uint8_t* ds0 = dq0 + kHalfDnQBytes;
    uint8_t* ds1 = dq1 + kHalfDnQBytes;
    for (size_t r = 0; r < ERGO_CPU_MOE_HIDDEN; ++r) {
        const uint8_t* rq = full_dn_q + r * kDnRowQBytes;
        const uint8_t* rs = full_dn_s + r * kDnRowSBytes;
        std::memcpy(dq0 + r * kHalfDnRowQBytes, rq, kHalfDnRowQBytes);
        std::memcpy(dq1 + r * kHalfDnRowQBytes, rq + kHalfDnRowQBytes, kHalfDnRowQBytes);
        std::memcpy(ds0 + r * kHalfDnRowSBytes, rs, kHalfDnRowSBytes);
        std::memcpy(ds1 + r * kHalfDnRowSBytes, rs + kHalfDnRowSBytes, kHalfDnRowSBytes);
    }
}

struct NumaArena {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    int numa_node = 0;
    bool locked = false;

    bool allocate(size_t nbytes, int node, bool bind_numa = true, bool allow_numa_fallback = false) {
        bytes = nbytes;
        numa_node = node;
        if (bytes == 0) return true;
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
        base = static_cast<uint8_t*>(p);
#ifdef MADV_HUGEPAGE
        (void)madvise(base, bytes, MADV_HUGEPAGE);
#endif
#if defined(__linux__) && defined(SYS_mbind)
        if (bind_numa && node >= 0 && node < 64) {
            unsigned long nodemask = 1UL << node;
            // MPOL_BIND = 2; MPOL_MF_STRICT = 1
            long rc = syscall(SYS_mbind, base, bytes, 2UL, &nodemask, 64UL, 0UL);
            if (rc != 0) {
                int err = errno;
                if (!allow_numa_fallback) {
                    std::fprintf(stderr,
                        "[ergo-cpu-moe] ERROR: mbind(MPOL_BIND, node=%d, %.2f GiB) failed: %s "
                        "(pass --allow-numa-fallback to override)\n",
                        node, static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0), strerror(err));
                    munmap(base, bytes);
                    base = nullptr;
                    bytes = 0;
                    return false;
                }
                std::fprintf(stderr,
                    "[ergo-cpu-moe] WARN: mbind(MPOL_BIND, node=%d) failed (%s); falling back to MPOL_PREFERRED\n",
                    node, strerror(err));
                (void)syscall(SYS_mbind, base, bytes, 1UL, &nodemask, 64UL, 0UL);
            }
        }
#else
        (void)bind_numa;
        (void)allow_numa_fallback;
#endif
        return true;
    }

    // H4 + P3: mlock arena to prevent swap (fatal when require_mlock) + sample page NUMA residency via SYS_move_pages
    bool lock_and_verify_residency(bool do_mlock, bool require_mlock, const char* label) {
        if (!base || bytes == 0) return true;
        if (do_mlock) {
            if (mlock(base, bytes) == 0) {
                locked = true;
            } else {
                const int err = errno;
                std::fprintf(stderr,
                    "[ergo-cpu-moe] %s: mlock(%s, %.2f GiB) failed (errno=%d: %s) "
                    "(set ulimit -l unlimited / --ulimit memlock=-1:-1 to pin against swap)\n",
                    require_mlock ? "ERROR" : "WARN",
                    label, static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0), err, strerror(err));
                if (require_mlock) return false;
            }
        }
#if defined(__linux__) && defined(SYS_move_pages)
        const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const size_t total_pages = bytes / page_sz;
        const size_t sample_n = std::min<size_t>(total_pages, 4096u);
        if (sample_n > 0) {
            std::vector<void*> ptrs(sample_n);
            std::vector<int> status(sample_n, -1);
            const size_t step = std::max<size_t>(1u, total_pages / sample_n);
            for (size_t i = 0; i < sample_n; ++i) {
                ptrs[i] = base + std::min(i * step, total_pages - 1) * page_sz;
            }
            long rc = syscall(SYS_move_pages, 0, sample_n, ptrs.data(), nullptr, status.data(), 0);
            if (rc == 0) {
                size_t on_target = 0, on_other = 0, unmapped = 0;
                size_t per_node[8] = {};
                for (size_t i = 0; i < sample_n; ++i) {
                    int s = status[i];
                    if (s < 0) { ++unmapped; }
                    else {
                        if (s == numa_node) ++on_target;
                        else ++on_other;
                        if (s < 8) ++per_node[s];
                    }
                }
                const double pct = 100.0 * static_cast<double>(on_target) / static_cast<double>(sample_n);
                std::fprintf(stderr,
                    "[ergo-cpu-moe] Residency %s (target node %d, mlock=%d): %.2f%% on target "
                    "(node0=%zu, node1=%zu, other=%zu, unmapped=%zu / %zu sampled)\n",
                    label, numa_node, locked ? 1 : 0, pct,
                    per_node[0], per_node[1], on_other, unmapped, sample_n);
            } else {
                const int err = errno;
                std::fprintf(stderr,
                    "[ergo-cpu-moe] WARN: SYS_move_pages(%s, n=%zu) failed (rc=%ld, errno=%d: %s)\n",
                    label, sample_n, rc, err, strerror(err));
            }
        }
#else
        (void)label;
#endif
        return true;
    }

    ~NumaArena() {
        if (base && bytes) {
            if (locked) (void)munlock(base, bytes);
            munmap(base, bytes);
            base = nullptr;
            bytes = 0;
        }
    }
};

struct TensorSpan {
    std::string file_path;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t data_offset = 0;
    uint64_t nbytes = 0;
};

static inline std::string format_shape(const std::vector<uint64_t>& sh) {
    std::string s = "[";
    for (size_t i = 0; i < sh.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(sh[i]);
    }
    s += "]";
    return s;
}

static inline bool parse_weight_map(
    const std::string& index_path,
    std::unordered_map<std::string, std::string>& out_map
) {
    std::ifstream ifs(index_path);
    if (!ifs) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string s = ss.str();

    size_t pos = s.find("\"weight_map\"");
    if (pos == std::string::npos) return false;
    pos = s.find('{', pos);
    if (pos == std::string::npos) return false;
    ++pos;

    auto read_str = [&](size_t& p, std::string& dst) -> bool {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n' || s[p] == ',' || s[p] == ':')) ++p;
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        dst.clear();
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) ++p;
            dst.push_back(s[p++]);
        }
        if (p >= s.size()) return false;
        ++p;
        return true;
    };

    while (pos < s.size()) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n' || s[pos] == ',')) ++pos;
        if (pos >= s.size() || s[pos] == '}') break;
        std::string key, val;
        if (!read_str(pos, key)) return false;
        if (!read_str(pos, val)) return false;
        out_map.emplace(std::move(key), std::move(val));
    }
    return !out_map.empty();
}

static inline bool read_safetensors_span(
    const std::string& shard_path,
    const std::string& tensor_name,
    TensorSpan& out
) {
    int fd = open(shard_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint64_t hdr_len = 0;
    if (pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0 || hdr_len > (64ull << 20)) {
        close(fd);
        return false;
    }
    std::string hdr(hdr_len, '\0');
    ssize_t got = pread(fd, hdr.data(), hdr_len, 8);
    close(fd);
    if (got != static_cast<ssize_t>(hdr_len)) return false;

    const std::string needle = "\"" + tensor_name + "\"";
    size_t p = hdr.find(needle);
    if (p == std::string::npos) return false;
    size_t obj_beg = hdr.find('{', p + needle.size());
    if (obj_beg == std::string::npos) return false;
    size_t obj_end = hdr.find('}', obj_beg);
    if (obj_end == std::string::npos) return false;
    const std::string obj = hdr.substr(obj_beg, obj_end - obj_beg + 1);

    // Parse "dtype": "..."
    out.dtype.clear();
    size_t dp = obj.find("\"dtype\"");
    if (dp != std::string::npos) {
        size_t q1 = obj.find('"', dp + 7);
        size_t q2 = (q1 != std::string::npos) ? obj.find('"', q1 + 1) : std::string::npos;
        if (q1 != std::string::npos && q2 != std::string::npos) {
            out.dtype = obj.substr(q1 + 1, q2 - q1 - 1);
        }
    }

    // Parse "shape": [d0, d1, ...]
    out.shape.clear();
    size_t sp = obj.find("\"shape\"");
    if (sp != std::string::npos) {
        size_t b1 = obj.find('[', sp + 7);
        size_t b2 = (b1 != std::string::npos) ? obj.find(']', b1 + 1) : std::string::npos;
        if (b1 != std::string::npos && b2 != std::string::npos) {
            const char* cur = obj.c_str() + b1 + 1;
            const char* lim = obj.c_str() + b2;
            while (cur < lim) {
                while (cur < lim && (*cur == ' ' || *cur == ',' || *cur == '\t')) ++cur;
                if (cur >= lim) break;
                char* endp = nullptr;
                unsigned long long dim = strtoull(cur, &endp, 10);
                if (!endp || endp == cur) break;
                out.shape.push_back(static_cast<uint64_t>(dim));
                cur = endp;
            }
        }
    }

    // Parse "data_offsets": [off0, off1]
    size_t op = obj.find("\"data_offsets\"");
    if (op == std::string::npos) return false;
    size_t ob = obj.find('[', op + 14);
    if (ob == std::string::npos) return false;
    char* end1 = nullptr;
    unsigned long long off0 = strtoull(obj.c_str() + ob + 1, &end1, 10);
    if (!end1) return false;
    const char* comma = strchr(end1, ',');
    if (!comma) return false;
    char* end2 = nullptr;
    unsigned long long off1 = strtoull(comma + 1, &end2, 10);
    if (!end2 || off1 < off0) return false;

    out.file_path = shard_path;
    out.data_offset = 8ull + hdr_len + static_cast<uint64_t>(off0);
    out.nbytes = static_cast<uint64_t>(off1 - off0);
    return true;
}

static inline bool pread_exact(int fd, uint8_t* dst, size_t nbytes, uint64_t offset) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n = pread(fd, dst + done, nbytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

static inline size_t count_byte_ff(const uint8_t* ptr, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ptr[i] == 0xFFu) ++c;
    }
    return c;
}

struct ErgoMxfp4Weights {
    uint32_t num_layers = 0;
    uint32_t first_layer_id = 1;
    uint32_t num_experts = ERGO_CPU_MOE_NUM_EXPERTS;
    bool dual_numa = true;
    uint64_t ue8m0_ff_scales_seen = 0;

    NumaArena arena[2];
    std::vector<ExpertWeightsView> table; // [layer_idx * num_experts + expert_id]

    const ExpertWeightsView& get(uint32_t layer_idx, uint32_t expert_id) const {
        return table[static_cast<size_t>(layer_idx) * num_experts + expert_id];
    }

    bool allocate_arenas(
        uint32_t layers,
        uint32_t experts,
        bool use_dual_numa,
        bool bind_numa = true,
        bool allow_numa_fallback = false
    ) {
        num_layers = layers;
        num_experts = experts;
        dual_numa = use_dual_numa;
        const size_t total_experts = static_cast<size_t>(num_layers) * num_experts;
        table.resize(total_experts);

        if (dual_numa) {
            const size_t half_sz = total_experts * kHalfExpertBytes;
            std::fprintf(stderr, "[ergo-cpu-moe] Allocating %.2f GiB/node across 2 NUMA nodes (intermediate split, %zu experts)...\n",
                         static_cast<double>(half_sz) / (1024.0 * 1024.0 * 1024.0), total_experts);
            if (!arena[0].allocate(half_sz, 0, bind_numa, allow_numa_fallback)) return false;
            if (!arena[1].allocate(half_sz, 1, bind_numa, allow_numa_fallback)) return false;
            for (size_t idx = 0; idx < total_experts; ++idx) {
                for (int h = 0; h < 2; ++h) {
                    uint8_t* dst = arena[h].base + idx * kHalfExpertBytes;
                    table[idx].half[h].up_q = dst;
                    table[idx].half[h].up_s = dst + kHalfUpQBytes;
                    table[idx].half[h].dn_q = dst + kHalfUpQBytes + kHalfUpSBytes;
                    table[idx].half[h].dn_s = dst + kHalfUpQBytes + kHalfUpSBytes + kHalfDnQBytes;
                }
            }
        } else {
            const size_t total_sz = total_experts * kExpertBytes;
            std::fprintf(stderr, "[ergo-cpu-moe] Allocating %.2f GiB on NUMA node 0 (single-socket half layout, %zu experts)...\n",
                         static_cast<double>(total_sz) / (1024.0 * 1024.0 * 1024.0), total_experts);
            if (!arena[0].allocate(total_sz, 0, bind_numa, allow_numa_fallback)) return false;
            for (size_t idx = 0; idx < total_experts; ++idx) {
                for (int h = 0; h < 2; ++h) {
                    uint8_t* dst = arena[0].base + (idx * 2 + h) * kHalfExpertBytes;
                    table[idx].half[h].up_q = dst;
                    table[idx].half[h].up_s = dst + kHalfUpQBytes;
                    table[idx].half[h].dn_q = dst + kHalfUpQBytes + kHalfUpSBytes;
                    table[idx].half[h].dn_s = dst + kHalfUpQBytes + kHalfUpSBytes + kHalfDnQBytes;
                }
            }
        }
        return true;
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
        std::unordered_map<std::string, std::string> wmap;
        const std::string idx_path = dir + "/model.safetensors.index.json";
        if (!parse_weight_map(idx_path, wmap)) {
            std::fprintf(stderr, "[ergo-cpu-moe] ERROR: cannot parse %s\n", idx_path.c_str());
            return false;
        }
        if (!allocate_arenas(layers_to_load, ERGO_CPU_MOE_NUM_EXPERTS, use_dual_numa, bind_numa, allow_numa_fallback)) {
            std::fprintf(stderr, "[ergo-cpu-moe] ERROR: mmap arena allocation failed\n");
            return false;
        }

        const std::vector<uint64_t> exp_up_q = {ERGO_CPU_MOE_NUM_EXPERTS, ERGO_CPU_MOE_INTER,  ERGO_CPU_MOE_HIDDEN / 2};
        const std::vector<uint64_t> exp_up_s = {ERGO_CPU_MOE_NUM_EXPERTS, ERGO_CPU_MOE_INTER,  ERGO_CPU_MOE_HIDDEN / 32};
        const std::vector<uint64_t> exp_dn_q = {ERGO_CPU_MOE_NUM_EXPERTS, ERGO_CPU_MOE_HIDDEN, ERGO_CPU_MOE_INTER / 2};
        const std::vector<uint64_t> exp_dn_s = {ERGO_CPU_MOE_NUM_EXPERTS, ERGO_CPU_MOE_HIDDEN, ERGO_CPU_MOE_INTER / 32};

        struct LayerSpans { TensorSpan up_q, up_s, dn_q, dn_s; };
        std::vector<LayerSpans> lspans(num_layers);
        for (uint32_t l = 0; l < num_layers; ++l) {
            const uint32_t ckpt_l = first_layer_id + l;
            const std::string pfx = "layers." + std::to_string(ckpt_l) + ".feed_forward.";
            struct Spec { std::string key; TensorSpan* sp; const std::vector<uint64_t>* shape; size_t bytes; };
            const Spec reqs[4] = {
                {pfx + "up_proj",         &lspans[l].up_q, &exp_up_q, kUpQBytes * num_experts},
                {pfx + "up_proj_scale",   &lspans[l].up_s, &exp_up_s, kUpSBytes * num_experts},
                {pfx + "down_proj",       &lspans[l].dn_q, &exp_dn_q, kDnQBytes * num_experts},
                {pfx + "down_proj_scale", &lspans[l].dn_s, &exp_dn_s, kDnSBytes * num_experts},
            };
            for (const auto& r : reqs) {
                auto it = wmap.find(r.key);
                if (it == wmap.end()) {
                    std::fprintf(stderr, "[ergo-cpu-moe] ERROR: missing key %s in index\n", r.key.c_str());
                    return false;
                }
                if (!read_safetensors_span(dir + "/" + it->second, r.key, *r.sp)) {
                    std::fprintf(stderr, "[ergo-cpu-moe] ERROR: failed reading span for %s\n", r.key.c_str());
                    return false;
                }
                // H3: validate exact dtype ("U8"), shape, and byte length
                if (r.sp->dtype != "U8" || r.sp->shape != *r.shape || r.sp->nbytes != r.bytes) {
                    std::fprintf(stderr,
                        "[ergo-cpu-moe] ERROR: tensor %s mismatch: got dtype=%s shape=%s bytes=%llu, "
                        "expected dtype=U8 shape=%s bytes=%zu\n",
                        r.key.c_str(), r.sp->dtype.c_str(), format_shape(r.sp->shape).c_str(),
                        static_cast<unsigned long long>(r.sp->nbytes),
                        format_shape(*r.shape).c_str(), r.bytes);
                    return false;
                }
            }
            if (l == 0) {
                std::fprintf(stderr,
                    "[ergo-cpu-moe] Verified checkpoint shapes (L%u): up=%s/%s down=%s/%s (all U8)\n",
                    ckpt_l,
                    format_shape(lspans[0].up_q.shape).c_str(),
                    format_shape(lspans[0].up_s.shape).c_str(),
                    format_shape(lspans[0].dn_q.shape).c_str(),
                    format_shape(lspans[0].dn_s.shape).c_str());
            }
        }

        std::atomic<uint32_t> next_layer{0};
        std::atomic<bool> failed{false};
        std::atomic<uint64_t> ff_scales{0};
        const uint32_t nthr = std::min(io_threads, std::max(1u, num_layers));
        std::vector<std::thread> loaders;
        loaders.reserve(nthr);
        for (uint32_t t = 0; t < nthr; ++t) {
            loaders.emplace_back([&]() {
                // R2-P2-2: Never serialize I/O loaders on a single master core!
                if (!loader_cpus.empty()) {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    for (int c : loader_cpus) {
                        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
                    }
                    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                }
                std::vector<uint8_t> dn_q_tmp(kDnQBytes);
                std::vector<uint8_t> dn_s_tmp(kDnSBytes);
                uint64_t local_ff = 0;
                for (;;) {
                    uint32_t l = next_layer.fetch_add(1);
                    if (l >= num_layers || failed.load(std::memory_order_relaxed)) break;
                    const auto& ls = lspans[l];
                    int fd_uq = open(ls.up_q.file_path.c_str(), O_RDONLY);
                    int fd_us = (ls.up_s.file_path == ls.up_q.file_path) ? fd_uq : open(ls.up_s.file_path.c_str(), O_RDONLY);
                    int fd_dq = (ls.dn_q.file_path == ls.up_q.file_path) ? fd_uq : open(ls.dn_q.file_path.c_str(), O_RDONLY);
                    int fd_ds = (ls.dn_s.file_path == ls.dn_q.file_path) ? fd_dq : open(ls.dn_s.file_path.c_str(), O_RDONLY);
                    if (fd_uq < 0 || fd_us < 0 || fd_dq < 0 || fd_ds < 0) {
                        failed.store(true);
                    } else {
                        for (uint32_t e = 0; e < num_experts; ++e) {
                            const auto& v = get(l, e);
                            const uint64_t uq_base = ls.up_q.data_offset + static_cast<uint64_t>(e) * kUpQBytes;
                            const uint64_t us_base = ls.up_s.data_offset + static_cast<uint64_t>(e) * kUpSBytes;
                            const uint64_t dq_base = ls.dn_q.data_offset + static_cast<uint64_t>(e) * kDnQBytes;
                            const uint64_t ds_base = ls.dn_s.data_offset + static_cast<uint64_t>(e) * kDnSBytes;
                            if (!pread_exact(fd_uq, const_cast<uint8_t*>(v.half[0].up_q), kHalfUpQBytes, uq_base) ||
                                !pread_exact(fd_uq, const_cast<uint8_t*>(v.half[1].up_q), kHalfUpQBytes, uq_base + kHalfUpQBytes) ||
                                !pread_exact(fd_us, const_cast<uint8_t*>(v.half[0].up_s), kHalfUpSBytes, us_base) ||
                                !pread_exact(fd_us, const_cast<uint8_t*>(v.half[1].up_s), kHalfUpSBytes, us_base + kHalfUpSBytes) ||
                                !pread_exact(fd_dq, dn_q_tmp.data(), kDnQBytes, dq_base) ||
                                !pread_exact(fd_ds, dn_s_tmp.data(), kDnSBytes, ds_base)) {
                                failed.store(true);
                                break;
                            }
#if defined(__linux__)
                            // H4: Drop file pages from OS page cache immediately after copying into NUMA arenas
                            (void)posix_fadvise(fd_uq, static_cast<off_t>(uq_base), static_cast<off_t>(kUpQBytes), POSIX_FADV_DONTNEED);
                            (void)posix_fadvise(fd_us, static_cast<off_t>(us_base), static_cast<off_t>(kUpSBytes), POSIX_FADV_DONTNEED);
                            (void)posix_fadvise(fd_dq, static_cast<off_t>(dq_base), static_cast<off_t>(kDnQBytes), POSIX_FADV_DONTNEED);
                            (void)posix_fadvise(fd_ds, static_cast<off_t>(ds_base), static_cast<off_t>(kDnSBytes), POSIX_FADV_DONTNEED);
#endif
                            // L1: Count any OCP UE8M0 0xFF (NaN) scale bytes
                            local_ff += count_byte_ff(v.half[0].up_s, kHalfUpSBytes);
                            local_ff += count_byte_ff(v.half[1].up_s, kHalfUpSBytes);
                            local_ff += count_byte_ff(dn_s_tmp.data(), kDnSBytes);

                            uint8_t* dq0 = const_cast<uint8_t*>(v.half[0].dn_q);
                            uint8_t* dq1 = const_cast<uint8_t*>(v.half[1].dn_q);
                            uint8_t* ds0 = const_cast<uint8_t*>(v.half[0].dn_s);
                            uint8_t* ds1 = const_cast<uint8_t*>(v.half[1].dn_s);
                            for (size_t r = 0; r < ERGO_CPU_MOE_HIDDEN; ++r) {
                                const uint8_t* rq = dn_q_tmp.data() + r * kDnRowQBytes;
                                const uint8_t* rs = dn_s_tmp.data() + r * kDnRowSBytes;
                                std::memcpy(dq0 + r * kHalfDnRowQBytes, rq, kHalfDnRowQBytes);
                                std::memcpy(dq1 + r * kHalfDnRowQBytes, rq + kHalfDnRowQBytes, kHalfDnRowQBytes);
                                std::memcpy(ds0 + r * kHalfDnRowSBytes, rs, kHalfDnRowSBytes);
                                std::memcpy(ds1 + r * kHalfDnRowSBytes, rs + kHalfDnRowSBytes, kHalfDnRowSBytes);
                            }
                        }
                    }
                    if (fd_ds >= 0 && fd_ds != fd_dq && fd_ds != fd_uq) close(fd_ds);
                    if (fd_dq >= 0 && fd_dq != fd_uq) close(fd_dq);
                    if (fd_us >= 0 && fd_us != fd_uq) close(fd_us);
                    if (fd_uq >= 0) close(fd_uq);
                    if (!failed.load() && ((l + 1) % 8 == 0 || l + 1 == num_layers)) {
                        std::fprintf(stderr, "[ergo-cpu-moe] Loaded %u / %u MoE layers (split across %d NUMA node%s)...\n",
                                     l + 1, num_layers, dual_numa ? 2 : 1, dual_numa ? "s" : "");
                    }
                }
                ff_scales.fetch_add(local_ff, std::memory_order_relaxed);
            });
        }
        for (auto& th : loaders) th.join();
        if (failed.load()) return false;

        ue8m0_ff_scales_seen = ff_scales.load(std::memory_order_relaxed);
        std::fprintf(stderr, "[ergo-cpu-moe] UE8M0 0xFF (NaN) scale bytes seen at load: %llu\n",
                     static_cast<unsigned long long>(ue8m0_ff_scales_seen));
        if (!arena[0].lock_and_verify_residency(do_mlock, require_mlock, "arena0")) return false;
        if (dual_numa && !arena[1].lock_and_verify_residency(do_mlock, require_mlock, "arena1")) return false;
        return true;
    }
};

} // namespace ergo_cpu
