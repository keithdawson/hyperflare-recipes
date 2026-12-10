// SPDX-License-Identifier: Apache-2.0
// Pandora Native Dual-Socket NUMA MXFP4 CPU MoE Sidecar (`ergo-cpu-moe`).
//
// Architecture:
//   - Improvement 1: Intermediate-dimension split (2048 + 2048) across NUMA 0 and NUMA 1.
//       Round 1: h_n = W_up[half_n] @ x fused with a_n = bf16(relu(h_n)^2)
//       Round 2: y_n = W_dn[:, half_n] @ a_n + atomic second-finisher BF16 reduction -> out_bf16
//   - B1/B2/M2/M4: Independent per-rank mailbox servicing (ZERO all-rank barrier!), attach
//       handshake + monotonic heartbeat on cache line 3 (ErgoCpuMoeStats), full per-rank route
//       and layer validation, opportunistic same-layer coalescing with parallel deduplicated
//       BF16->f32 token conversion across ready ranks.
//   - H2: Hybrid spin + FUTEX_WAIT_PRIVATE worker pool (~0% idle CPU after idle_spin_us).
//   - H3: Real-checkpoint `--parity` verification mode against unsplit scalar reference + JSON dump.
//   - H4/L1/L4: Strict MPOL_BIND, move_pages residency report, fadvise DONTNEED, mlock, UE8M0 0xFF
//       scale accounting, and NUMA-local first-touch scratch allocation.
//   - EXL3: `--format exl3` (auto-detected from model-experts-01.safetensors) computes cold experts from
//       the same Mia-AiLab ExLlamaV3 `mcg` weights the GPUs use (exl3_kernels.hpp / exl3_loader.hpp):
//       x_rot = H128(x * suh_up) once per token per layer; per socket half and 128-row block
//       z = H128(bf16(relu(H128(W~up x_rot) * svh_up)^2) * suh_dn); then y = H128(W~dn z (both halves)) * svh_dn.
//       Same mailbox ABI, same split, ~315 GiB of RAM instead of ~535 GiB.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <random>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>
#include <vector>

#ifndef TMPFS_MAGIC
#define TMPFS_MAGIC 0x01021994u
#endif

#include "ergo_cpu_moe_abi.h"
#include "exl3_loader.hpp"
#include "mxfp4_kernels.hpp"
#include "numa_pool.hpp"
#include "safetensors_loader.hpp"

using namespace ergo_cpu;

enum class WeightFormat : uint32_t {
    Mxfp4 = ERGO_CPU_MOE_WEIGHTS_MXFP4,
    Exl3Mcg = ERGO_CPU_MOE_WEIGHTS_EXL3_MCG,
};

static const char* format_name(WeightFormat f) {
    return f == WeightFormat::Exl3Mcg ? "EXL3 mcg (Mia-AiLab)" : "MXFP4 (Amazon-FMR)";
}

// Published to ErgoCpuMoeStats.weight_format on attach (informational for Helios / operators).
static uint32_t g_weight_format = ERGO_CPU_MOE_WEIGHTS_MXFP4;

static std::atomic<bool> g_shutdown{false};
static void handle_signal(int) { g_shutdown.store(true, std::memory_order_release); }

static std::vector<int> parse_cpu_list(const std::string& spec) {
    std::vector<int> out;
    size_t pos = 0;
    while (pos < spec.size()) {
        size_t comma = spec.find(',', pos);
        std::string tok = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
        size_t dash = tok.find('-');
        if (dash == std::string::npos) {
            if (!tok.empty()) out.push_back(std::stoi(tok));
        } else {
            int a = std::stoi(tok.substr(0, dash));
            int b = std::stoi(tok.substr(dash + 1));
            for (int c = a; c <= b; ++c) out.push_back(c);
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

static std::vector<uint32_t> parse_u32_csv(const std::string& spec) {
    std::vector<uint32_t> out;
    size_t pos = 0;
    while (pos < spec.size()) {
        size_t comma = spec.find(',', pos);
        std::string tok = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
        if (!tok.empty()) out.push_back(static_cast<uint32_t>(std::stoul(tok)));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

struct RankMailbox {
    int fd = -1;
    uint8_t* base = nullptr;
    size_t bytes = ERGO_CPU_MOE_TOTAL_BYTES;

    bool map_file(const std::string& path, bool create_if_missing) {
        // P3: O_NOFOLLOW prevents symlink clobbering; 0660 + fchmod avoids world-writable mailbox files.
        int flags = O_RDWR | O_NOFOLLOW | (create_if_missing ? O_CREAT : 0);
        fd = open(path.c_str(), flags, 0660);
        if (fd < 0) return false;
        (void)fchmod(fd, 0660);
        struct stat st{};
        if (fstat(fd, &st) != 0) { close(fd); fd = -1; return false; }
        if (!S_ISREG(st.st_mode)) { errno = EINVAL; close(fd); fd = -1; return false; }
        if (static_cast<size_t>(st.st_size) < bytes) {
            if (ftruncate(fd, static_cast<off_t>(bytes)) != 0) { close(fd); fd = -1; return false; }
        }
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { close(fd); fd = -1; return false; }
        base = static_cast<uint8_t*>(p);
        return true;
    }

    ~RankMailbox() {
        if (base) munmap(base, bytes);
        if (fd >= 0) close(fd);
    }

    ErgoCpuMoeCtrl*      ctrl()     const { return reinterpret_cast<ErgoCpuMoeCtrl*>(base + ERGO_CPU_MOE_OFF_CTRL); }
    ErgoCpuMoeReq*       req()      const { return reinterpret_cast<ErgoCpuMoeReq*>(base + ERGO_CPU_MOE_OFF_REQ); }
    ErgoCpuMoeReady*     ready()    const { return reinterpret_cast<ErgoCpuMoeReady*>(base + ERGO_CPU_MOE_OFF_READY); }
    ErgoCpuMoeStats*     stats()    const { return reinterpret_cast<ErgoCpuMoeStats*>(base + ERGO_CPU_MOE_OFF_STATS); }
    ErgoCpuMoeRouteDesc* routes()   const { return reinterpret_cast<ErgoCpuMoeRouteDesc*>(base + ERGO_CPU_MOE_OFF_ROUTES); }
    uint16_t*            in_bf16()  const { return reinterpret_cast<uint16_t*>(base + ERGO_CPU_MOE_OFF_IN_BF16); }
    uint16_t*            out_bf16() const { return reinterpret_cast<uint16_t*>(base + ERGO_CPU_MOE_OFF_OUT_BF16); }
};

// R2-P1-1: Single-instance flock guard (acquired BEFORE loading 535 GiB of weights!).
static int acquire_instance_lock(const std::string& shm_dir) {
    const std::string lock_path = shm_dir + "/.ergo-cpu-moe.lock";
    int fd = open(lock_path.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0660);
    if (fd < 0) {
        std::fprintf(stderr, "[ergo-cpu-moe] FATAL: cannot open lock file %s: %s\n",
                     lock_path.c_str(), strerror(errno));
        return -1;
    }
    (void)fchmod(fd, 0660);
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        int err = errno;
        char pid_buf[64] = {};
        ssize_t nr = pread(fd, pid_buf, sizeof(pid_buf) - 1, 0);
        if (nr > 0) {
            pid_buf[nr] = '\0';
            while (nr > 0 && (pid_buf[nr - 1] == '\n' || pid_buf[nr - 1] == '\r')) pid_buf[--nr] = '\0';
        }
        std::fprintf(stderr,
            "[ergo-cpu-moe] FATAL: another ergo-cpu-moe instance already holds %s (holder pid=%s, errno=%d: %s)\n",
            lock_path.c_str(), (nr > 0 && pid_buf[0]) ? pid_buf : "unknown", err, strerror(err));
        close(fd);
        return -1;
    }
    (void)ftruncate(fd, 0);
    char my_pid[64];
    int n = std::snprintf(my_pid, sizeof(my_pid), "%d\n", static_cast<int>(getpid()));
    if (n > 0) (void)pwrite(fd, my_pid, static_cast<size_t>(n), 0);
    return fd;
}

// R2-P1-3: Verify mailbox directory resides on tmpfs (never disk-backed XFS/ext4 for GPU pin_user_pages!).
static bool check_shm_dir_tmpfs(const std::string& shm_dir, bool require_tmpfs) {
    struct statfs sfs{};
    if (statfs(shm_dir.c_str(), &sfs) != 0) {
        std::fprintf(stderr, "[ergo-cpu-moe] WARN: statfs(%s) failed: %s\n",
                     shm_dir.c_str(), strerror(errno));
        return !require_tmpfs;
    }
    const unsigned long ftype = static_cast<unsigned long>(sfs.f_type);
    const bool is_tmpfs = (ftype == static_cast<unsigned long>(TMPFS_MAGIC));
    std::fprintf(stderr, "[ergo-cpu-moe] Mailbox directory %s filesystem: %s (f_type=0x%lx)\n",
                 shm_dir.c_str(), is_tmpfs ? "tmpfs" : "NON-TMPFS", ftype);
    if (!is_tmpfs) {
        std::fprintf(stderr,
            "[ergo-cpu-moe] %s: %s is NOT on tmpfs (f_type=0x%lx)! Pinning regular disk-backed files "
            "with NVIDIA cuMemHostRegister violates Linux pin_user_pages rules and causes root-disk writeback. "
            "Mount tmpfs (`mount -t tmpfs -o size=256m,mode=1770 tmpfs %s`) or use /dev/shm/ergo_cpu_moe.\n",
            require_tmpfs ? "FATAL" : "WARN", shm_dir.c_str(), ftype, shm_dir.c_str());
        if (require_tmpfs) return false;
    }
    return true;
}

struct RankState {
    uint64_t attached_session = 0;
    uint64_t expected_seq = 1;
    uint64_t total_layers = 0;
    uint64_t total_cold = 0;
    uint64_t total_ovf = 0;
    uint64_t bad_abi_session = 0;
};

// R2-P1-2 + P3: Per-rank attach handshake, ABI version/dims validation, and explicit abandoned_seq re-sync.
// Returns true iff this rank is currently attached and enabled == 1 (drives master spin policy R2-P2-1).
// `inject_stale_en` is strictly for unit self-testing the R2-P1-2 interleaving (-1 in production).
static bool poll_rank_attach_and_sync(
    uint32_t r,
    ErgoCpuMoeCtrl* c,
    ErgoCpuMoeReq* rq,
    ErgoCpuMoeReady* rd,
    ErgoCpuMoeStats* st,
    RankState& rs,
    uint64_t now_ns,
    bool do_hb,
    int inject_stale_en = -1
) {
    const uint32_t mg = __atomic_load_n(&c->magic, __ATOMIC_ACQUIRE);
    const uint64_t sid = __atomic_load_n(&c->session_id, __ATOMIC_ACQUIRE);
    if (mg != ERGO_CPU_MOE_MAGIC || sid == 0ull) {
        if (rs.attached_session != 0ull) {
            rs.attached_session = 0ull;
            __atomic_store_n(&st->daemon_state, ERGO_CPU_MOE_DAEMON_DETACHED, __ATOMIC_RELEASE);
        }
        return false;
    }
    // P3: Validate ABI version and geometry before attaching!
    const uint32_t ver = __atomic_load_n(&c->version, __ATOMIC_ACQUIRE);
    const uint32_t hid = c->hidden_size;
    const uint32_t mtok = c->max_tokens;
    const uint32_t mrot = c->max_cold_routes;
    if (ver != ERGO_CPU_MOE_VERSION || hid != ERGO_CPU_MOE_HIDDEN ||
        mtok != ERGO_CPU_MOE_MAX_TOKENS || mrot != ERGO_CPU_MOE_MAX_ROUTES) {
        if (rs.bad_abi_session != sid) {
            rs.bad_abi_session = sid;
            rs.attached_session = 0ull;
            __atomic_store_n(&st->daemon_state, ERGO_CPU_MOE_DAEMON_ERROR, __ATOMIC_RELEASE);
            std::fprintf(stderr,
                "[ergo-cpu-moe] ERROR: rank %u ABI mismatch (got ver=%u H=%u T=%u R=%u; "
                "expected ver=%u H=%u T=%u R=%u); refusing attach.\n",
                r, ver, hid, mtok, mrot,
                ERGO_CPU_MOE_VERSION, ERGO_CPU_MOE_HIDDEN, ERGO_CPU_MOE_MAX_TOKENS, ERGO_CPU_MOE_MAX_ROUTES);
        }
        return false;
    }

    const uint32_t en = (inject_stale_en >= 0)
        ? static_cast<uint32_t>(inject_stale_en)
        : __atomic_load_n(&c->enabled, __ATOMIC_ACQUIRE);
    const uint64_t cur_req = __atomic_load_n(&rq->req_seq, __ATOMIC_ACQUIRE);
    const uint64_t cur_ready = __atomic_load_n(&rd->ready_seq, __ATOMIC_ACQUIRE);
    const uint64_t abandoned = __atomic_load_n(&c->abandoned_seq, __ATOMIC_ACQUIRE);

    if (sid != rs.attached_session) {
        rs.attached_session = sid;
        rs.bad_abi_session = 0ull;
        // R2-P1-2: Sync ONLY up to GPU-explicit `abandoned_seq` (never blindly up to `cur_req`!),
        // and re-verify `enabled == 0` with Acquire after reading `abandoned_seq`.
        if (en == 0u && cur_ready < abandoned && abandoned <= cur_req &&
            __atomic_load_n(&c->enabled, __ATOMIC_ACQUIRE) == 0u) {
            rd->status = ERGO_CPU_MOE_STATUS_OK;
            __atomic_store_n(&rd->ready_seq, abandoned, __ATOMIC_RELEASE);
            rs.expected_seq = abandoned + 1ull;
        } else {
            rs.expected_seq = cur_ready + 1ull;
        }
        __atomic_store_n(&st->attached_session_id, sid, __ATOMIC_RELEASE);
        __atomic_store_n(&st->weight_format, g_weight_format, __ATOMIC_RELEASE);
        __atomic_store_n(&st->daemon_state, ERGO_CPU_MOE_DAEMON_ATTACHED, __ATOMIC_RELEASE);
        __atomic_store_n(&st->heartbeat_ns, now_ns, __ATOMIC_RELEASE);
        std::fprintf(stderr,
            "[ergo-cpu-moe] Rank %u attached to session 0x%016llx (enabled=%u, req=%llu, ready=%llu, abandoned=%llu, expected=%llu).\n",
            r, static_cast<unsigned long long>(sid), en,
            static_cast<unsigned long long>(cur_req),
            static_cast<unsigned long long>(cur_ready),
            static_cast<unsigned long long>(abandoned),
            static_cast<unsigned long long>(rs.expected_seq));
    } else if (en == 0u && abandoned >= rs.expected_seq && abandoned <= cur_req &&
               __atomic_load_n(&c->enabled, __ATOMIC_ACQUIRE) == 0u) {
        // R2-P1-2: Explicit GPU-timeout abandonment sync; NEVER skips a post-rearm active request!
        rd->status = ERGO_CPU_MOE_STATUS_OK;
        __atomic_store_n(&rd->ready_seq, abandoned, __ATOMIC_RELEASE);
        rs.expected_seq = abandoned + 1ull;
        __atomic_store_n(&st->heartbeat_ns, now_ns, __ATOMIC_RELEASE);
        std::fprintf(stderr,
            "[ergo-cpu-moe] Rank %u synced GPU-abandoned seq=%llu (ready for Helios watchdog re-arm).\n",
            r, static_cast<unsigned long long>(abandoned));
    } else if (do_hb) {
        __atomic_store_n(&st->heartbeat_ns, now_ns, __ATOMIC_RELEASE);
    }
    return __atomic_load_n(&c->enabled, __ATOMIC_ACQUIRE) != 0u;
}

struct ExpertJob {
    uint32_t expert_id;
    uint32_t count;        // routes hitting this expert
    uint32_t route_offset; // start index in flat route arrays
};

struct RowTask {
    uint32_t job_idx;
    uint32_t row_begin;
    uint32_t row_end;
};

// Shared layer dispatch state across BOTH halves (half 0 on NUMA 0, half 1 on NUMA 1).
struct SharedSplitDispatch {
    static constexpr uint32_t kUpRowTile = 64u;  // MXFP4: 2048 / 64 = 32 tiles per expert per socket
    static constexpr uint32_t kUpRowTileExl3 = kExl3Block; // EXL3: 128 (one Hadamard block) -> 16 tiles
    static constexpr uint32_t kDnRowTile = 128u; // 8192 / 128 = 64 tiles per expert per socket

    CpuIsa isa = CpuIsa::Scalar;
    WeightFormat fmt = WeightFormat::Mxfp4;
    const ErgoMxfp4Weights* weights = nullptr;
    const ErgoExl3Weights* exl3 = nullptr;
    bool exl3_simd = false;       // AVX-512 VBMI path (else scalar reference)
    bool exl3_exact_f16 = false;  // round each decoded weight to fp16 exactly as exllamav3 (slower)
    uint32_t layer_idx = 0;

    std::vector<const float*> x_even;
    std::vector<const float*> x_odd;
    std::vector<const float*> x_rot;  // EXL3: H128(x * suh_up) per route, [8192] f32
    std::vector<uint16_t*>    out_bf16_dst;
    std::vector<ExpertJob>    jobs;
    std::vector<RowTask>      up_tasks; // rows in [0..2048) per job
    std::vector<RowTask>      dn_tasks; // rows in [0..8192) per job

    // Per-half scratch buffers (L4: half 0 first-touched on node 0, half 1 first-touched on node 1)
    struct HalfScratch {
        std::vector<float> h_buf;      // [max_routes * 2048]
        std::vector<float> a_even_buf; // [max_routes * 1024]
        std::vector<float> a_odd_buf;  // [max_routes * 1024]
        std::vector<float> y_buf;      // [max_routes * 8192]
        std::vector<float*> h_ptrs;
        std::vector<const float*> ae_ptrs;
        std::vector<const float*> ao_ptrs;
        std::vector<float*> y_ptrs;
        alignas(64) std::atomic<uint32_t> up_cursor{0};
        alignas(64) std::atomic<uint32_t> dn_cursor{0};
    } half[2];

    std::vector<std::atomic<uint32_t>> dn_tile_done;

    void allocate_half(int h, uint32_t max_routes) {
        if (half[h].h_buf.size() >= static_cast<size_t>(max_routes) * ERGO_CPU_MOE_HALF_INTER) return;
        half[h].h_buf.assign(static_cast<size_t>(max_routes) * ERGO_CPU_MOE_HALF_INTER, 0.0f);
        half[h].a_even_buf.assign(static_cast<size_t>(max_routes) * (ERGO_CPU_MOE_HALF_INTER / 2), 0.0f);
        half[h].a_odd_buf.assign(static_cast<size_t>(max_routes) * (ERGO_CPU_MOE_HALF_INTER / 2), 0.0f);
        half[h].y_buf.assign(static_cast<size_t>(max_routes) * ERGO_CPU_MOE_HIDDEN, 0.0f);
        half[h].h_ptrs.reserve(max_routes);
        half[h].ae_ptrs.reserve(max_routes);
        half[h].ao_ptrs.reserve(max_routes);
        half[h].y_ptrs.reserve(max_routes);
    }

    void ensure_capacity(uint32_t max_routes) {
        allocate_half(0, max_routes);
        allocate_half(1, max_routes);
        x_even.reserve(max_routes);
        x_odd.reserve(max_routes);
        x_rot.reserve(max_routes);
        out_bf16_dst.reserve(max_routes);
    }

    void reset_for_layer(uint32_t l_idx) {
        layer_idx = l_idx;
        x_even.clear();
        x_odd.clear();
        x_rot.clear();
        out_bf16_dst.clear();
        jobs.clear();
        up_tasks.clear();
        dn_tasks.clear();
        for (int h = 0; h < 2; ++h) {
            half[h].h_ptrs.clear();
            half[h].ae_ptrs.clear();
            half[h].ao_ptrs.clear();
            half[h].y_ptrs.clear();
            half[h].up_cursor.store(0, std::memory_order_relaxed);
            half[h].dn_cursor.store(0, std::memory_order_relaxed);
        }
    }

    void build_tasks() {
        const uint32_t n_routes = static_cast<uint32_t>(out_bf16_dst.size());
        const uint32_t up_tile = (fmt == WeightFormat::Exl3Mcg) ? kUpRowTileExl3 : kUpRowTile;
        ensure_capacity(std::max(1u, n_routes));
        for (int h = 0; h < 2; ++h) {
            for (uint32_t i = 0; i < n_routes; ++i) {
                half[h].h_ptrs.push_back(half[h].h_buf.data() + static_cast<size_t>(i) * ERGO_CPU_MOE_HALF_INTER);
                half[h].ae_ptrs.push_back(half[h].a_even_buf.data() + static_cast<size_t>(i) * (ERGO_CPU_MOE_HALF_INTER / 2));
                half[h].ao_ptrs.push_back(half[h].a_odd_buf.data() + static_cast<size_t>(i) * (ERGO_CPU_MOE_HALF_INTER / 2));
                half[h].y_ptrs.push_back(half[h].y_buf.data() + static_cast<size_t>(i) * ERGO_CPU_MOE_HIDDEN);
            }
        }
        for (uint32_t ji = 0; ji < jobs.size(); ++ji) {
            for (uint32_t r = 0; r < ERGO_CPU_MOE_HALF_INTER; r += up_tile) {
                up_tasks.push_back({ji, r, std::min(r + up_tile, ERGO_CPU_MOE_HALF_INTER)});
            }
            for (uint32_t r = 0; r < ERGO_CPU_MOE_HIDDEN; r += kDnRowTile) {
                dn_tasks.push_back({ji, r, std::min(r + kDnRowTile, ERGO_CPU_MOE_HIDDEN)});
            }
        }
        if (dn_tile_done.size() < dn_tasks.size()) {
            std::vector<std::atomic<uint32_t>> fresh(dn_tasks.size());
            dn_tile_done.swap(fresh);
        }
        for (size_t i = 0; i < dn_tasks.size(); ++i) {
            dn_tile_done[i].store(0u, std::memory_order_relaxed);
        }
    }
};

struct HalfCallArg {
    SharedSplitDispatch* disp;
    int half_id;
    bool dual_pool;
};

struct TouchHalfArg {
    SharedSplitDispatch* disp;
    int half_id;
    uint32_t max_routes;
};

static void worker_touch_half_scratch(uint32_t tid, uint32_t /*nthr*/, void* opaque) {
    if (tid != 0u) return;
    auto* a = static_cast<TouchHalfArg*>(opaque);
    a->disp->allocate_half(a->half_id, a->max_routes);
}

// Parallel deduplicated BF16->f32 even/odd conversion across worker pool (M2)
struct DeinterleaveWork {
    const uint16_t* src_ptrs[ERGO_CPU_MOE_MAX_TOKENS];
    float* dst_even_ptrs[ERGO_CPU_MOE_MAX_TOKENS];
    float* dst_odd_ptrs[ERGO_CPU_MOE_MAX_TOKENS];
    uint32_t count = 0;
};

static void worker_deinterleave_tokens(uint32_t tid, uint32_t nthr, void* opaque) {
    auto* w = static_cast<DeinterleaveWork*>(opaque);
    for (uint32_t i = tid; i < w->count; i += nthr) {
        deinterleave_bf16_to_f32(w->src_ptrs[i], w->dst_even_ptrs[i], w->dst_odd_ptrs[i], ERGO_CPU_MOE_HIDDEN);
    }
}

// EXL3 input rotation: x_rot = H128(bf16 x * suh_up[layer]) per unique token (parallel across tokens).
struct RotateWork {
    const uint16_t* src_ptrs[ERGO_CPU_MOE_MAX_TOKENS];
    float* dst_ptrs[ERGO_CPU_MOE_MAX_TOKENS];
    const float* suh_up = nullptr;
    uint32_t count = 0;
};

static void exl3_rotate_token(const uint16_t* x_bf16, const float* suh_up, float* dst) {
    for (uint32_t i = 0; i < ERGO_CPU_MOE_HIDDEN; ++i) dst[i] = bf16_to_f32(x_bf16[i]) * suh_up[i];
    for (uint32_t b = 0; b < ERGO_CPU_MOE_HIDDEN; b += kExl3Block) exl3_fwht128(dst + b);
}

static void worker_rotate_tokens(uint32_t tid, uint32_t nthr, void* opaque) {
    auto* w = static_cast<RotateWork*>(opaque);
    for (uint32_t i = tid; i < w->count; i += nthr) exl3_rotate_token(w->src_ptrs[i], w->suh_up, w->dst_ptrs[i]);
}

// EXL3 Phase A on one 128-row block of this socket's half:
//   h' = W~up[:, block] x_rot -> h = H128(h') * svh_up -> a = bf16(relu(h)^2) -> z = H128(a * suh_dn)  (in place)
static void exl3_half_up_task(SharedSplitDispatch* d, int h, const RowTask& t, const ExpertJob& j) {
    const auto& L = d->exl3->layers[d->layer_idx];
    const auto& w = d->exl3->get(d->layer_idx, j.expert_id).half[h];
    auto& hs = d->half[h];
    float* const* hp = hs.h_ptrs.data() + j.route_offset;
    exl3_gemm_cols(d->exl3_simd, w.up_cols, L.bits_up, kExl3UpKt,
                   d->x_rot.data() + j.route_offset, hp, j.count,
                   t.row_begin / 16u, t.row_end / 16u, d->exl3_exact_f16);
    for (uint32_t m = 0; m < j.count; ++m) {
        float* v = hp[m] + t.row_begin;
        exl3_fwht128(v);
        for (uint32_t i = 0; i < kExl3Block; ++i) {
            const float u = v[i] * w.svh_up[t.row_begin + i];
            v[i] = (u > 0.0f ? bf16_round_f32(u * u) : 0.0f) * w.suh_dn[t.row_begin + i];
        }
        exl3_fwht128(v);
    }
}

// EXL3 Phase B on one 128-row block of the hidden output: this half's partial y' = W~dn[half, block] z_half.
static void exl3_half_down_task(SharedSplitDispatch* d, int h, const RowTask& t, const ExpertJob& j) {
    const auto& L = d->exl3->layers[d->layer_idx];
    const auto& w = d->exl3->get(d->layer_idx, j.expert_id).half[h];
    auto& hs = d->half[h];
    exl3_gemm_cols(d->exl3_simd, w.dn_cols, L.bits_dn, kExl3HalfDnKt,
                   reinterpret_cast<const float* const*>(hs.h_ptrs.data() + j.route_offset),
                   hs.y_ptrs.data() + j.route_offset, j.count,
                   t.row_begin / 16u, t.row_end / 16u, d->exl3_exact_f16);
}

// EXL3 second finisher: y = H128(y'_0 + y'_1) * svh_dn -> bf16
static void exl3_finish_down_block(SharedSplitDispatch* d, int h, const RowTask& t, const ExpertJob& j) {
    const float* svh_dn = d->exl3->get(d->layer_idx, j.expert_id).half[h].svh_dn;
    float blk[kExl3Block];
    for (uint32_t m = 0; m < j.count; ++m) {
        const float* y0 = d->half[0].y_ptrs[j.route_offset + m] + t.row_begin;
        const float* y1 = d->half[1].y_ptrs[j.route_offset + m] + t.row_begin;
        for (uint32_t i = 0; i < kExl3Block; ++i) blk[i] = y0[i] + y1[i];
        exl3_fwht128(blk);
        uint16_t* dst = d->out_bf16_dst[j.route_offset + m] + t.row_begin;
        for (uint32_t i = 0; i < kExl3Block; ++i) dst[i] = f32_to_bf16_rne(blk[i] * svh_dn[t.row_begin + i]);
    }
}

// Phase A: Fused W_up[half_id] @ x + bf16(relu(h)^2) + even/odd deinterleave
static void worker_half_up_relu2(uint32_t /*tid*/, uint32_t /*nthreads*/, void* opaque) {
    auto* arg = static_cast<HalfCallArg*>(opaque);
    auto* d = arg->disp;
    const int h = arg->half_id;
    auto& hs = d->half[h];
    const uint32_t n_up = static_cast<uint32_t>(d->up_tasks.size());
    for (;;) {
        const uint32_t ti = hs.up_cursor.fetch_add(1, std::memory_order_relaxed);
        if (ti >= n_up) break;
        const auto& t = d->up_tasks[ti];
        const auto& j = d->jobs[t.job_idx];
        if (d->fmt == WeightFormat::Exl3Mcg) {
            exl3_half_up_task(d, h, t, j);
            continue;
        }
        const auto& w = d->weights->get(d->layer_idx, j.expert_id).half[h];
        mxfp4_gemm_rows(
            d->isa,
            w.up_q, w.up_s,
            d->x_even.data() + j.route_offset,
            d->x_odd.data() + j.route_offset,
            hs.h_ptrs.data() + j.route_offset,
            j.count, t.row_begin, t.row_end, ERGO_CPU_MOE_HIDDEN
        );
        const uint32_t pair_beg = t.row_begin >> 1;
        const uint32_t pair_end = t.row_end >> 1;
        for (uint32_t m = 0; m < j.count; ++m) {
            const float* hp = hs.h_ptrs[j.route_offset + m];
            float* ae = const_cast<float*>(hs.ae_ptrs[j.route_offset + m]);
            float* ao = const_cast<float*>(hs.ao_ptrs[j.route_offset + m]);
            for (uint32_t p = pair_beg; p < pair_end; ++p) {
                float v0 = hp[2u * p];
                float v1 = hp[2u * p + 1u];
                ae[p] = (v0 > 0.0f) ? bf16_round_f32(v0 * v0) : 0.0f;
                ao[p] = (v1 > 0.0f) ? bf16_round_f32(v1 * v1) : 0.0f;
            }
        }
    }
}

// Phase B: W_dn[:, half_id] @ a_half + lock-free atomic second-finisher reduction into out_bf16
static void worker_half_down_reduce(uint32_t /*tid*/, uint32_t /*nthreads*/, void* opaque) {
    auto* arg = static_cast<HalfCallArg*>(opaque);
    auto* d = arg->disp;
    const int h = arg->half_id;
    auto& hs = d->half[h];
    const uint32_t n_dn = static_cast<uint32_t>(d->dn_tasks.size());
    for (;;) {
        const uint32_t ti = hs.dn_cursor.fetch_add(1, std::memory_order_relaxed);
        if (ti >= n_dn) break;
        const auto& t = d->dn_tasks[ti];
        const auto& j = d->jobs[t.job_idx];
        if (d->fmt == WeightFormat::Exl3Mcg) {
            exl3_half_down_task(d, h, t, j);
            if (d->dn_tile_done[ti].fetch_add(1u, std::memory_order_acq_rel) == 1u) {
                exl3_finish_down_block(d, h, t, j);
            }
            continue;
        }
        const auto& w = d->weights->get(d->layer_idx, j.expert_id).half[h];
        mxfp4_gemm_rows(
            d->isa,
            w.dn_q, w.dn_s,
            hs.ae_ptrs.data() + j.route_offset,
            hs.ao_ptrs.data() + j.route_offset,
            hs.y_ptrs.data() + j.route_offset,
            j.count, t.row_begin, t.row_end, ERGO_CPU_MOE_HALF_INTER
        );
        uint32_t prev = d->dn_tile_done[ti].fetch_add(1u, std::memory_order_acq_rel);
        if (prev == 1u) {
            for (uint32_t m = 0; m < j.count; ++m) {
                const float* y0 = d->half[0].y_ptrs[j.route_offset + m];
                const float* y1 = d->half[1].y_ptrs[j.route_offset + m];
                uint16_t* dst = d->out_bf16_dst[j.route_offset + m];
                for (uint32_t r = t.row_begin; r < t.row_end; ++r) {
                    dst[r] = f32_to_bf16_rne(y0[r] + y1[r]);
                }
            }
        }
    }
}

static void worker_single_socket_up(uint32_t tid, uint32_t nthr, void* opaque) {
    auto* d = static_cast<SharedSplitDispatch*>(opaque);
    HalfCallArg a0{d, 0, false}, a1{d, 1, false};
    worker_half_up_relu2(tid, nthr, &a0);
    worker_half_up_relu2(tid, nthr, &a1);
}

static void worker_single_socket_down(uint32_t tid, uint32_t nthr, void* opaque) {
    auto* d = static_cast<SharedSplitDispatch*>(opaque);
    HalfCallArg a0{d, 0, false}, a1{d, 1, false};
    worker_half_down_reduce(tid, nthr, &a0);
    worker_half_down_reduce(tid, nthr, &a1);
}

struct LayerEvalStats {
    uint32_t total_routes = 0;
    uint32_t cold_routes = 0;
    uint32_t overflow_routes = 0;
    uint32_t per_rank_cold[16] = {};
    uint32_t per_rank_ovf[16] = {};
};

// B2 + M4: Full per-rank request & route bounds validation before touching weights/outputs.
static uint32_t validate_rank_request(
    uint32_t rank,
    uint32_t expected_world_size,
    uint32_t num_loaded_layers,
    const RankMailbox& mb,
    bool check_ctrl_world
) {
    if (check_ctrl_world) {
        const auto* c = mb.ctrl();
        if (c->world_size != expected_world_size || c->rank != rank) {
            return ERGO_CPU_MOE_STATUS_BAD_WORLD;
        }
    }
    const auto* rq = mb.req();
    if (rq->layer_idx >= num_loaded_layers) {
        return ERGO_CPU_MOE_STATUS_BAD_LAYER;
    }
    const uint32_t n_routes = rq->num_cold_routes;
    const uint32_t n_toks = rq->num_cold_tokens;
    if (n_routes > ERGO_CPU_MOE_MAX_ROUTES || n_toks > ERGO_CPU_MOE_MAX_TOKENS) {
        return ERGO_CPU_MOE_STATUS_BAD_ROUTE;
    }
    if (n_routes == 0u) return ERGO_CPU_MOE_STATUS_OK;

    const uint32_t exp_per_rank = (expected_world_size > 0u && ERGO_CPU_MOE_NUM_EXPERTS % expected_world_size == 0u)
        ? (ERGO_CPU_MOE_NUM_EXPERTS / expected_world_size)
        : ERGO_CPU_MOE_NUM_EXPERTS;
    uint8_t seen_out[ERGO_CPU_MOE_MAX_ROUTES] = {};
    const auto* rdescs = mb.routes();
    for (uint32_t i = 0; i < n_routes; ++i) {
        const uint32_t ge = rdescs[i].global_expert_id;
        const uint32_t lt = rdescs[i].local_tok_idx;
        const uint32_t ot = rdescs[i].orig_tok_idx & ERGO_CPU_MOE_ROUTE_TOK_MASK;
        const uint32_t orow = rdescs[i].out_row_idx;
        if (ge >= ERGO_CPU_MOE_NUM_EXPERTS) return ERGO_CPU_MOE_STATUS_BAD_ROUTE;
        if (check_ctrl_world && expected_world_size > 1u && (ge / exp_per_rank) != rank) {
            return ERGO_CPU_MOE_STATUS_BAD_ROUTE;
        }
        if (lt >= n_toks || ot >= ERGO_CPU_MOE_MAX_TOKENS || orow >= n_routes) {
            return ERGO_CPU_MOE_STATUS_BAD_ROUTE;
        }
        if (seen_out[orow] != 0u) return ERGO_CPU_MOE_STATUS_BAD_ROUTE;
        seen_out[orow] = 1u;
    }
    return ERGO_CPU_MOE_STATUS_OK;
}

struct SidecarEngine {
    CpuIsa isa = detect_cpu_isa();
    WeightFormat fmt = WeightFormat::Mxfp4;
    bool exl3_simd = exl3_cpu_has_avx512_path();
    bool exl3_exact_f16 = false;
    ErgoMxfp4Weights weights;
    ErgoExl3Weights exl3;
    NumaPool pools[2];
    bool dual_pools = false;
    SharedSplitDispatch disp;

    // Deduplicated per-layer token cache (at most ERGO_CPU_MOE_MAX_TOKENS = 128 unique tokens!)
    std::vector<float> in_even_cache;
    std::vector<float> in_odd_cache;
    std::vector<float> in_rot_cache;   // EXL3: [128][8192] rotated inputs
    uint32_t world_size = 4;

    uint32_t num_layers() const { return fmt == WeightFormat::Exl3Mcg ? exl3.num_layers : weights.num_layers; }

    void init_buffers(uint32_t ws, bool use_dual_pools) {
        world_size = ws;
        dual_pools = use_dual_pools;
        const size_t half_h = ERGO_CPU_MOE_HIDDEN / 2;
        in_even_cache.assign(static_cast<size_t>(ERGO_CPU_MOE_MAX_TOKENS) * half_h, 0.0f);
        in_odd_cache.assign(static_cast<size_t>(ERGO_CPU_MOE_MAX_TOKENS) * half_h, 0.0f);
        if (fmt == WeightFormat::Exl3Mcg) {
            in_rot_cache.assign(static_cast<size_t>(ERGO_CPU_MOE_MAX_TOKENS) * ERGO_CPU_MOE_HIDDEN, 0.0f);
        }
        disp.isa = isa;
        disp.fmt = fmt;
        disp.weights = &weights;
        disp.exl3 = &exl3;
        disp.exl3_simd = exl3_simd;
        disp.exl3_exact_f16 = exl3_exact_f16;
        // L4: First-touch half[0] on master (NUMA 0) and half[1] from a pools[1] thread (NUMA 1)!
        disp.allocate_half(0, ERGO_CPU_MOE_MAX_ROUTES);
        if (dual_pools && !pools[1].workers.empty()) {
            TouchHalfArg arg{&disp, 1, ERGO_CPU_MOE_MAX_ROUTES};
            pools[1].launch(worker_touch_half_scratch, &arg);
            pools[1].wait();
        } else {
            disp.allocate_half(1, ERGO_CPU_MOE_MAX_ROUTES);
        }
        disp.x_even.reserve(ERGO_CPU_MOE_MAX_ROUTES);
        disp.x_odd.reserve(ERGO_CPU_MOE_MAX_ROUTES);
        disp.out_bf16_dst.reserve(ERGO_CPU_MOE_MAX_ROUTES);
    }

    // Process an arbitrary non-empty subset of ready ranks sharing `layer_idx` (B1 + M2).
    // Deduplicates BF16 inputs by original token index across ready ranks and converts in parallel.
    LayerEvalStats process_ranks(
        uint32_t layer_idx,
        RankMailbox* mailboxes,
        const uint32_t* ready_ranks,
        uint32_t num_ready_ranks
    ) {
        LayerEvalStats stats{};
        const size_t half_h = ERGO_CPU_MOE_HIDDEN / 2;

        struct FlatRoute {
            uint32_t expert_id;
            uint32_t rank;
            uint32_t cache_slot;
            uint32_t out_row;
        };
        static thread_local std::vector<FlatRoute> all_routes;
        all_routes.clear();

        // Map orig_tok (0..127) -> deduplicated slot in in_even_cache / in_odd_cache
        int16_t orig_to_slot[ERGO_CPU_MOE_MAX_TOKENS];
        std::memset(orig_to_slot, -1, sizeof(orig_to_slot));
        DeinterleaveWork deint{};

        for (uint32_t ri = 0; ri < num_ready_ranks; ++ri) {
            const uint32_t r = ready_ranks[ri];
            const auto* rq = mailboxes[r].req();
            const uint32_t n_routes = std::min(rq->num_cold_routes, ERGO_CPU_MOE_MAX_ROUTES);
            if (n_routes == 0u) continue;
            const uint16_t* src_in = mailboxes[r].in_bf16();
            const auto* rdescs = mailboxes[r].routes();

            for (uint32_t i = 0; i < n_routes; ++i) {
                const uint32_t ot = rdescs[i].orig_tok_idx & ERGO_CPU_MOE_ROUTE_TOK_MASK;
                const uint32_t lt = rdescs[i].local_tok_idx;
                int16_t slot = orig_to_slot[ot];
                if (slot < 0) {
                    slot = static_cast<int16_t>(deint.count);
                    orig_to_slot[ot] = slot;
                    deint.src_ptrs[deint.count] = src_in + static_cast<size_t>(lt) * ERGO_CPU_MOE_HIDDEN;
                    deint.dst_even_ptrs[deint.count] = in_even_cache.data() + static_cast<size_t>(slot) * half_h;
                    deint.dst_odd_ptrs[deint.count] = in_odd_cache.data() + static_cast<size_t>(slot) * half_h;
                    ++deint.count;
                }
                if (rdescs[i].orig_tok_idx & ERGO_CPU_MOE_ROUTE_FLAG_OVERFLOW) {
                    ++stats.overflow_routes;
                    if (r < 16u) ++stats.per_rank_ovf[r];
                } else {
                    ++stats.cold_routes;
                    if (r < 16u) ++stats.per_rank_cold[r];
                }
                all_routes.push_back({
                    rdescs[i].global_expert_id,
                    r,
                    static_cast<uint32_t>(slot),
                    rdescs[i].out_row_idx
                });
            }
        }

        if (all_routes.empty()) return stats;
        stats.total_routes = static_cast<uint32_t>(all_routes.size());

        // M2: Parallelize unique token BF16->f32 conversion when >= 2 tokens
        if (fmt == WeightFormat::Exl3Mcg) {
            RotateWork rot{};
            rot.count = deint.count;
            rot.suh_up = exl3.layers[layer_idx].suh_up.data();
            for (uint32_t s = 0; s < deint.count; ++s) {
                rot.src_ptrs[s] = deint.src_ptrs[s];
                rot.dst_ptrs[s] = in_rot_cache.data() + static_cast<size_t>(s) * ERGO_CPU_MOE_HIDDEN;
            }
            if (rot.count == 1u) {
                exl3_rotate_token(rot.src_ptrs[0], rot.suh_up, rot.dst_ptrs[0]);
            } else if (rot.count > 1u) {
                pools[0].launch(worker_rotate_tokens, &rot);
                pools[0].wait();
            }
        } else if (deint.count == 1u) {
            deinterleave_bf16_to_f32(deint.src_ptrs[0], deint.dst_even_ptrs[0], deint.dst_odd_ptrs[0], ERGO_CPU_MOE_HIDDEN);
        } else if (deint.count > 1u) {
            pools[0].launch(worker_deinterleave_tokens, &deint);
            pools[0].wait();
        }

        std::sort(all_routes.begin(), all_routes.end(), [](const FlatRoute& a, const FlatRoute& b) {
            return a.expert_id < b.expert_id;
        });

        disp.reset_for_layer(layer_idx);
        size_t i = 0;
        while (i < all_routes.size()) {
            const uint32_t eid = all_routes[i].expert_id;
            size_t j = i + 1;
            while (j < all_routes.size() && all_routes[j].expert_id == eid) ++j;
            const uint32_t off = static_cast<uint32_t>(disp.out_bf16_dst.size());
            const uint32_t cnt = static_cast<uint32_t>(j - i);
            for (size_t k = i; k < j; ++k) {
                const auto& fr = all_routes[k];
                if (fmt == WeightFormat::Exl3Mcg) {
                    disp.x_rot.push_back(in_rot_cache.data() + static_cast<size_t>(fr.cache_slot) * ERGO_CPU_MOE_HIDDEN);
                } else {
                    const size_t tok_off = static_cast<size_t>(fr.cache_slot) * half_h;
                    disp.x_even.push_back(in_even_cache.data() + tok_off);
                    disp.x_odd.push_back(in_odd_cache.data() + tok_off);
                }
                disp.out_bf16_dst.push_back(
                    mailboxes[fr.rank].out_bf16() + static_cast<size_t>(fr.out_row) * ERGO_CPU_MOE_HIDDEN
                );
            }
            disp.jobs.push_back({eid, cnt, off});
            i = j;
        }
        disp.build_tasks();

        if (dual_pools) {
            HalfCallArg a0{&disp, 0, true}, a1{&disp, 1, true};
            pools[0].launch(worker_half_up_relu2, &a0);
            pools[1].launch(worker_half_up_relu2, &a1);
            pools[0].wait();
            pools[1].wait();

            pools[0].launch(worker_half_down_reduce, &a0);
            pools[1].launch(worker_half_down_reduce, &a1);
            pools[0].wait();
            pools[1].wait();
        } else {
            pools[0].launch(worker_single_socket_up, &disp);
            pools[0].wait();
            pools[0].launch(worker_single_socket_down, &disp);
            pools[0].wait();
        }
        return stats;
    }

    LayerEvalStats process_layer(uint32_t layer_idx, RankMailbox* mailboxes) {
        uint32_t all[16];
        const uint32_t n = std::min(world_size, 16u);
        for (uint32_t r = 0; r < n; ++r) all[r] = r;
        return process_ranks(layer_idx, mailboxes, all, n);
    }
};

// Reference unsplit scalar expert evaluation directly from raw safetensors MXFP4 arrays (H3).
static void scalar_unsplit_expert_ref(
    const uint8_t* up_q, const uint8_t* up_s,
    const uint8_t* dn_q, const uint8_t* dn_s,
    const uint16_t* x_bf16,
    float* y_f32_out,
    uint16_t* y_bf16_out
) {
    std::vector<float> xe(ERGO_CPU_MOE_HIDDEN / 2), xo(ERGO_CPU_MOE_HIDDEN / 2);
    deinterleave_bf16_to_f32(x_bf16, xe.data(), xo.data(), ERGO_CPU_MOE_HIDDEN);
    std::vector<float> h(ERGO_CPU_MOE_INTER), ae(ERGO_CPU_MOE_INTER / 2), ao(ERGO_CPU_MOE_INTER / 2);
    const float* xep[1] = {xe.data()};
    const float* xop[1] = {xo.data()};
    float* hp[1] = {h.data()};
    mxfp4_gemm_rows(CpuIsa::Scalar, up_q, up_s, xep, xop, hp, 1, 0, ERGO_CPU_MOE_INTER, ERGO_CPU_MOE_HIDDEN);
    for (uint32_t p = 0; p < ERGO_CPU_MOE_INTER / 2; ++p) {
        float v0 = h[2u * p], v1 = h[2u * p + 1u];
        ae[p] = (v0 > 0.0f) ? bf16_round_f32(v0 * v0) : 0.0f;
        ao[p] = (v1 > 0.0f) ? bf16_round_f32(v1 * v1) : 0.0f;
    }
    const float* aep[1] = {ae.data()};
    const float* aop[1] = {ao.data()};
    float* yp[1] = {y_f32_out};
    mxfp4_gemm_rows(CpuIsa::Scalar, dn_q, dn_s, aep, aop, yp, 1, 0, ERGO_CPU_MOE_HIDDEN, ERGO_CPU_MOE_INTER);
    for (uint32_t r = 0; r < ERGO_CPU_MOE_HIDDEN; ++r) {
        y_bf16_out[r] = f32_to_bf16_rne(y_f32_out[r]);
    }
}

// ---------------------------------------------------------------------------
// H3: Real-checkpoint parity check (--parity --weights <dir> --layers 1 --experts 0,7,128,255)
// ---------------------------------------------------------------------------
static int run_parity_real(
    const std::string& weights_dir,
    uint32_t num_layers,
    const std::vector<uint32_t>& expert_ids,
    bool fake_numa,
    const std::string& dump_json_path
) {
    const CpuIsa isa = detect_cpu_isa();
    std::printf("[parity] ISA=%s | weights=%s | layers=%u | experts=%zu | fake_numa=%d\n",
                isa_name(isa), weights_dir.c_str(), num_layers, expert_ids.size(), fake_numa ? 1 : 0);

    SidecarEngine eng;
    if (!eng.weights.load_from_dir(weights_dir, num_layers, fake_numa, 4, !fake_numa, fake_numa, false)) {
        std::fprintf(stderr, "[parity] FATAL: failed loading real checkpoint from %s\n", weights_dir.c_str());
        return 1;
    }

    const int ncores = std::max(2, static_cast<int>(std::thread::hardware_concurrency()));
    std::vector<int> c0, c1;
    for (int i = 0; i < std::min(ncores / 2, 4); ++i) c0.push_back(i);
    for (int i = std::min(ncores / 2, 4); i < std::min(ncores, 8); ++i) c1.push_back(i);
    if (c1.empty()) c1.push_back(0);
    eng.pools[0].start(0, c0, 1000);
    if (fake_numa) eng.pools[1].start(0, c1, 1000);
    eng.init_buffers(4, fake_numa);

    // Map 4 temp mailboxes and route each requested expert through its owning EP4 rank
    std::vector<RankMailbox> mbs(4);
    for (int r = 0; r < 4; ++r) {
        std::string p = "/tmp/ergo_parity_rank_" + std::to_string(r) + ".bin";
        unlink(p.c_str());
        if (!mbs[r].map_file(p, true)) return 1;
        std::memset(mbs[r].base, 0, 4096);
        mbs[r].ctrl()->magic = ERGO_CPU_MOE_MAGIC;
        mbs[r].ctrl()->rank = static_cast<uint32_t>(r);
        mbs[r].ctrl()->world_size = 4;
    }

    // Generate 4 deterministic realistic-magnitude BF16 tokens (std ~ 0.5)
    constexpr uint32_t M = 4;
    std::mt19937 rng(0xE2600001u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> x_bf16(M * ERGO_CPU_MOE_HIDDEN);
    for (auto& v : x_bf16) v = f32_to_bf16_rne(nd(rng));

    // Populate mailbox requests per rank for layer_idx = 0 (checkpoint Layer 1)
    uint32_t rank_routes[4] = {};
    for (uint32_t r = 0; r < 4; ++r) {
        std::memcpy(mbs[r].in_bf16(), x_bf16.data(), x_bf16.size() * sizeof(uint16_t));
        mbs[r].req()->layer_idx = 0;
        mbs[r].req()->num_cold_tokens = M;
        mbs[r].req()->num_tokens_total = M;
    }
    struct ParityEntry { uint32_t eid; uint32_t rank; uint32_t tok; uint32_t out_row; };
    std::vector<ParityEntry> entries;
    for (uint32_t eid : expert_ids) {
        uint32_t r = eid / 64u;
        for (uint32_t t = 0; t < M; ++t) {
            uint32_t orow = rank_routes[r]++;
            mbs[r].routes()[orow] = {eid, t, t, orow};
            entries.push_back({eid, r, t, orow});
        }
    }
    for (uint32_t r = 0; r < 4; ++r) {
        mbs[r].req()->num_cold_routes = rank_routes[r];
        uint32_t vrc = validate_rank_request(r, 4, eng.weights.num_layers, mbs[r], true);
        if (vrc != ERGO_CPU_MOE_STATUS_OK) {
            std::fprintf(stderr, "[parity] FAIL: rank %u request validation failed status=%u\n", r, vrc);
            return 1;
        }
    }

    // Run real sidecar split + mailbox path!
    eng.process_layer(0, mbs.data());

    // Now decode raw unsplit checkpoint bytes directly from safetensors and compare!
    std::unordered_map<std::string, std::string> wmap;
    if (!parse_weight_map(weights_dir + "/model.safetensors.index.json", wmap)) return 1;
    TensorSpan sp_uq, sp_us, sp_dq, sp_ds;
    const std::string pfx = "layers.1.feed_forward.";
    if (!read_safetensors_span(weights_dir + "/" + wmap[pfx + "up_proj"], pfx + "up_proj", sp_uq) ||
        !read_safetensors_span(weights_dir + "/" + wmap[pfx + "up_proj_scale"], pfx + "up_proj_scale", sp_us) ||
        !read_safetensors_span(weights_dir + "/" + wmap[pfx + "down_proj"], pfx + "down_proj", sp_dq) ||
        !read_safetensors_span(weights_dir + "/" + wmap[pfx + "down_proj_scale"], pfx + "down_proj_scale", sp_ds)) {
        return 1;
    }

    int fd_uq = open(sp_uq.file_path.c_str(), O_RDONLY);
    int fd_us = open(sp_us.file_path.c_str(), O_RDONLY);
    int fd_dq = open(sp_dq.file_path.c_str(), O_RDONLY);
    int fd_ds = open(sp_ds.file_path.c_str(), O_RDONLY);
    std::vector<uint8_t> raw_uq(kUpQBytes), raw_us(kUpSBytes), raw_dq(kDnQBytes), raw_ds(kDnSBytes);
    std::vector<float> ref_y_f32(ERGO_CPU_MOE_HIDDEN);
    std::vector<uint16_t> ref_y_bf16(ERGO_CPU_MOE_HIDDEN);

    double worst_rel = 0.0;
    int worst_ulp = 0;

    // Optional JSON dump for cross-verification against numpy MXFP4 + Mia EXL3
    std::ofstream dump_ofs;
    if (!dump_json_path.empty()) {
        dump_ofs.open(dump_json_path);
        dump_ofs << "{\"layer\":1,\"num_tokens\":" << M << ",\"hidden\":" << ERGO_CPU_MOE_HIDDEN << ",\"tokens_bf16\":[";
        for (uint32_t t = 0; t < M; ++t) {
            if (t) dump_ofs << ",";
            dump_ofs << "[";
            for (uint32_t h = 0; h < ERGO_CPU_MOE_HIDDEN; ++h) {
                if (h) dump_ofs << ",";
                dump_ofs << x_bf16[t * ERGO_CPU_MOE_HIDDEN + h];
            }
            dump_ofs << "]";
        }
        dump_ofs << "],\"experts\":{";
    }

    for (size_t ei = 0; ei < expert_ids.size(); ++ei) {
        const uint32_t eid = expert_ids[ei];
        const uint32_t r = eid / 64u;
        if (!pread_exact(fd_uq, raw_uq.data(), kUpQBytes, sp_uq.data_offset + static_cast<uint64_t>(eid) * kUpQBytes) ||
            !pread_exact(fd_us, raw_us.data(), kUpSBytes, sp_us.data_offset + static_cast<uint64_t>(eid) * kUpSBytes) ||
            !pread_exact(fd_dq, raw_dq.data(), kDnQBytes, sp_dq.data_offset + static_cast<uint64_t>(eid) * kDnQBytes) ||
            !pread_exact(fd_ds, raw_ds.data(), kDnSBytes, sp_ds.data_offset + static_cast<uint64_t>(eid) * kDnSBytes)) {
            std::fprintf(stderr, "[parity] ERROR reading raw expert %u\n", eid);
            return 1;
        }
        double exp_max_rel = 0.0;
        int exp_max_ulp = 0;
        if (dump_ofs) {
            if (ei) dump_ofs << ",";
            dump_ofs << "\"" << eid << "\":[";
        }
        for (uint32_t t = 0; t < M; ++t) {
            scalar_unsplit_expert_ref(
                raw_uq.data(), raw_us.data(), raw_dq.data(), raw_ds.data(),
                x_bf16.data() + t * ERGO_CPU_MOE_HIDDEN,
                ref_y_f32.data(), ref_y_bf16.data()
            );
            // Find matching out_row
            uint32_t orow = 0;
            for (const auto& pe : entries) {
                if (pe.eid == eid && pe.tok == t) { orow = pe.out_row; break; }
            }
            const uint16_t* got_bf16 = mbs[r].out_bf16() + static_cast<size_t>(orow) * ERGO_CPU_MOE_HIDDEN;
            double diff_sq = 0.0, ref_sq = 0.0, dot = 0.0, got_sq = 0.0;
            for (uint32_t j = 0; j < ERGO_CPU_MOE_HIDDEN; ++j) {
                float gv = bf16_to_f32(got_bf16[j]);
                float rv = bf16_to_f32(ref_y_bf16[j]);
                double d = static_cast<double>(gv) - static_cast<double>(rv);
                diff_sq += d * d;
                ref_sq += static_cast<double>(rv) * static_cast<double>(rv);
                got_sq += static_cast<double>(gv) * static_cast<double>(gv);
                dot += static_cast<double>(gv) * static_cast<double>(rv);
            }
            double rms = std::sqrt(ref_sq / ERGO_CPU_MOE_HIDDEN);
            for (uint32_t j = 0; j < ERGO_CPU_MOE_HIDDEN; ++j) {
                if (std::abs(ref_y_f32[j]) >= 0.01 * rms) {
                    int ulp = std::abs(static_cast<int>(got_bf16[j]) - static_cast<int>(ref_y_bf16[j]));
                    if (ulp > exp_max_ulp) exp_max_ulp = ulp;
                }
            }
            double rel = std::sqrt(diff_sq) / (std::sqrt(ref_sq) + 1e-12);
            double cos_v = dot / (std::sqrt(got_sq * ref_sq) + 1e-12);
            (void)cos_v;
            if (rel > exp_max_rel) exp_max_rel = rel;
            if (dump_ofs) {
                if (t) dump_ofs << ",";
                dump_ofs << "[";
                for (uint32_t j = 0; j < ERGO_CPU_MOE_HIDDEN; ++j) {
                    if (j) dump_ofs << ",";
                    dump_ofs << got_bf16[j];
                }
                dump_ofs << "]";
            }
        }
        if (dump_ofs) dump_ofs << "]";
        if (exp_max_rel > worst_rel) worst_rel = exp_max_rel;
        if (exp_max_ulp > worst_ulp) worst_ulp = exp_max_ulp;
        std::printf("[parity] L01/E%03u (rank %u, M=%u): vs_raw_scalar rel_l2=%.3e max_bf16_ulp=%d\n",
                    eid, r, M, exp_max_rel, exp_max_ulp);
    }
    if (dump_ofs) {
        dump_ofs << "}}\n";
        dump_ofs.close();
        std::printf("[parity] Wrote JSON dump to %s\n", dump_json_path.c_str());
    }

    close(fd_uq); close(fd_us); close(fd_dq); close(fd_ds);
    for (int r = 0; r < 4; ++r) unlink(("/tmp/ergo_parity_rank_" + std::to_string(r) + ".bin").c_str());

    if (worst_rel > 5e-4 || worst_ulp > 1) {
        std::fprintf(stderr, "[parity] FAIL: worst_rel=%.3e worst_ulp=%d\n", worst_rel, worst_ulp);
        return 1;
    }
    std::printf("[parity] REAL_CHECKPOINT_PARITY_OK (worst_rel=%.3e, worst_ulp=%d)\n", worst_rel, worst_ulp);
    return 0;
}

// ---------------------------------------------------------------------------
// Built-in Self-Test (parity + B1 per-rank independence + B2/M4 validation)
// ---------------------------------------------------------------------------
static int run_self_test(bool fake_numa) {
    const CpuIsa isa = detect_cpu_isa();
    std::printf("[self-test] Detected CPU ISA: %s | fake_numa=%d\n", isa_name(isa), fake_numa ? 1 : 0);

    std::mt19937 rng(42);
    // 1. Small MXFP4 GEMM parity
    {
        const uint32_t N = 128, K = 256;
        std::vector<uint8_t> wq(N * (K / 2)), ws(N * (K / 32));
        for (auto& b : wq) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (size_t i = 0; i < ws.size(); ++i) {
            ws[i] = (i % 17 == 0) ? 0u : static_cast<uint8_t>(120 + (rng() % 14));
        }
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        for (uint32_t M : {1u, 2u, 3u, 4u, 7u}) {
            std::vector<std::vector<float>> xe(M, std::vector<float>(K / 2)), xo(M, std::vector<float>(K / 2));
            std::vector<std::vector<float>> y_ref(M, std::vector<float>(N)), y_opt(M, std::vector<float>(N));
            std::vector<const float*> xep(M), xop(M);
            std::vector<float*> yrp(M), yop(M);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t i = 0; i < K / 2; ++i) { xe[m][i] = ud(rng); xo[m][i] = ud(rng); }
                xep[m] = xe[m].data(); xop[m] = xo[m].data();
                yrp[m] = y_ref[m].data(); yop[m] = y_opt[m].data();
            }
            mxfp4_gemm_rows(CpuIsa::Scalar, wq.data(), ws.data(), xep.data(), xop.data(), yrp.data(), M, 0, N, K);
            mxfp4_gemm_rows(isa,            wq.data(), ws.data(), xep.data(), xop.data(), yop.data(), M, 0, N, K);
            double diff_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double err = std::abs(y_opt[m][n] - y_ref[m][n]);
                    max_abs = std::max(max_abs, err);
                    diff_sq += err * err;
                    ref_sq += static_cast<double>(y_ref[m][n]) * static_cast<double>(y_ref[m][n]);
                }
            }
            double rel_l2 = std::sqrt(diff_sq) / (std::sqrt(ref_sq) + 1e-12);
            std::printf("[self-test] Small GEMM M=%u (%s vs Scalar): rel_l2=%.3e max_abs=%.3e\n", M, isa_name(isa), rel_l2, max_abs);
            if (rel_l2 > 1e-5) return 1;
        }
    }

    // 2. Full 8192x4096 split-intermediate parity + 4-rank mailbox + per-rank independence + validation
    {
        SidecarEngine eng;
        if (!eng.weights.allocate_arenas(1, 256, fake_numa, false, true)) return 1;

        std::vector<uint8_t> raw_up_q[2], raw_up_s[2], raw_dn_q[2], raw_dn_s[2];
        const uint32_t test_eids[2] = {0u, 65u}; // rank 0 even + rank 1 odd!
        for (int idx = 0; idx < 2; ++idx) {
            raw_up_q[idx].resize(kUpQBytes); raw_up_s[idx].resize(kUpSBytes);
            raw_dn_q[idx].resize(kDnQBytes); raw_dn_s[idx].resize(kDnSBytes);
            for (auto& b : raw_up_q[idx]) b = static_cast<uint8_t>(rng() & 0xFFu);
            for (auto& b : raw_up_s[idx]) b = static_cast<uint8_t>(118 + (rng() % 12));
            for (auto& b : raw_dn_q[idx]) b = static_cast<uint8_t>(rng() & 0xFFu);
            for (auto& b : raw_dn_s[idx]) b = static_cast<uint8_t>(118 + (rng() % 12));
            const auto& v = eng.weights.get(0, test_eids[idx]);
            split_full_expert_into_halves(
                raw_up_q[idx].data(), raw_up_s[idx].data(), raw_dn_q[idx].data(), raw_dn_s[idx].data(),
                const_cast<uint8_t*>(v.half[0].up_q), const_cast<uint8_t*>(v.half[1].up_q)
            );
        }

        const int ncores = std::max(2, static_cast<int>(std::thread::hardware_concurrency()));
        std::vector<int> c0, c1;
        for (int i = 0; i < std::min(ncores / 2, 4); ++i) c0.push_back(i);
        for (int i = std::min(ncores / 2, 4); i < std::min(ncores, 8); ++i) c1.push_back(i);
        if (c1.empty()) c1.push_back(0);
        eng.pools[0].start(0, c0, 200);
        if (fake_numa) eng.pools[1].start(0, c1, 200);
        eng.init_buffers(4, fake_numa);

        std::vector<RankMailbox> mbs(4);
        for (int r = 0; r < 4; ++r) {
            std::string p = "/tmp/ergo_selftest_rank_" + std::to_string(r) + ".bin";
            unlink(p.c_str());
            if (!mbs[r].map_file(p, true)) return 1;
            std::memset(mbs[r].base, 0, 4096);
            mbs[r].ctrl()->magic = ERGO_CPU_MOE_MAGIC;
            mbs[r].ctrl()->rank = static_cast<uint32_t>(r);
            mbs[r].ctrl()->world_size = 4;
        }

        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        for (uint32_t M : {1u, 2u, 3u, 4u, 7u}) {
            std::vector<uint16_t> x_bf16(M * ERGO_CPU_MOE_HIDDEN);
            for (auto& v : x_bf16) v = f32_to_bf16_rne(ud(rng));
            for (uint32_t r = 0; r < 4; ++r) {
                std::memcpy(mbs[r].in_bf16(), x_bf16.data(), x_bf16.size() * sizeof(uint16_t));
                mbs[r].req()->layer_idx = 0;
                mbs[r].req()->num_cold_tokens = M;
                mbs[r].req()->num_tokens_total = M;
                mbs[r].req()->num_cold_routes = (r < 2u) ? M : 0u;
                for (uint32_t m = 0; m < M && r < 2u; ++m) {
                    uint32_t ot = m | ((r == 1u && m == 0u) ? ERGO_CPU_MOE_ROUTE_FLAG_OVERFLOW : 0u);
                    mbs[r].routes()[m] = {test_eids[r], m, ot, m};
                }
            }
            // Test independent single-rank processing (rank 0 alone, then rank 1 alone!)
            uint32_t r0_only = 0u, r1_only = 1u;
            LayerEvalStats st0 = eng.process_ranks(0, mbs.data(), &r0_only, 1u);
            LayerEvalStats st1 = eng.process_ranks(0, mbs.data(), &r1_only, 1u);
            if (st0.total_routes != M || st1.total_routes != M || st1.overflow_routes != 1u) {
                std::fprintf(stderr, "[self-test] FAIL: independent rank stats mismatch\n");
                return 1;
            }

            std::vector<float> ref_y_f32(ERGO_CPU_MOE_HIDDEN);
            std::vector<uint16_t> ref_y_bf16(ERGO_CPU_MOE_HIDDEN);
            double worst_rel_l2 = 0.0;
            double min_cos = 1.0;
            int max_ulp_sig = 0;
            for (uint32_t r = 0; r < 2; ++r) {
                for (uint32_t m = 0; m < M; ++m) {
                    scalar_unsplit_expert_ref(
                        raw_up_q[r].data(), raw_up_s[r].data(), raw_dn_q[r].data(), raw_dn_s[r].data(),
                        x_bf16.data() + m * ERGO_CPU_MOE_HIDDEN,
                        ref_y_f32.data(), ref_y_bf16.data()
                    );
                    const uint16_t* got = mbs[r].out_bf16() + static_cast<size_t>(m) * ERGO_CPU_MOE_HIDDEN;
                    double diff_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0;
                    for (uint32_t j = 0; j < ERGO_CPU_MOE_HIDDEN; ++j) {
                        float gv = bf16_to_f32(got[j]);
                        float rv = bf16_to_f32(ref_y_bf16[j]);
                        double d = static_cast<double>(gv) - static_cast<double>(rv);
                        diff_sq += d * d;
                        ref_sq += static_cast<double>(rv) * static_cast<double>(rv);
                        got_sq += static_cast<double>(gv) * static_cast<double>(gv);
                        dot += static_cast<double>(gv) * static_cast<double>(rv);
                    }
                    double rms = std::sqrt(ref_sq / ERGO_CPU_MOE_HIDDEN);
                    for (uint32_t j = 0; j < ERGO_CPU_MOE_HIDDEN; ++j) {
                        if (std::abs(ref_y_f32[j]) >= 0.05 * rms) {
                            max_ulp_sig = std::max(max_ulp_sig, std::abs(static_cast<int>(got[j]) - static_cast<int>(ref_y_bf16[j])));
                        }
                    }
                    worst_rel_l2 = std::max(worst_rel_l2, std::sqrt(diff_sq) / (std::sqrt(ref_sq) + 1e-12));
                    min_cos = std::min(min_cos, dot / (std::sqrt(got_sq * ref_sq) + 1e-12));
                }
            }
            std::printf("[self-test] Full 8192x4096 split+mailbox M=%u (dual=%d): rel_l2=%.3e cos=%.7f max_bf16_ulp=%d\n",
                        M, fake_numa ? 1 : 0, worst_rel_l2, min_cos, max_ulp_sig);
            if (worst_rel_l2 > 1e-3 || min_cos < 0.999999) return 1;
        }

        // B2 + M4: Validation negative tests
        mbs[0].req()->layer_idx = 5u; // > 1 loaded layer
        if (validate_rank_request(0, 4, 1, mbs[0], true) != ERGO_CPU_MOE_STATUS_BAD_LAYER) return 1;
        mbs[0].req()->layer_idx = 0u;
        mbs[0].ctrl()->world_size = 8u;
        if (validate_rank_request(0, 4, 1, mbs[0], true) != ERGO_CPU_MOE_STATUS_BAD_WORLD) return 1;
        mbs[0].ctrl()->world_size = 4u;
        // Expert owned by rank 1 submitted by rank 0 -> BAD_ROUTE
        mbs[0].req()->num_cold_routes = 1u;
        mbs[0].req()->num_cold_tokens = 1u;
        mbs[0].routes()[0] = {65u, 0u, 0u, 0u};
        if (validate_rank_request(0, 4, 1, mbs[0], true) != ERGO_CPU_MOE_STATUS_BAD_ROUTE) return 1;
        // Duplicate out_row_idx -> BAD_ROUTE
        mbs[0].req()->num_cold_routes = 2u;
        mbs[0].routes()[0] = {0u, 0u, 0u, 0u};
        mbs[0].routes()[1] = {1u, 0u, 0u, 0u};
        if (validate_rank_request(0, 4, 1, mbs[0], true) != ERGO_CPU_MOE_STATUS_BAD_ROUTE) return 1;
        std::printf("[self-test] Validation checks (BAD_LAYER, BAD_WORLD, BAD_ROUTE, dup out_row): PASSED\n");

        // R2-P1-2: Injected-interleaving race test + P3 ABI mismatch rejection test!
        {
            auto* c = mbs[0].ctrl();
            auto* rq = mbs[0].req();
            auto* rd = mbs[0].ready();
            auto* st = mbs[0].stats();
            std::memset(mbs[0].base, 0, 4096);
            c->magic = ERGO_CPU_MOE_MAGIC;
            c->version = ERGO_CPU_MOE_VERSION - 1u; // Wrong version -> must refuse attach & set DAEMON_ERROR
            c->rank = 0u;
            c->world_size = 4u;
            c->hidden_size = ERGO_CPU_MOE_HIDDEN;
            c->max_tokens = ERGO_CPU_MOE_MAX_TOKENS;
            c->max_cold_routes = ERGO_CPU_MOE_MAX_ROUTES;
            c->session_id = 0x1111222233334444ull;
            RankState rs_bad{};
            poll_rank_attach_and_sync(0, c, rq, rd, st, rs_bad, steady_now_ns(), true);
            if (rs_bad.attached_session != 0ull || st->daemon_state != ERGO_CPU_MOE_DAEMON_ERROR) {
                std::fprintf(stderr, "[self-test] FAIL: ABI version mismatch was not rejected!\n");
                return 1;
            }

            // Now test exact R2-P1-2 interleaving:
            //   1. Rank was previously attached at seq=5 (abandoned_seq=5, ready_seq=5, expected_seq=6).
            //   2. Watchdog re-arms enabled=1, GPU posts active req_seq=6 with sentinel 0xBEEF in out_bf16.
            //   3. Master observed stale en=0 BEFORE watchdog flip (simulated via inject_stale_en=0).
            //   4. Assert poll_rank_attach_and_sync does NOT fake-sync req_seq=6, and real dispatch computes it!
            c->version = ERGO_CPU_MOE_VERSION;
            c->session_id = 0x5555666677778888ull;
            c->enabled = 1u;
            c->abandoned_seq = 5ull;
            rq->req_seq = 6ull;
            rq->layer_idx = 0u;
            rq->num_cold_routes = 1u;
            rq->num_cold_tokens = 1u;
            rq->num_tokens_total = 1u;
            mbs[0].routes()[0] = {test_eids[0], 0u, 0u, 0u};
            rd->ready_seq = 5ull;
            st->completed_reqs = 0ull;
            st->daemon_state = ERGO_CPU_MOE_DAEMON_ATTACHED;
            std::vector<uint16_t> x_one(ERGO_CPU_MOE_HIDDEN);
            for (auto& v : x_one) v = f32_to_bf16_rne(ud(rng));
            std::memcpy(mbs[0].in_bf16(), x_one.data(), x_one.size() * sizeof(uint16_t));
            std::fill_n(mbs[0].out_bf16(), ERGO_CPU_MOE_HIDDEN, static_cast<uint16_t>(0xBEEFu));

            RankState rs{};
            rs.attached_session = c->session_id;
            rs.expected_seq = 6ull;
            bool is_en = poll_rank_attach_and_sync(0, c, rq, rd, st, rs, steady_now_ns(), true, /*inject_stale_en=*/0);
            if (!is_en || rd->ready_seq != 5ull || rs.expected_seq != 6ull) {
                std::fprintf(stderr,
                    "[self-test] FAIL: R2-P1-2 interleaving falsely synced active req_seq=6! "
                    "(is_en=%d ready=%llu expected=%llu)\n",
                    is_en ? 1 : 0,
                    static_cast<unsigned long long>(rd->ready_seq),
                    static_cast<unsigned long long>(rs.expected_seq));
                return 1;
            }
            // Now execute normal dispatch step for rank 0, req_seq=6
            uint32_t r0 = 0u;
            eng.process_ranks(0, mbs.data(), &r0, 1u);
            __atomic_store_n(&rd->ready_seq, 6ull, __ATOMIC_RELEASE);
            __atomic_fetch_add(&st->completed_reqs, 1ull, __ATOMIC_RELAXED);
            rs.expected_seq = 7ull;

            std::vector<float> ref_f32(ERGO_CPU_MOE_HIDDEN);
            std::vector<uint16_t> ref_bf16(ERGO_CPU_MOE_HIDDEN);
            scalar_unsplit_expert_ref(
                raw_up_q[0].data(), raw_up_s[0].data(), raw_dn_q[0].data(), raw_dn_s[0].data(),
                x_one.data(), ref_f32.data(), ref_bf16.data());
            int sentinel_left = 0;
            double dsq = 0.0, rsq = 0.0;
            for (uint32_t j = 0; j < ERGO_CPU_MOE_HIDDEN; ++j) {
                if (mbs[0].out_bf16()[j] == 0xBEEFu && ref_bf16[j] != 0xBEEFu) ++sentinel_left;
                double d = static_cast<double>(bf16_to_f32(mbs[0].out_bf16()[j])) - static_cast<double>(bf16_to_f32(ref_bf16[j]));
                double rv = static_cast<double>(bf16_to_f32(ref_bf16[j]));
                dsq += d * d;
                rsq += rv * rv;
            }
            double rel = std::sqrt(dsq) / (std::sqrt(rsq) + 1e-12);
            if (st->completed_reqs != 1ull || rd->ready_seq != 6ull || sentinel_left > 0 || rel > 1e-3) {
                std::fprintf(stderr,
                    "[self-test] FAIL: R2-P1-2 post-interleaving compute mismatch (completed=%llu sentinel=%d rel=%.3e)\n",
                    static_cast<unsigned long long>(st->completed_reqs), sentinel_left, rel);
                return 1;
            }
            std::printf("[self-test] R2-P1-2 injected-interleaving + ABI v%u rejection: PASSED (completed=%llu, rel_l2=%.3e, sentinel_left=%d)\n",
                        ERGO_CPU_MOE_VERSION, static_cast<unsigned long long>(st->completed_reqs), rel, sentinel_left);
        }

        for (int r = 0; r < 4; ++r) unlink(("/tmp/ergo_selftest_rank_" + std::to_string(r) + ".bin").c_str());
    }

    std::printf("[self-test] ALL CHECKS PASSED!\n");
    return 0;
}

// ---------------------------------------------------------------------------
// EXL3 references and tests
// ---------------------------------------------------------------------------
// Unsplit reference expert straight from CHECKPOINT-layout trellis ([K16][N16][16*bits], words in file
// order): independent of exl3_repack_columns, the CPU tile layout, the socket split and every SIMD table.
// Decode uses a 64K mcg table built from exl3_mcg_value (bit-exact exllamav3 values).
struct Exl3RefExpert {
    const uint16_t* up = nullptr; uint32_t bits_up = 2;
    const uint16_t* dn = nullptr; uint32_t bits_dn = 3;
    const float* suh_up = nullptr; const float* svh_up = nullptr;
    const float* suh_dn = nullptr; const float* svh_dn = nullptr;
};

static const std::vector<float>& exl3_mcg_lut() {
    static const std::vector<float> lut = [] {
        std::vector<float> v(65536);
        for (uint32_t i = 0; i < 65536u; ++i) v[i] = exl3_mcg_value(i);
        return v;
    }();
    return lut;
}

// y[m][n] = sum_k x[m][k] W~[k][n] with W~ in checkpoint layout.
static void exl3_ref_matmul(const uint16_t* trellis, uint32_t bits, uint32_t K, uint32_t N,
                            const std::vector<std::vector<float>>& x, std::vector<std::vector<float>>& y) {
    const auto& lut = exl3_mcg_lut();
    const uint32_t n16 = N / 16u, nbits = 256u * bits, nwords = nbits / 32u;
    const size_t tile_u16 = 16u * bits;
    static constexpr uint32_t kRowOff[4] = {0u, 1u, 8u, 9u};
    for (auto& v : y) v.assign(N, 0.0f);
    std::vector<double> acc(static_cast<size_t>(x.size()) * N, 0.0);
    float w[16][16];
    for (uint32_t kt = 0; kt < K / 16u; ++kt) {
        for (uint32_t nt = 0; nt < n16; ++nt) {
            const uint16_t* tile = trellis + (static_cast<size_t>(kt) * n16 + nt) * tile_u16;
            for (uint32_t t = 0; t < 256u; ++t) {
                const uint32_t e = ((t + 1u) * bits) % nbits;
                const uint32_t last = (e + nbits - 1u) % nbits;
                const uint32_t i1 = last >> 5, i0 = (i1 + nwords - 1u) % nwords;
                const uint64_t pair = (static_cast<uint64_t>(exl3_tile_word(tile, i0, bits, false)) << 32) |
                                      exl3_tile_word(tile, i1, bits, false);
                const uint32_t idx = static_cast<uint32_t>(pair >> (31u - (last & 31u))) & 0xFFFFu;
                const uint32_t lane = t >> 3, j = t & 7u;
                w[2u * (lane & 3u) + kRowOff[j & 3u]][2u * ((lane >> 3) + (j >= 4u ? 4u : 0u)) + ((lane >> 2) & 1u)] = lut[idx];
            }
            for (size_t m = 0; m < x.size(); ++m) {
                const float* xk = x[m].data() + kt * 16u;
                double* am = acc.data() + m * N + nt * 16u;
                for (uint32_t k = 0; k < 16u; ++k) {
                    for (uint32_t n = 0; n < 16u; ++n) am[n] += static_cast<double>(xk[k]) * w[k][n];
                }
            }
        }
    }
    for (size_t m = 0; m < x.size(); ++m) {
        for (uint32_t n = 0; n < N; ++n) y[m][n] = static_cast<float>(acc[m * N + n]);
    }
}

// Full expert, unsplit, fp32/fp64: returns y (f32, before the bf16 store) for each bf16 input token.
static void exl3_ref_expert(const Exl3RefExpert& E, const std::vector<std::vector<uint16_t>>& x_bf16,
                            std::vector<std::vector<float>>& y_out) {
    const uint32_t H = ERGO_CPU_MOE_HIDDEN, I = ERGO_CPU_MOE_INTER;
    std::vector<std::vector<float>> xr(x_bf16.size(), std::vector<float>(H)), h, z, yy;
    for (size_t m = 0; m < x_bf16.size(); ++m) {
        for (uint32_t i = 0; i < H; ++i) xr[m][i] = bf16_to_f32(x_bf16[m][i]) * E.suh_up[i];
        for (uint32_t b = 0; b < H; b += kExl3Block) exl3_fwht128(xr[m].data() + b);
    }
    h.resize(xr.size());
    exl3_ref_matmul(E.up, E.bits_up, H, I, xr, h);
    z = h;
    for (size_t m = 0; m < z.size(); ++m) {
        for (uint32_t b = 0; b < I; b += kExl3Block) exl3_fwht128(z[m].data() + b);
        for (uint32_t i = 0; i < I; ++i) {
            const float u = z[m][i] * E.svh_up[i];
            z[m][i] = (u > 0.0f ? bf16_round_f32(u * u) : 0.0f) * E.suh_dn[i];
        }
        for (uint32_t b = 0; b < I; b += kExl3Block) exl3_fwht128(z[m].data() + b);
    }
    yy.resize(z.size());
    exl3_ref_matmul(E.dn, E.bits_dn, I, H, z, yy);
    y_out.assign(yy.size(), std::vector<float>(H));
    for (size_t m = 0; m < yy.size(); ++m) {
        for (uint32_t b = 0; b < H; b += kExl3Block) exl3_fwht128(yy[m].data() + b);
        for (uint32_t i = 0; i < H; ++i) y_out[m][i] = yy[m][i] * E.svh_dn[i];
    }
}

struct Exl3Cmp { double rel = 0.0, cosv = 1.0; };

static Exl3Cmp exl3_compare_bf16(const uint16_t* got, const float* ref) {
    double d2 = 0, r2 = 0, g2 = 0, dot = 0;
    for (uint32_t i = 0; i < ERGO_CPU_MOE_HIDDEN; ++i) {
        const double g = bf16_to_f32(got[i]), r = ref[i];
        d2 += (g - r) * (g - r); r2 += r * r; g2 += g * g; dot += g * r;
    }
    return {std::sqrt(d2) / (std::sqrt(r2) + 1e-30), dot / (std::sqrt(g2 * r2) + 1e-30)};
}

static void exl3_start_test_pools(SidecarEngine& eng, bool fake_numa, uint64_t spin_us) {
    const int ncores = std::max(2, static_cast<int>(std::thread::hardware_concurrency()));
    std::vector<int> c0, c1;
    for (int i = 0; i < std::min(ncores / 2, 4); ++i) c0.push_back(i);
    for (int i = std::min(ncores / 2, 4); i < std::min(ncores, 8); ++i) c1.push_back(i);
    if (c1.empty()) c1.push_back(0);
    eng.pools[0].start(0, c0, spin_us);
    if (fake_numa) eng.pools[1].start(0, c1, spin_us);
    eng.init_buffers(4, fake_numa);
}

static bool exl3_map_test_mailboxes(std::vector<RankMailbox>& mbs, const char* tag) {
    for (int r = 0; r < 4; ++r) {
        std::string p = std::string("/tmp/ergo_") + tag + "_rank_" + std::to_string(r) + ".bin";
        unlink(p.c_str());
        if (!mbs[r].map_file(p, true)) return false;
        std::memset(mbs[r].base, 0, 4096);
        mbs[r].ctrl()->magic = ERGO_CPU_MOE_MAGIC;
        mbs[r].ctrl()->rank = static_cast<uint32_t>(r);
        mbs[r].ctrl()->world_size = 4;
    }
    return true;
}

static void exl3_unmap_test_mailboxes(const char* tag) {
    for (int r = 0; r < 4; ++r) unlink((std::string("/tmp/ergo_") + tag + "_rank_" + std::to_string(r) + ".bin").c_str());
}

// Route M tokens to each (expert -> owning rank) for layer_idx through the real mailbox + split path.
// Returns out_row per (expert index, token).
static std::vector<std::vector<uint32_t>> exl3_route_and_run(
    SidecarEngine& eng, std::vector<RankMailbox>& mbs, uint32_t layer_idx,
    const std::vector<uint32_t>& eids, const std::vector<std::vector<uint16_t>>& x_bf16
) {
    const uint32_t M = static_cast<uint32_t>(x_bf16.size());
    uint32_t rank_routes[4] = {};
    for (uint32_t r = 0; r < 4; ++r) {
        for (uint32_t m = 0; m < M; ++m) {
            std::memcpy(mbs[r].in_bf16() + static_cast<size_t>(m) * ERGO_CPU_MOE_HIDDEN, x_bf16[m].data(),
                        ERGO_CPU_MOE_HIDDEN * sizeof(uint16_t));
        }
        mbs[r].req()->layer_idx = layer_idx;
        mbs[r].req()->num_cold_tokens = M;
        mbs[r].req()->num_tokens_total = M;
    }
    std::vector<std::vector<uint32_t>> rows(eids.size(), std::vector<uint32_t>(M));
    for (size_t ei = 0; ei < eids.size(); ++ei) {
        const uint32_t r = eids[ei] / 64u;
        for (uint32_t m = 0; m < M; ++m) {
            const uint32_t orow = rank_routes[r]++;
            mbs[r].routes()[orow] = {eids[ei], m, m, orow};
            rows[ei][m] = orow;
        }
    }
    for (uint32_t r = 0; r < 4; ++r) mbs[r].req()->num_cold_routes = rank_routes[r];
    eng.process_layer(layer_idx, mbs.data());
    return rows;
}

static int run_self_test_exl3(bool fake_numa, bool exact_f16, const std::string& fixture_csv) {
    const bool simd = exl3_cpu_has_avx512_path();
    std::printf("[self-test/exl3] AVX-512 VBMI path: %s | exact_f16=%d | fake_numa=%d\n",
                simd ? "yes" : "no (scalar reference)", exact_f16 ? 1 : 0, fake_numa ? 1 : 0);
    std::mt19937 rng(0xE3E3u);

    // 1. Tile GEMM: SIMD vs bit-by-bit scalar on random CPU-layout tiles.
    if (simd) {
        for (uint32_t bits : {2u, 3u, 4u}) {
            const uint32_t n_kt = 20, n_cols = 3;
            std::vector<uint16_t> cols(static_cast<size_t>(n_cols) * n_kt * 16u * bits);
            for (auto& w : cols) w = static_cast<uint16_t>(rng());
            for (uint32_t M : {1u, 2u, 3u}) {
                std::normal_distribution<float> nd(0.0f, 1.0f);
                std::vector<std::vector<float>> xs(M, std::vector<float>(n_kt * 16u)), y0(M, std::vector<float>(n_cols * 16u)), y1 = y0;
                std::vector<const float*> xp(M); std::vector<float*> p0(M), p1(M);
                for (uint32_t m = 0; m < M; ++m) {
                    for (auto& v : xs[m]) v = nd(rng);
                    xp[m] = xs[m].data(); p0[m] = y0[m].data(); p1[m] = y1[m].data();
                }
                exl3_gemm_cols(false, cols.data(), bits, n_kt, xp.data(), p0.data(), M, 0, n_cols);
                exl3_gemm_cols(true, cols.data(), bits, n_kt, xp.data(), p1.data(), M, 0, n_cols, true);
                double d2 = 0, r2 = 0;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t i = 0; i < n_cols * 16u; ++i) {
                        d2 += (y1[m][i] - y0[m][i]) * static_cast<double>(y1[m][i] - y0[m][i]);
                        r2 += static_cast<double>(y0[m][i]) * y0[m][i];
                    }
                }
                const double rel = std::sqrt(d2) / (std::sqrt(r2) + 1e-30);
                std::printf("[self-test/exl3] tile GEMM %u bpw M=%u (AVX-512 exact vs scalar): rel_l2=%.3e\n", bits, M, rel);
                if (rel > 1e-5) return 1;
            }
        }
    }

    // 2. Two synthetic layers (2/3 bpw and 4/3 bpw) through the real mailbox + intermediate-split path,
    //    against the unsplit checkpoint-layout reference.
    {
        SidecarEngine eng;
        eng.fmt = WeightFormat::Exl3Mcg;
        eng.exl3_exact_f16 = exact_f16;
        eng.exl3_simd = simd;
        if (!eng.exl3.allocate_arenas({{2u, 3u}, {4u, 3u}}, 256, fake_numa, false, true)) return 1;
        const uint32_t test_eids[2] = {0u, 65u};
        struct Owned { std::vector<uint16_t> up, dn; std::vector<float> svh_up, suh_dn, svh_dn; };
        std::vector<Owned> owned(4);
        std::uniform_real_distribution<float> mag(0.5f, 1.5f), small(0.004f, 0.012f);
        auto signed_vec = [&](std::vector<float>& v, size_t n, std::uniform_real_distribution<float>& d) {
            v.resize(n);
            for (auto& e : v) e = d(rng) * ((rng() & 1u) ? 1.0f : -1.0f);
        };
        for (uint32_t l = 0; l < 2u; ++l) {
            auto& L = eng.exl3.layers[l];
            signed_vec(L.suh_up, ERGO_CPU_MOE_HIDDEN, mag);
            for (uint32_t ei = 0; ei < 2u; ++ei) {
                auto& o = owned[l * 2u + ei];
                o.up.resize(static_cast<size_t>(kExl3UpKt) * kExl3UpNt * 16u * L.bits_up);
                o.dn.resize(static_cast<size_t>(kExl3DnKt) * kExl3DnNt * 16u * L.bits_dn);
                for (auto& w : o.up) w = static_cast<uint16_t>(rng());
                for (auto& w : o.dn) w = static_cast<uint16_t>(rng());
                signed_vec(o.svh_up, ERGO_CPU_MOE_INTER, small);
                signed_vec(o.suh_dn, ERGO_CPU_MOE_INTER, mag);
                signed_vec(o.svh_dn, ERGO_CPU_MOE_HIDDEN, small);
                eng.exl3.install_expert(l, test_eids[ei], o.up.data(), o.dn.data(), o.svh_up.data(), o.suh_dn.data(), o.svh_dn.data());
            }
        }
        exl3_start_test_pools(eng, fake_numa, 200);
        std::vector<RankMailbox> mbs(4);
        if (!exl3_map_test_mailboxes(mbs, "exl3_selftest")) return 1;

        // Reference once per expert for 7 tokens; each M uses the first M tokens.
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        std::vector<std::vector<uint16_t>> x7(7, std::vector<uint16_t>(ERGO_CPU_MOE_HIDDEN));
        for (auto& t : x7) for (auto& v : t) v = f32_to_bf16_rne(ud(rng));
        std::vector<std::vector<std::vector<float>>> ref(4);
        for (uint32_t l = 0; l < 2u; ++l) {
            for (uint32_t ei = 0; ei < 2u; ++ei) {
                const auto& o = owned[l * 2u + ei];
                const auto& L = eng.exl3.layers[l];
                Exl3RefExpert E{o.up.data(), L.bits_up, o.dn.data(), L.bits_dn, L.suh_up.data(),
                                o.svh_up.data(), o.suh_dn.data(), o.svh_dn.data()};
                exl3_ref_expert(E, x7, ref[l * 2u + ei]);
            }
        }
        for (uint32_t l = 0; l < 2u; ++l) {
            for (uint32_t M : {1u, 2u, 3u, 4u, 7u}) {
                std::vector<std::vector<uint16_t>> xm(x7.begin(), x7.begin() + M);
                const std::vector<uint32_t> eids = {test_eids[0], test_eids[1]};
                auto rows = exl3_route_and_run(eng, mbs, l, eids, xm);
                double worst = 0.0, min_cos = 1.0;
                for (uint32_t ei = 0; ei < 2u; ++ei) {
                    const uint32_t r = test_eids[ei] / 64u;
                    for (uint32_t m = 0; m < M; ++m) {
                        const auto c = exl3_compare_bf16(mbs[r].out_bf16() + static_cast<size_t>(rows[ei][m]) * ERGO_CPU_MOE_HIDDEN,
                                                         ref[l * 2u + ei][m].data());
                        worst = std::max(worst, c.rel);
                        min_cos = std::min(min_cos, c.cosv);
                    }
                }
                std::printf("[self-test/exl3] L%u (%u/%u bpw) split+mailbox M=%u vs unsplit checkpoint ref: rel_l2=%.3e cos=%.7f\n",
                            l, eng.exl3.layers[l].bits_up, eng.exl3.layers[l].bits_dn, M, worst, min_cos);
                if (worst > 3e-3 || min_cos < 0.99999) return 1;
            }
        }
        exl3_unmap_test_mailboxes("exl3_selftest");
    }

    // 3. Optional numpy fixtures from real Mia experts (tools/exl3ref/fetch_and_check.py)
    for (const auto& dir_str : [&] {
             std::vector<std::string> v;
             size_t p = 0;
             while (p < fixture_csv.size()) {
                 size_t c = fixture_csv.find(',', p);
                 v.push_back(fixture_csv.substr(p, c == std::string::npos ? std::string::npos : c - p));
                 if (c == std::string::npos) break;
                 p = c + 1;
             }
             return v;
         }()) {
        if (dir_str.empty()) continue;
        auto slurp = [&](const std::string& f) {
            std::ifstream ifs(dir_str + "/" + f, std::ios::binary);
            return std::vector<char>((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        };
        const auto meta_raw = slurp("meta.json");
        const std::string meta(meta_raw.begin(), meta_raw.end());
        auto num = [&](const char* k) {
            const size_t p = meta.find(k);
            return p == std::string::npos ? 0u : static_cast<uint32_t>(std::stoul(meta.substr(meta.find(':', p) + 1)));
        };
        const uint32_t M = num("\"M\""), bu = num("\"bits_up\""), bd = num("\"bits_dn\""), eid = num("\"expert\"");
        auto to_u16 = [](const std::vector<char>& raw) {
            std::vector<uint16_t> v(raw.size() / 2);
            std::memcpy(v.data(), raw.data(), v.size() * 2);
            return v;
        };
        auto to_f32_from_f16 = [&](const std::vector<char>& raw) {
            const auto h = to_u16(raw);
            std::vector<float> v(h.size());
            for (size_t i = 0; i < h.size(); ++i) v[i] = exl3_half_to_float(h[i]);
            return v;
        };
        const auto up = to_u16(slurp("up_proj.trellis.i16")), dn = to_u16(slurp("down_proj.trellis.i16"));
        const auto suh_up = to_f32_from_f16(slurp("up_proj.suh.f16")), svh_up = to_f32_from_f16(slurp("up_proj.svh.f16"));
        const auto suh_dn = to_f32_from_f16(slurp("down_proj.suh.f16")), svh_dn = to_f32_from_f16(slurp("down_proj.svh.f16"));
        const auto xr = to_u16(slurp("x.bf16"));
        const auto yr = slurp("y_ref.f32");
        if (M == 0 || up.empty() || dn.empty() || suh_up.size() != ERGO_CPU_MOE_HIDDEN || xr.size() != M * ERGO_CPU_MOE_HIDDEN) {
            std::fprintf(stderr, "[self-test/exl3] FAIL: unreadable fixture %s\n", dir_str.c_str());
            return 1;
        }
        SidecarEngine eng;
        eng.fmt = WeightFormat::Exl3Mcg;
        eng.exl3_exact_f16 = exact_f16;
        eng.exl3_simd = simd;
        if (!eng.exl3.allocate_arenas({{bu, bd}}, 256, fake_numa, false, true)) return 1;
        eng.exl3.layers[0].suh_up = suh_up;
        eng.exl3.install_expert(0, eid, up.data(), dn.data(), svh_up.data(), suh_dn.data(), svh_dn.data());
        exl3_start_test_pools(eng, fake_numa, 200);
        std::vector<RankMailbox> mbs(4);
        if (!exl3_map_test_mailboxes(mbs, "exl3_fixture")) return 1;
        std::vector<std::vector<uint16_t>> xm(M, std::vector<uint16_t>(ERGO_CPU_MOE_HIDDEN));
        for (uint32_t m = 0; m < M; ++m) std::memcpy(xm[m].data(), xr.data() + static_cast<size_t>(m) * ERGO_CPU_MOE_HIDDEN, ERGO_CPU_MOE_HIDDEN * 2);
        auto rows = exl3_route_and_run(eng, mbs, 0, {eid}, xm);
        double worst = 0.0, min_cos = 1.0;
        for (uint32_t m = 0; m < M; ++m) {
            const float* yref = reinterpret_cast<const float*>(yr.data()) + static_cast<size_t>(m) * ERGO_CPU_MOE_HIDDEN;
            const auto c = exl3_compare_bf16(mbs[eid / 64u].out_bf16() + static_cast<size_t>(rows[0][m]) * ERGO_CPU_MOE_HIDDEN, yref);
            worst = std::max(worst, c.rel);
            min_cos = std::min(min_cos, c.cosv);
        }
        exl3_unmap_test_mailboxes("exl3_fixture");
        std::printf("[self-test/exl3] fixture %s (E%u, %u/%u bpw, M=%u) vs numpy reference: rel_l2=%.3e cos=%.7f\n",
                    dir_str.c_str(), eid, bu, bd, M, worst, min_cos);
        if (worst > 3e-3 || min_cos < 0.99999) return 1;
    }

    std::printf("[self-test/exl3] ALL EXL3 CHECKS PASSED!\n");
    return 0;
}

// Real Mia checkpoint: load one layer through the production loader, run experts through the mailbox +
// split path, and compare with the unsplit reference computed from the raw checkpoint tensors.
static int run_parity_real_exl3(const std::string& dir, uint32_t ckpt_layer, const std::vector<uint32_t>& expert_ids,
                                bool fake_numa, bool exact_f16) {
    SidecarEngine eng;
    eng.fmt = WeightFormat::Exl3Mcg;
    eng.exl3_exact_f16 = exact_f16;
    std::printf("[parity/exl3] weights=%s | layer=%u | experts=%zu | AVX-512 VBMI=%d | exact_f16=%d | fake_numa=%d\n",
                dir.c_str(), ckpt_layer, expert_ids.size(), eng.exl3_simd ? 1 : 0, exact_f16 ? 1 : 0, fake_numa ? 1 : 0);
    eng.exl3.first_layer_id = ckpt_layer;
    if (!eng.exl3.load_from_dir(dir, 1, fake_numa, 4, !fake_numa, fake_numa, false)) {
        std::fprintf(stderr, "[parity/exl3] FATAL: failed loading layer %u from %s\n", ckpt_layer, dir.c_str());
        return 1;
    }
    exl3_start_test_pools(eng, fake_numa, 1000);
    std::vector<RankMailbox> mbs(4);
    if (!exl3_map_test_mailboxes(mbs, "exl3_parity")) return 1;

    constexpr uint32_t M = 4;
    std::mt19937 rng(0xE2600001u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<std::vector<uint16_t>> x(M, std::vector<uint16_t>(ERGO_CPU_MOE_HIDDEN));
    for (auto& t : x) for (auto& v : t) v = f32_to_bf16_rne(nd(rng));
    auto t0 = std::chrono::steady_clock::now();
    auto rows = exl3_route_and_run(eng, mbs, 0, expert_ids, x);
    auto t1 = std::chrono::steady_clock::now();
    std::printf("[parity/exl3] sidecar path: %zu experts x %u tokens in %.1f ms\n", expert_ids.size(), M,
                std::chrono::duration<double, std::milli>(t1 - t0).count());

    SafetensorsIndex ix;
    if (!ix.load(ErgoExl3Weights::shard_path(dir, ckpt_layer))) return 1;
    const int fd = open(ix.path.c_str(), O_RDONLY);
    if (fd < 0) return 1;
    double worst = 0.0;
    for (size_t ei = 0; ei < expert_ids.size(); ++ei) {
        const uint32_t e = expert_ids[ei];
        const auto& L = eng.exl3.layers[0];
        auto read_u16 = [&](const char* proj, const char* what, std::vector<uint16_t>& out) {
            const TensorSpan* sp = ix.find(ErgoExl3Weights::key(ckpt_layer, e, proj, what));
            if (!sp) return false;
            out.resize(sp->nbytes / 2u);
            return pread_exact(fd, reinterpret_cast<uint8_t*>(out.data()), sp->nbytes, sp->data_offset);
        };
        std::vector<uint16_t> up, dn, h_suh_up, h_svh_up, h_suh_dn, h_svh_dn;
        if (!read_u16("up_proj", "trellis", up) || !read_u16("down_proj", "trellis", dn) ||
            !read_u16("up_proj", "suh", h_suh_up) || !read_u16("up_proj", "svh", h_svh_up) ||
            !read_u16("down_proj", "suh", h_suh_dn) || !read_u16("down_proj", "svh", h_svh_dn)) {
            std::fprintf(stderr, "[parity/exl3] ERROR reading raw tensors for expert %u\n", e);
            close(fd);
            return 1;
        }
        auto f32 = [](const std::vector<uint16_t>& h) {
            std::vector<float> v(h.size());
            for (size_t i = 0; i < h.size(); ++i) v[i] = exl3_half_to_float(h[i]);
            return v;
        };
        const auto suh_up = f32(h_suh_up), svh_up = f32(h_svh_up), suh_dn = f32(h_suh_dn), svh_dn = f32(h_svh_dn);
        Exl3RefExpert E{up.data(), L.bits_up, dn.data(), L.bits_dn, suh_up.data(), svh_up.data(), suh_dn.data(), svh_dn.data()};
        std::vector<std::vector<float>> ref;
        exl3_ref_expert(E, x, ref);
        double e_worst = 0.0, e_cos = 1.0;
        for (uint32_t m = 0; m < M; ++m) {
            const auto c = exl3_compare_bf16(mbs[e / 64u].out_bf16() + static_cast<size_t>(rows[ei][m]) * ERGO_CPU_MOE_HIDDEN, ref[m].data());
            e_worst = std::max(e_worst, c.rel);
            e_cos = std::min(e_cos, c.cosv);
        }
        worst = std::max(worst, e_worst);
        std::printf("[parity/exl3] L%02u/E%03u (rank %u, %u/%u bpw, M=%u): vs unsplit checkpoint ref rel_l2=%.3e cos=%.7f\n",
                    ckpt_layer, e, e / 64u, L.bits_up, L.bits_dn, M, e_worst, e_cos);
    }
    close(fd);
    exl3_unmap_test_mailboxes("exl3_parity");
    if (worst > 3e-3) {
        std::fprintf(stderr, "[parity/exl3] FAIL: worst_rel=%.3e\n", worst);
        return 1;
    }
    std::printf("[parity/exl3] REAL_CHECKPOINT_PARITY_OK (worst_rel=%.3e)\n", worst);
    return 0;
}

// ---------------------------------------------------------------------------
// Built-in Benchmark (DDR5 bandwidth + H2 futex wake latency & idle CPU check)
// ---------------------------------------------------------------------------
static int run_bench(const std::string& numa0_spec, const std::string& numa1_spec, bool fake_numa, uint64_t idle_spin_us,
                     WeightFormat fmt, bool exl3_exact_f16) {
    const CpuIsa isa = detect_cpu_isa();
    auto cpus0 = parse_cpu_list(numa0_spec);
    auto cpus1 = (numa1_spec.empty() || numa1_spec == "none") ? std::vector<int>{} : parse_cpu_list(numa1_spec);
    if (fake_numa && cpus1.empty() && cpus0.size() >= 2) {
        size_t half = cpus0.size() / 2;
        cpus1.assign(cpus0.begin() + half, cpus0.end());
        cpus0.resize(half);
    }
    const bool dual = !cpus1.empty();
    SidecarEngine eng;
    eng.fmt = fmt;
    eng.exl3_exact_f16 = exl3_exact_f16;
    std::printf("[bench] weights=%s | ISA=%s | dual_pools=%d | pool0=%zu thr | pool1=%zu thr | idle_spin_us=%llu\n",
                format_name(fmt),
                fmt == WeightFormat::Exl3Mcg ? (eng.exl3_simd ? (exl3_exact_f16 ? "AVX-512 VBMI (exact fp16)" : "AVX-512 VBMI") : "Scalar")
                                             : isa_name(isa),
                dual ? 1 : 0, cpus0.size(), cpus1.size(), static_cast<unsigned long long>(idle_spin_us));

    const uint32_t n_exp = 64;   // 64 distinct experts (> L3 on EPYC 9665) for the rotating DRAM pattern
    double expert_bytes = static_cast<double>(kExpertBytes);
    if (fmt == WeightFormat::Exl3Mcg) {
        // Mia geometry (up 2 bpw, down 3 bpw); only experts 0..15 are touched, the rest stay unbacked.
        if (!eng.exl3.allocate_arenas({{2u, 3u}}, ERGO_CPU_MOE_NUM_EXPERTS, dual, !fake_numa, fake_numa)) return 1;
        const size_t hb = eng.exl3.layers[0].half_expert_bytes;
        std::memset(eng.exl3.arena[0].base, 0x33, hb * n_exp * (dual ? 1u : 2u));
        if (dual) std::memset(eng.exl3.arena[1].base, 0x33, hb * n_exp);
        // fp32 scale slices must stay finite: 0x33333333 = 4.2e-8 is fine for a timing run.
        expert_bytes = 2.0 * static_cast<double>(hb);
    } else {
        if (!eng.weights.allocate_arenas(1, n_exp, dual, !fake_numa, fake_numa)) return 1;
        std::memset(eng.weights.arena[0].base, 0x33, eng.weights.arena[0].bytes);
        if (dual) std::memset(eng.weights.arena[1].base, 0x33, eng.weights.arena[1].bytes);
    }

    eng.pools[0].start(0, cpus0, idle_spin_us);
    if (dual) eng.pools[1].start(fake_numa ? 0 : 1, cpus1, idle_spin_us);
    eng.init_buffers(4, dual);

    std::vector<RankMailbox> mbs(4);
    for (int r = 0; r < 4; ++r) {
        std::string p = "/tmp/ergo_bench_rank_" + std::to_string(r) + ".bin";
        unlink(p.c_str());
        if (!mbs[r].map_file(p, true)) return 1;
        std::memset(mbs[r].in_bf16(), 0x3F, 16 * ERGO_CPU_MOE_HIDDEN * sizeof(uint16_t));
    }

    auto bench_pattern = [&](const char* label, const std::vector<uint32_t>& eids, int iters) {
        for (int r = 0; r < 4; ++r) {
            mbs[r].req()->layer_idx = 0;
            mbs[r].req()->num_cold_tokens = 1;
            mbs[r].req()->num_tokens_total = 1;
            mbs[r].req()->num_cold_routes = (r == 0) ? static_cast<uint32_t>(eids.size()) : 0u;
        }
        for (size_t i = 0; i < eids.size(); ++i) {
            mbs[0].routes()[i] = {eids[i], 0u, 0u, static_cast<uint32_t>(i)};
        }
        eng.process_layer(0, mbs.data());
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) eng.process_layer(0, mbs.data());
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        double gbs = (static_cast<double>(eids.size()) * expert_bytes / 1e9) / (us * 1e-6);
        double gws = (static_cast<double>(eids.size()) * 2.0 * ERGO_CPU_MOE_HIDDEN * ERGO_CPU_MOE_INTER / 1e9) / (us * 1e-6);
        std::printf("[bench]   %-22s: %7.1f us/pass  (%5.1f GB/s, %6.1f G weights/s)\n", label, us, gbs, gws);
    };

    bench_pattern("1 expert (even E=0)",  {0}, 20);
    bench_pattern("1 expert (odd  E=1)",  {1}, 20);
    bench_pattern("2 experts (all even)", {0, 2}, 15);
    bench_pattern("2 experts (all odd)",  {1, 3}, 15);
    bench_pattern("4 experts (all even)", {0, 2, 4, 6}, 10);
    bench_pattern("4 experts (all odd)",  {1, 3, 5, 7}, 10);

    // Cache-cold pattern: every pass touches 4 experts never seen in the previous 15 passes, rotating
    // through all 64 allocated experts, so weights stream from DRAM (the patterns above repeat the same
    // experts and run largely from L3, which flatters memory-bound formats). Use this one for A/B.
    {
        for (int r = 0; r < 4; ++r) {
            mbs[r].req()->layer_idx = 0;
            mbs[r].req()->num_cold_tokens = 1;
            mbs[r].req()->num_tokens_total = 1;
            mbs[r].req()->num_cold_routes = (r == 0) ? 4u : 0u;
        }
        const int iters = 64;
        double total_us = 0.0;
        for (int it = -16; it < iters; ++it) {             // 16 warm-up passes cycle the arena once
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t e = (static_cast<uint32_t>(it + 16) * 4u + k) % n_exp;
                mbs[0].routes()[k] = {e, 0u, 0u, k};
            }
            auto t0 = std::chrono::steady_clock::now();
            eng.process_layer(0, mbs.data());
            auto t1 = std::chrono::steady_clock::now();
            if (it >= 0) total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        const double us = total_us / iters;
        const double gbs = (4.0 * expert_bytes / 1e9) / (us * 1e-6);
        const double gws = (4.0 * 2.0 * ERGO_CPU_MOE_HIDDEN * ERGO_CPU_MOE_INTER / 1e9) / (us * 1e-6);
        std::printf("[bench]   %-22s: %7.1f us/pass  (%5.1f GB/s, %6.1f G weights/s)  <- use for A/B\n",
                    "4 experts, DRAM rotate", us, gbs, gws);
    }

    // R2-P2-1 acceptance: measure dispatch-to-join p50/p99 after 5 ms inter-step idle gaps!
    auto noop_work = [](uint32_t, uint32_t, void*) {};
    {
        std::vector<double> gap5_us;
        gap5_us.reserve(20);
        // Warm up once
        eng.pools[0].launch(noop_work, nullptr);
        if (dual) eng.pools[1].launch(noop_work, nullptr);
        eng.pools[0].wait();
        if (dual) eng.pools[1].wait();
        for (int i = 0; i < 20; ++i) {
            usleep(5000); // 5 ms step gap
            uint64_t tw0 = steady_now_ns();
            eng.pools[0].launch(noop_work, nullptr);
            if (dual) eng.pools[1].launch(noop_work, nullptr);
            eng.pools[0].wait();
            if (dual) eng.pools[1].wait();
            uint64_t tw1 = steady_now_ns();
            gap5_us.push_back(static_cast<double>(tw1 - tw0) * 1e-3);
        }
        std::sort(gap5_us.begin(), gap5_us.end());
        double p50 = gap5_us[gap5_us.size() / 2];
        double p99 = gap5_us[(gap5_us.size() * 99) / 100];
        std::printf("[bench]   5ms-gap dispatch->join : p50=%.1f us  p99=%.1f us (idle_spin_us=%llu)\n",
                    p50, p99, static_cast<unsigned long long>(idle_spin_us));
    }

    // H2 acceptance: let workers park in FUTEX_WAIT_PRIVATE, then measure idle CPU over 1000 ms + futex wake!
    usleep(static_cast<useconds_t>(idle_spin_us + 25000));
    struct rusage ru0{}, ru1{};
    getrusage(RUSAGE_SELF, &ru0);
    usleep(1000000); // 1.0 s idle window (R2-P2-1 acceptance)
    getrusage(RUSAGE_SELF, &ru1);
    double cpu_ms =
        ((ru1.ru_utime.tv_sec - ru0.ru_utime.tv_sec) * 1e3 + (ru1.ru_utime.tv_usec - ru0.ru_utime.tv_usec) * 1e-3) +
        ((ru1.ru_stime.tv_sec - ru0.ru_stime.tv_sec) * 1e3 + (ru1.ru_stime.tv_usec - ru0.ru_stime.tv_usec) * 1e-3);
    double idle_pct_one_core = (cpu_ms / 1000.0) * 100.0;

    // Measure cold futex wake latency across 10 deep-sleep->wake cycles
    double wake_us_sum = 0.0;
    constexpr int kWakeIters = 10;
    for (int i = 0; i < kWakeIters; ++i) {
        usleep(static_cast<useconds_t>(idle_spin_us + 5000));
        uint64_t tw0 = steady_now_ns();
        eng.pools[0].launch(noop_work, nullptr);
        if (dual) eng.pools[1].launch(noop_work, nullptr);
        eng.pools[0].wait();
        if (dual) eng.pools[1].wait();
        uint64_t tw1 = steady_now_ns();
        wake_us_sum += static_cast<double>(tw1 - tw0) * 1e-3;
    }
    std::printf("[bench]   H2 idle CPU (1000ms)  : %.3f%% of 1 core | cold futex wake=%.1f us\n",
                idle_pct_one_core, wake_us_sum / kWakeIters);

    for (int r = 0; r < 4; ++r) unlink(("/tmp/ergo_bench_rank_" + std::to_string(r) + ".bin").c_str());
    return 0;
}

static void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --self-test                 Run AVX-512/AVX2 split parity, independence & validation tests\n"
        "  --bench                     Benchmark DDR5 throughput + H2 idle CPU & futex wake latency\n"
        "  --parity                    Verify real MXFP4 checkpoint through split+mailbox vs scalar ref\n"
        "  --experts <csv>             Comma-separated expert IDs for --parity (default: 0,7,128,255)\n"
        "  --dump-json <path>          Optional output JSON dump from --parity for numpy/EXL3 check\n"
        "  --fake-numa                 Run dual half-split pools on single socket (desktop testing)\n"
        "  --allow-numa-fallback       Allow MPOL_PREFERRED fallback if strict MPOL_BIND fails\n"
        "  --no-mlock                  Skip mlock() on NUMA weight arenas\n"
        "  --require-mlock             Fail startup if mlock() of NUMA arenas fails\n"
        "  --require-tmpfs             Fail startup if --shm-dir is not on tmpfs (also FLARE_ERGO_CPU_MOE_REQUIRE_TMPFS=1)\n"
        "  --idle-spin-us <us>         Worker pure-spin window before futex sleep (default: 20000)\n"
        "  --weights <dir>             Amazon-FMR/Ergo MXFP4 dir, or Mia-AiLab EXL3 dir (model-experts-NN.safetensors)\n"
        "  --format <auto|mxfp4|exl3>  Cold-expert weight format (default auto: exl3 if model-experts-01 exists;\n"
        "                              also FLARE_ERGO_CPU_MOE_FORMAT)\n"
        "  --exl3-exact-f16            Round each decoded EXL3 weight to fp16 like exllamav3 (bit-exact, ~35%% slower)\n"
        "  --first-layer <L>           --parity (EXL3): checkpoint layer to load and check (default 1)\n"
        "  --exl3-fixtures <a,b>       --self-test: also check numpy fixtures from tools/exl3ref (real Mia experts)\n"
        "  --shm-dir <dir>             Shared-memory mailbox dir (matching FLARE_ERGO_CPU_MOE_SHM_DIR)\n"
        "  --world-size <N>            EP world size (default: 4)\n"
        "  --layers <L>                Number of MoE layers to load (default: 63)\n"
        "  --numa0-cpus <spec>         NUMA 0 worker cores (default: 8-95; leaves 0-7 for Flare/OS)\n"
        "  --numa1-cpus <spec>         NUMA 1 worker cores (default: 96-191; 'none' = single-socket)\n"
        "  --io-threads <N>            Parallel safetensors loader threads (default: 16)\n",
        argv0);
}

int main(int argc, char** argv) {
    bool self_test = false;
    bool bench = false;
    bool parity = false;
    bool fake_numa = false;
    bool allow_numa_fallback = false;
    bool do_mlock = true;
    bool require_mlock = false;
    bool require_tmpfs = false;
    if (const char* env_tmpfs = std::getenv("FLARE_ERGO_CPU_MOE_REQUIRE_TMPFS")) {
        if (env_tmpfs[0] != '\0' && std::strcmp(env_tmpfs, "0") != 0 &&
            std::strcmp(env_tmpfs, "false") != 0 && std::strcmp(env_tmpfs, "off") != 0) {
            require_tmpfs = true;
        }
    }
    uint64_t idle_spin_us = 20000;
    std::string weights_dir;
    std::string shm_dir = "/dev/shm/ergo_cpu_moe";
    std::string experts_spec = "0,7,128,255";
    std::string dump_json;
    uint32_t world_size = 4;
    uint32_t num_layers = ERGO_CPU_MOE_NUM_LAYERS;
    std::string numa0_spec = "8-95";
    std::string numa1_spec = "96-191";
    uint32_t io_threads = 16;
    std::string format_spec = "auto";
    bool exl3_exact_f16 = false;
    uint32_t first_layer = 1;
    std::string fixture_dirs;
    if (const char* env_fmt = std::getenv("FLARE_ERGO_CPU_MOE_FORMAT")) {
        if (env_fmt[0] != '\0') format_spec = env_fmt;
    }

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--self-test") { self_test = true; }
        else if (arg == "--format" && i + 1 < argc) { format_spec = argv[++i]; }
        else if (arg == "--exl3-exact-f16") { exl3_exact_f16 = true; }
        else if (arg == "--first-layer" && i + 1 < argc) { first_layer = static_cast<uint32_t>(std::stoul(argv[++i])); }
        else if (arg == "--exl3-fixtures" && i + 1 < argc) { fixture_dirs = argv[++i]; }
        else if (arg == "--bench") { bench = true; }
        else if (arg == "--parity") { parity = true; }
        else if (arg == "--fake-numa") { fake_numa = true; }
        else if (arg == "--allow-numa-fallback") { allow_numa_fallback = true; }
        else if (arg == "--no-mlock") { do_mlock = false; }
        else if (arg == "--require-mlock") { require_mlock = true; }
        else if (arg == "--require-tmpfs") { require_tmpfs = true; }
        else if (arg == "--idle-spin-us" && i + 1 < argc) { idle_spin_us = std::stoull(argv[++i]); }
        else if (arg == "--weights" && i + 1 < argc) { weights_dir = argv[++i]; }
        else if (arg == "--shm-dir" && i + 1 < argc) { shm_dir = argv[++i]; }
        else if (arg == "--experts" && i + 1 < argc) { experts_spec = argv[++i]; }
        else if (arg == "--dump-json" && i + 1 < argc) { dump_json = argv[++i]; }
        else if (arg == "--world-size" && i + 1 < argc) { world_size = static_cast<uint32_t>(std::stoul(argv[++i])); }
        else if (arg == "--layers" && i + 1 < argc) { num_layers = static_cast<uint32_t>(std::stoul(argv[++i])); }
        else if (arg == "--numa0-cpus" && i + 1 < argc) { numa0_spec = argv[++i]; }
        else if (arg == "--numa1-cpus" && i + 1 < argc) { numa1_spec = argv[++i]; }
        else if (arg == "--io-threads" && i + 1 < argc) { io_threads = static_cast<uint32_t>(std::stoul(argv[++i])); }
        else if (arg == "-h" || arg == "--help") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str()); print_usage(argv[0]); return 2; }
    }

    WeightFormat fmt = WeightFormat::Mxfp4;
    if (format_spec == "exl3" || format_spec == "EXL3" || format_spec == "mia") {
        fmt = WeightFormat::Exl3Mcg;
    } else if (format_spec == "mxfp4" || format_spec == "MXFP4") {
        fmt = WeightFormat::Mxfp4;
    } else if (format_spec == "auto") {
        fmt = (!weights_dir.empty() && exl3_dir_looks_like_mia(weights_dir)) ? WeightFormat::Exl3Mcg : WeightFormat::Mxfp4;
    } else {
        std::fprintf(stderr, "ERROR: --format must be auto, mxfp4 or exl3 (got %s)\n", format_spec.c_str());
        return 2;
    }

    if (self_test) {
        const int rc_mx = run_self_test(fake_numa);
        if (rc_mx != 0) return rc_mx;
        return run_self_test_exl3(fake_numa, exl3_exact_f16, fixture_dirs);
    }
    if (bench) return run_bench(numa0_spec, numa1_spec, fake_numa, idle_spin_us, fmt, exl3_exact_f16);
    if (parity) {
        if (weights_dir.empty()) {
            std::fprintf(stderr, "ERROR: --parity requires --weights <dir>\n");
            return 2;
        }
        if (fmt == WeightFormat::Exl3Mcg) {
            return run_parity_real_exl3(weights_dir, first_layer, parse_u32_csv(experts_spec), fake_numa, exl3_exact_f16);
        }
        return run_parity_real(weights_dir, num_layers, parse_u32_csv(experts_spec), fake_numa, dump_json);
    }
    if (weights_dir.empty()) {
        std::fprintf(stderr, "ERROR: --weights <Ergo MXFP4 dir or Mia EXL3 dir> is required.\n");
        print_usage(argv[0]);
        return 2;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    auto cpus0 = parse_cpu_list(numa0_spec);
    auto cpus1 = (numa1_spec.empty() || numa1_spec == "none") ? std::vector<int>{} : parse_cpu_list(numa1_spec);
    if (fake_numa && cpus1.empty() && cpus0.size() >= 3) {
        size_t half = cpus0.size() / 2;
        cpus1.assign(cpus0.begin() + half, cpus0.end());
        cpus0.resize(half);
    }
    const bool dual_pools = !cpus1.empty();
    // P3: Require >= 2 CPUs in numa0 (1 master + >= 1 worker) so pool 0 can never be empty!
    if (cpus0.size() < 2) {
        std::fprintf(stderr,
            "[ergo-cpu-moe] FATAL: --numa0-cpus (%s) must provide at least 2 CPUs (1 master + >=1 worker), got %zu\n",
            numa0_spec.c_str(), cpus0.size());
        return 1;
    }
    const int master_cpu = cpus0.front();
    cpus0.erase(cpus0.begin());

    // R2-P1-3 + R2-P1-1: Validate tmpfs AND acquire single-instance flock BEFORE loading 535 GiB of weights!
    (void)mkdir(shm_dir.c_str(), 01770);
    if (!check_shm_dir_tmpfs(shm_dir, require_tmpfs)) return 1;
    const int lock_fd = acquire_instance_lock(shm_dir);
    if (lock_fd < 0) return 1;

    // R2-P2-2: Build union of worker CPUs so all 16 I/O loader threads run in parallel across cores!
    std::vector<int> loader_cpus = cpus0;
    loader_cpus.insert(loader_cpus.end(), cpus1.begin(), cpus1.end());

    SidecarEngine eng;
    eng.fmt = fmt;
    eng.exl3_exact_f16 = exl3_exact_f16;
    g_weight_format = static_cast<uint32_t>(fmt);
    if (fmt == WeightFormat::Exl3Mcg && !eng.exl3_simd) {
        std::fprintf(stderr,
            "[ergo-cpu-moe] WARN: CPU lacks AVX-512 F/BW/VL/DQ/VBMI; EXL3 experts will run on the scalar reference "
            "path (orders of magnitude slower). Pandora's EPYC 9665 (Zen 5) has the fast path.\n");
    }
    std::fprintf(stderr,
        "[ergo-cpu-moe] Starting sidecar (ABI v%u) | weights=%s | ISA=%s | split=2048+2048 | world=%u | layers=%u | "
        "dual_pools=%d (master=%d, n0=%zu, n1=%zu) | idle_spin_us=%llu\n",
        ERGO_CPU_MOE_VERSION, format_name(fmt),
        fmt == WeightFormat::Exl3Mcg ? (eng.exl3_simd ? (exl3_exact_f16 ? "AVX-512 VBMI (exact fp16)" : "AVX-512 VBMI") : "Scalar")
                                     : isa_name(eng.isa),
        world_size, num_layers, dual_pools ? 1 : 0,
        master_cpu, cpus0.size(), cpus1.size(), static_cast<unsigned long long>(idle_spin_us));

    auto t_load0 = std::chrono::steady_clock::now();
    const bool loaded = (fmt == WeightFormat::Exl3Mcg)
        ? eng.exl3.load_from_dir(
              weights_dir, num_layers, dual_pools, io_threads,
              !fake_numa, fake_numa || allow_numa_fallback,
              !fake_numa && do_mlock, !fake_numa && require_mlock, loader_cpus)
        : eng.weights.load_from_dir(
              weights_dir, num_layers, dual_pools, io_threads,
              !fake_numa, fake_numa || allow_numa_fallback,
              !fake_numa && do_mlock, !fake_numa && require_mlock, loader_cpus);
    if (!loaded) {
        std::fprintf(stderr, "[ergo-cpu-moe] FATAL: failed loading %s weights from %s\n", format_name(fmt), weights_dir.c_str());
        close(lock_fd);
        return 1;
    }
    auto t_load1 = std::chrono::steady_clock::now();
    const double load_s = std::max(1e-6, std::chrono::duration<double>(t_load1 - t_load0).count());
    const double load_gb = (fmt == WeightFormat::Exl3Mcg)
        ? static_cast<double>(eng.exl3.bytes_per_node()) * (dual_pools ? 2.0 : 1.0) / 1e9
        : static_cast<double>(num_layers) * ERGO_CPU_MOE_NUM_EXPERTS * kExpertBytes / 1e9;
    std::fprintf(stderr, "[ergo-cpu-moe] Loaded %u layers (%.1f GB resident) in %.2f s (%.2f GB/s).\n",
                 num_layers, load_gb, load_s, load_gb / load_s);

    // L4 + R2-P2-2: Pin master to NUMA-0 core AFTER parallel weight load, BEFORE scratch/input buffer allocation!
    if (master_cpu >= 0) NumaPool::pin_current_thread(master_cpu);

    eng.pools[0].start(0, cpus0, idle_spin_us);
    if (dual_pools) eng.pools[1].start(fake_numa ? 0 : 1, cpus1, idle_spin_us);
    eng.init_buffers(world_size, dual_pools);

    std::vector<RankMailbox> mailboxes(world_size);
    for (uint32_t r = 0; r < world_size; ++r) {
        std::string path = shm_dir + "/rank_" + std::to_string(r) + ".bin";
        if (!mailboxes[r].map_file(path, true)) {
            std::fprintf(stderr, "[ergo-cpu-moe] FATAL: failed mapping %s: %s\n", path.c_str(), strerror(errno));
            close(lock_fd);
            return 1;
        }
    }

    std::fprintf(stderr, "[ergo-cpu-moe] Ready! Watching %s/rank_0..%u.bin (ABI v%u, flock locked, independent per-rank servicing).\n",
                 shm_dir.c_str(), world_size - 1, ERGO_CPU_MOE_VERSION);

    std::vector<RankState> rstate(world_size);

    uint64_t last_work_ns = steady_now_ns();
    uint64_t last_hb_ns = 0;
    const uint64_t spin_ns = idle_spin_us * 1000ull;

    while (!g_shutdown.load(std::memory_order_acquire)) {
        const uint64_t now_ns = steady_now_ns();
        const bool do_hb = (now_ns - last_hb_ns) >= 10000000ull; // every 10 ms

        // 1. Per-rank attach handshake, explicit abandoned_seq re-sync (R2-P1-2), and heartbeat (B1)
        bool any_rank_enabled = false;
        for (uint32_t r = 0; r < world_size; ++r) {
            if (poll_rank_attach_and_sync(
                    r, mailboxes[r].ctrl(), mailboxes[r].req(),
                    mailboxes[r].ready(), mailboxes[r].stats(),
                    rstate[r], now_ns, do_hb)) {
                any_rank_enabled = true;
            }
        }
        if (do_hb) last_hb_ns = now_ns;

        // 2. Non-blocking scan for ANY ready rank (ZERO global barrier — B1!)
        //    Opportunistically coalesce other currently-ready ranks on the SAME layer_idx (M2).
        uint32_t batch_ranks[16];
        uint64_t batch_seqs[16];
        uint32_t batch_n = 0;
        uint32_t batch_layer = 0xFFFFFFFFu;

        for (uint32_t r = 0; r < world_size && batch_n < 16u; ++r) {
            if (rstate[r].attached_session == 0ull) continue;
            auto* c = mailboxes[r].ctrl();
            if (__atomic_load_n(&c->enabled, __ATOMIC_ACQUIRE) == 0u) continue;
            const uint64_t rseq = __atomic_load_n(&mailboxes[r].req()->req_seq, __ATOMIC_ACQUIRE);
            if (rseq < rstate[r].expected_seq) continue;

            // Validate immediately per-rank (B2 + M4)
            const uint32_t vstatus = validate_rank_request(r, world_size, eng.num_layers(), mailboxes[r], true);
            if (vstatus != ERGO_CPU_MOE_STATUS_OK) {
                auto* rd = mailboxes[r].ready();
                auto* st = mailboxes[r].stats();
                rd->status = vstatus;
                __atomic_fetch_add(&st->error_count, 1u, __ATOMIC_RELAXED);
                __atomic_store_n(&rd->ready_seq, rseq, __ATOMIC_RELEASE);
                __atomic_store_n(&st->heartbeat_ns, steady_now_ns(), __ATOMIC_RELEASE);
                rstate[r].expected_seq = rseq + 1ull;
                last_work_ns = steady_now_ns();
                continue;
            }

            const uint32_t lidx = mailboxes[r].req()->layer_idx;
            if (batch_n == 0u) {
                batch_layer = lidx;
                batch_ranks[batch_n] = r;
                batch_seqs[batch_n] = rseq;
                ++batch_n;
            } else if (lidx == batch_layer) {
                batch_ranks[batch_n] = r;
                batch_seqs[batch_n] = rseq;
                ++batch_n;
            }
        }

        if (batch_n == 0u) {
            // R2-P2-1: Keep dedicated master core spinning (zero 200-1000 us sleep jitter!) whenever
            // ANY rank is attached & enabled; fall back to sleep tiers only when no rank is enabled.
            if (any_rank_enabled) {
                ERGO_CPU_PAUSE();
            } else {
                const uint64_t idle_ns = (now_ns > last_work_ns) ? (now_ns - last_work_ns) : 0ull;
                if (spin_ns > 0 && idle_ns < spin_ns) {
                    ERGO_CPU_PAUSE();
                } else if (idle_ns < 10000000ull) {
                    usleep(200);
                } else {
                    // Deep idle with no rank enabled: 1 ms poll keeps master <0.5% of 1 core (H2).
                    usleep(1000);
                }
            }
            continue;
        }

        const uint64_t t0_ns = steady_now_ns();
        LayerEvalStats est = eng.process_ranks(batch_layer, mailboxes.data(), batch_ranks, batch_n);
        const uint64_t t1_ns = steady_now_ns();
        const uint32_t cpu_us = static_cast<uint32_t>((t1_ns - t0_ns) / 1000ull);
        last_work_ns = t1_ns;

        for (uint32_t bi = 0; bi < batch_n; ++bi) {
            const uint32_t r = batch_ranks[bi];
            const uint64_t rseq = batch_seqs[bi];
            ++rstate[r].total_layers;
            rstate[r].total_cold += est.per_rank_cold[r];
            rstate[r].total_ovf += est.per_rank_ovf[r];

            auto* rd = mailboxes[r].ready();
            auto* st = mailboxes[r].stats();
            rd->status = ERGO_CPU_MOE_STATUS_OK;
            if (est.total_routes > 0u) rd->last_cpu_us = cpu_us;
            rd->total_cold_evals = rstate[r].total_cold;
            rd->total_layers = rstate[r].total_layers;
            rd->total_overflow_evals = rstate[r].total_ovf;
            __atomic_store_n(&rd->ready_seq, rseq, __ATOMIC_RELEASE);
            __atomic_fetch_add(&st->completed_reqs, 1ull, __ATOMIC_RELAXED);
            __atomic_store_n(&st->heartbeat_ns, t1_ns, __ATOMIC_RELEASE);
            rstate[r].expected_seq = rseq + 1ull;
        }
    }

    uint64_t sum_l = 0, sum_c = 0, sum_o = 0;
    for (uint32_t r = 0; r < world_size; ++r) {
        auto* st = mailboxes[r].stats();
        __atomic_store_n(&st->daemon_state, ERGO_CPU_MOE_DAEMON_DETACHED, __ATOMIC_RELEASE);
        sum_l += rstate[r].total_layers;
        sum_c += rstate[r].total_cold;
        sum_o += rstate[r].total_ovf;
    }
    close(lock_fd);
    std::fprintf(stderr, "[ergo-cpu-moe] Shutdown complete (rank_layers=%llu, cold=%llu, overflow=%llu).\n",
                 static_cast<unsigned long long>(sum_l),
                 static_cast<unsigned long long>(sum_c),
                 static_cast<unsigned long long>(sum_o));
    return 0;
}
