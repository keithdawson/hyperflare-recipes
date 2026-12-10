// SPDX-License-Identifier: Apache-2.0
// Shared zero-copy GPU<->CPU mailbox ABI for Pandora Hybrid Ergo MoE
// (GPU Mia EXL3 hot experts || Dual-Socket EPYC MXFP4 cold/overflow experts).
//
// Each EP4 rank r in {0..3} maps one 20 MiB 2-MiB-aligned shared file:
//   <shm_dir>/rank_<r>.bin
// Plus one 4 KiB shared hot-residency mask file for cross-rank Improvement 2 overflow:
//   <shm_dir>/hot_masks.bin  (uint64_t[63][4], initialized to ~0ULL)
// Flare registers the exact mmap'd pages via cuMemHostRegister_v2(..., DEVICEMAP)
// so CUDA kernels and the native host CPU sidecar communicate directly over
// identical physical NUMA-0 RAM pages with zero syscalls and zero extra copies.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ERGO_CPU_MOE_MAGIC          0x45435055u /* "ECPU" */
#define ERGO_CPU_MOE_VERSION        3u
#define ERGO_CPU_MOE_HIDDEN         8192u
#define ERGO_CPU_MOE_INTER          4096u
#define ERGO_CPU_MOE_HALF_INTER     2048u       /* Dual-socket split along intermediate dim */
#define ERGO_CPU_MOE_NUM_LAYERS     63u         /* Ergo MoE layers 1..63 -> index 0..62 */
#define ERGO_CPU_MOE_NUM_EXPERTS    256u
#define ERGO_CPU_MOE_MAX_TOKENS     128u        /* Decode graphs T <= 128 */
#define ERGO_CPU_MOE_MAX_ROUTES     1024u       /* 128 * top_k(8) -> overflow impossible */
/* 250 ms bounded GPU wait timeout (480x below Helios 120s frame watchdog, >100x above normal CPU layer) */
#define ERGO_CPU_MOE_DEFAULT_TIMEOUT_NS 250000000ull

/* Route kind flag packed into bit 31 of ErgoCpuMoeRouteDesc.orig_tok_idx (preserves 16B uint4) */
#define ERGO_CPU_MOE_ROUTE_FLAG_OVERFLOW 0x80000000u
#define ERGO_CPU_MOE_ROUTE_TOK_MASK      0x7FFFFFFFu

/* Ready status codes (checked by GPU exlr8_cpu_moe_wait after acquire) */
#define ERGO_CPU_MOE_STATUS_OK          0u
#define ERGO_CPU_MOE_STATUS_BAD_LAYER   1u
#define ERGO_CPU_MOE_STATUS_BAD_ROUTE   2u
#define ERGO_CPU_MOE_STATUS_BAD_WORLD   3u
#define ERGO_CPU_MOE_STATUS_GPU_TIMEOUT 0xDEAD0001u

/* Cold-expert weight source in ErgoCpuMoeStats.weight_format (informational; layout-compatible with v3) */
#define ERGO_CPU_MOE_WEIGHTS_MXFP4      1u      /* Amazon-FMR/Ergo MXFP4 (separate copy of every expert) */
#define ERGO_CPU_MOE_WEIGHTS_EXL3_MCG   2u      /* Same Mia-AiLab EXL3 mcg weights as the GPU hot experts */

/* Daemon attach states in ErgoCpuMoeStats.daemon_state */
#define ERGO_CPU_MOE_DAEMON_DETACHED    0u
#define ERGO_CPU_MOE_DAEMON_ATTACHED    1u
#define ERGO_CPU_MOE_DAEMON_ERROR       2u

/* Byte offsets inside the 20 MiB per-rank shared mailbox file */
#define ERGO_CPU_MOE_OFF_CTRL        0u          /* Cache line 0: 64 B static/session header */
#define ERGO_CPU_MOE_OFF_REQ         64u         /* Cache line 1: 64 B GPU -> CPU doorbell */
#define ERGO_CPU_MOE_OFF_READY       128u        /* Cache line 2: 64 B CPU -> GPU doorbell */
#define ERGO_CPU_MOE_OFF_STATS       192u        /* Cache line 3: 64 B attach/heartbeat/watchdog telemetry */
#define ERGO_CPU_MOE_OFF_RUNTIME_CFG 256u        /* Cache line 4: 64 B runtime overflow/log config */
#define ERGO_CPU_MOE_RUNTIME_CFG_MAGIC 0x4F564631u /* "OVF1" */
#define ERGO_CPU_MOE_OFF_ROUTES      4096u       /* 1024 * 16 B = 16 KiB route table */
#define ERGO_CPU_MOE_OFF_IN_BF16     65536u      /* 128 * 8192 * 2 B = 2,097,152 B (2 MiB) */
#define ERGO_CPU_MOE_OFF_OUT_BF16    2162688u    /* 1024 * 8192 * 2 B = 16,777,216 B (16 MiB) */
#define ERGO_CPU_MOE_TOTAL_BYTES     20971520u   /* 20 MiB (10 * 2 MiB hugepages) */
/* 4 KiB shared hot_masks.bin layout:
 *   bytes [0..2015]    : uint64_t hot_masks[63][4]        (initialized 0xFF; live peer hot masks, H6)
 *   bytes [2048..4063] : uint64_t force_cold_masks[63][4] (initialized 0x00; static FLARE_ERGO_CPU_MOE_FORCE_COLD)
 */
#define ERGO_CPU_MOE_HOT_MASKS_BYTES      4096u
#define ERGO_CPU_MOE_OFF_FORCE_COLD_MASKS 2048u

/* Cache line 0 (offset 0): written by Flare at startup & watchdog re-arm; read by GPU & CPU */
typedef struct __attribute__((aligned(64))) ErgoCpuMoeCtrl {
    uint32_t magic;            /* ERGO_CPU_MOE_MAGIC */
    uint32_t version;          /* ERGO_CPU_MOE_VERSION */
    uint32_t enabled;          /* 0 = GPU PCIe fallback (until attached / re-armed), 1 = CPU offload active */
    uint32_t rank;             /* 0..world_size-1 */
    uint32_t world_size;       /* 4 for Pandora EP4 */
    uint32_t hidden_size;      /* 8192 */
    uint32_t max_tokens;       /* 128 */
    uint32_t max_cold_routes;  /* 1024 */
    uint64_t session_id;       /* Non-zero nonce set by Flare on each run (enables zero-reload restart) */
    uint64_t timeout_ns;       /* Bounded GPU spin timeout in ns (0 -> ERGO_CPU_MOE_DEFAULT_TIMEOUT_NS) */
    uint64_t abandoned_seq;    /* R2-P1-2: Release-stored by GPU wait timeout BEFORE enabled=0; daemon syncs only <= abandoned_seq */
    uint64_t reserved;
} ErgoCpuMoeCtrl;

/* Cache line 1 (offset 64): written ONLY by GPU in exlr8_cpu_moe_ring_doorbell */
typedef struct __attribute__((aligned(64))) ErgoCpuMoeReq {
    uint64_t req_seq;             /* Monotonic layer sequence counter (1, 2, 3, ...), Release store last */
    uint32_t layer_idx;           /* 0..62 (checkpoint layer_idx + 1) */
    uint32_t num_cold_routes;     /* 0..1024 (includes both mandatory cold + optional overflow routes) */
    uint32_t num_cold_tokens;     /* 0..128 unique tokens copied into in_bf16 */
    uint32_t num_tokens_total;    /* n_tok (valid tokens in decode batch) */
    uint32_t num_overflow_routes; /* Subset of num_cold_routes tagged OVERFLOW (telemetry) */
    uint32_t pad0;
    uint64_t reserved[4];
} ErgoCpuMoeReq;

/* Cache line 2 (offset 128): written by CPU sidecar (or GPU timeout status) */
typedef struct __attribute__((aligned(64))) ErgoCpuMoeReady {
    uint64_t ready_seq;            /* Mirrors req_seq with Release store once all out_bf16 rows are visible */
    uint32_t status;               /* ERGO_CPU_MOE_STATUS_* */
    uint32_t last_cpu_us;          /* Wall microseconds spent by CPU on last non-empty layer */
    uint64_t total_cold_evals;     /* Cumulative mandatory cold expert-route evaluations */
    uint64_t total_layers;         /* Cumulative layers served */
    uint64_t total_overflow_evals; /* Cumulative overflow expert-route evaluations (Improvement 2) */
    uint64_t reserved[3];
} ErgoCpuMoeReady;

/* Cache line 3 (offset 192): attach handshake, heartbeat, timeout & re-arm telemetry */
typedef struct __attribute__((aligned(64))) ErgoCpuMoeStats {
    uint64_t attached_session_id;  /* Written by daemon when attached to ctrl->session_id */
    uint64_t heartbeat_ns;         /* CLOCK_MONOTONIC ns updated periodically & per completed req by daemon */
    uint64_t completed_reqs;       /* Cumulative requests served for this rank */
    uint32_t gpu_timeout_count;    /* Incremented by GPU wait kernel on timeout */
    uint32_t error_count;          /* Incremented by daemon on non-OK status */
    uint32_t rearm_count;          /* Incremented by Helios watchdog when re-arming enabled=1 */
    uint32_t daemon_state;         /* ERGO_CPU_MOE_DAEMON_* */
    uint32_t weight_format;        /* ERGO_CPU_MOE_WEIGHTS_* written by daemon on attach (was pad[0]; 0 = older daemon) */
    uint32_t pad[5];
} ErgoCpuMoeStats;

/* Cache line 4 (offset 256): written by Flare at startup, read by GPU router kernel */
typedef struct __attribute__((aligned(64))) ErgoCpuMoeRuntimeCfg {
    uint32_t magic;             /* ERGO_CPU_MOE_RUNTIME_CFG_MAGIC ("OVF1") */
    uint32_t overflow_max;      /* 0 = disabled, 1..4 = greedy overflow max experts/layer */
    float    a_gpu;             /* GPU expert fixed weight-read cost (us) */
    float    b_gpu;             /* GPU per-token marginal cost (us) */
    float    a_cpu;             /* CPU expert fixed weight-read cost (us) */
    float    b_cpu;             /* CPU per-token marginal cost (us) */
    float    sync_us;           /* GPU<->CPU doorbell + wake sync overhead (us) */
    uint32_t use_sensitivity;   /* 0 = plain greedy 2.2, 1 = sensitivity tie-breaker 2.6 */
    uint32_t route_log_enabled; /* 0 = skip route_log_counts writes, 1 = log counts */
    uint32_t pad[7];
} ErgoCpuMoeRuntimeCfg;

/* Per-route descriptor at offset 4096 (16 bytes each, single uint4 GPU store) */
typedef struct __attribute__((aligned(16))) ErgoCpuMoeRouteDesc {
    uint32_t global_expert_id; /* 0..255 */
    uint32_t local_tok_idx;    /* 0..num_cold_tokens-1 -> row in in_bf16 */
    uint32_t orig_tok_idx;     /* bits[30:0] = orig tok (0..127); bit[31] = ERGO_CPU_MOE_ROUTE_FLAG_OVERFLOW */
    uint32_t out_row_idx;      /* 0..num_cold_routes-1 -> row in out_bf16 */
} ErgoCpuMoeRouteDesc;

#ifdef __cplusplus
static_assert(sizeof(ErgoCpuMoeCtrl) == 64, "ErgoCpuMoeCtrl must be 64B");
static_assert(sizeof(ErgoCpuMoeReq) == 64, "ErgoCpuMoeReq must be 64B");
static_assert(sizeof(ErgoCpuMoeReady) == 64, "ErgoCpuMoeReady must be 64B");
static_assert(sizeof(ErgoCpuMoeStats) == 64, "ErgoCpuMoeStats must be 64B");
static_assert(sizeof(ErgoCpuMoeRuntimeCfg) == 64, "ErgoCpuMoeRuntimeCfg must be 64B");
static_assert(sizeof(ErgoCpuMoeRouteDesc) == 16, "ErgoCpuMoeRouteDesc must be 16B");
static_assert(ERGO_CPU_MOE_OFF_OUT_BF16 + (uint64_t)ERGO_CPU_MOE_MAX_ROUTES * ERGO_CPU_MOE_HIDDEN * 2ull <= ERGO_CPU_MOE_TOTAL_BYTES,
              "Mailbox buffer exceeds ERGO_CPU_MOE_TOTAL_BYTES");
}
#endif
