// ============================================================================
// Wave-5 Native SM89 (Ada Lovelace, RTX 4090 D) Amazon Ergo TFQ5 (3.0 bpw)
// Hybrid Attn=TP8 / MoE=EP8 (E_local=32, H=8192, I_full=4096) Kernel Suite
//
// Compiled to pure ELF64 cubin (CUDA_DISABLE_JIT=1 / cuModuleLoadData ready):
//   nvcc -O3 --use_fast_math -std=c++17 --cubin -arch=sm_89 ergo_tfq5_ep8_sm89.cu
//
// Zero CPU sync on variable M_e (100% static CUDA Graph safe), 0 B stack frame,
// 0 B register spills, all kernels <= 48 KiB static SMEM!
//
// Components:
//   0. EP8 Route Grouping (global_to_local filter + d_counts/d_offsets +
//      route_to_pos + ErgoTask descriptors for BM in {16, 32, 64, 128}).
//   1. Engine A: Fused Single-Launch Grouped TFQ5 Prefill (BM=64 1x8 warps &
//      BM=128 4x4 warps with XOR-swizzled ldmatrix, FP16, FP8 e4m3, and
//      hybrid FP8-up -> FP16-down).
//   2. Engine B: Bank-Free Direct TFQ5 Dequant (FP16 & E4M3, 128B coalesced)
//      + Device-Count-Aware Persistent SM89 TC GEMMs (3-stage cp.async,
//      XOR-swizzled ldmatrix.x4, full-rate m16n8k16 FP16 & m16n8k32 FP8 with
//      native 128x128 TFQ5 sc + 1x128 act_sc) + Fused Prep / Epilogue /
//      FWHT+RMSNorm+Accum glue kernels.
//   3. EP8 Decode (T=1..144) with bank-free LUT, I=4096 streaming & split-K
//      down (including fast nb==1 chunked-8 path) + EP8 Fused Local Finalize
//      (exact FP32 per-expert RMSNorm + BF16 round + router_weight + accum).
// ============================================================================
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math.h>

static constexpr int RATE_X2 = 6;                    // 3.0 bpw (Ergo-TFQ-Balanced)
static constexpr uint32_t TW = 4u * RATE_X2;         // 24 u32 words (96 B) per 16x16 tile
static constexpr uint32_t BLK_WORDS = 64u * TW;      // 1536 u32 words (6144 B) per 128x128 block
static constexpr uint32_t MAX_GLOBAL_EXPERTS = 512u; // covers E_total=256 with headroom
static constexpr uint32_t MAX_LOCAL_EXPERTS  = 64u;  // covers E_local=32 with headroom

// 16-byte aligned task descriptor (slot >= 0 -> VRAM[slot]; slot <= -2 -> stage[-slot-2]; -1 -> Host[eid])
struct ErgoTask {
    uint32_t expert_id;
    int32_t  slot;
    uint32_t start;
    uint32_t count;
};

// ============================================================================
// Common Device Primitives
// ============================================================================
__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float bf16_round_f32(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return __bfloat162float(b);
}

__device__ __forceinline__ uint2 f32x4_to_h2x2_sat(float4 v) {
    __half2 h01 = __floats2half2_rn(
        fminf(fmaxf(v.x, -65504.0f), 65504.0f),
        fminf(fmaxf(v.y, -65504.0f), 65504.0f));
    __half2 h23 = __floats2half2_rn(
        fminf(fmaxf(v.z, -65504.0f), 65504.0f),
        fminf(fmaxf(v.w, -65504.0f), 65504.0f));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h01);
    out.y = *reinterpret_cast<const uint32_t*>(&h23);
    return out;
}

__device__ __forceinline__ uint2 f32x4_to_bf16x4(float4 v) {
    __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b01);
    out.y = *reinterpret_cast<const uint32_t*>(&b23);
    return out;
}

// SM89 native hardware FP32 -> E4M3x2 conversion:
// PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b puts a in upper byte (15:8), b in lower byte (7:0).
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float4 v) {
    uint16_t lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v.y), "f"(v.x));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v.w), "f"(v.z));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p)
    );
    return v;
}

__device__ __forceinline__ void st_wb_u4(uint4* p, uint4 v) {
    asm volatile(
        "st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16_zfill(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Separable contiguous 128-point orthonormal FWHT: H_128 = H_32 (x) H_4.
__device__ __forceinline__ void tfq5_fwht128_contig4(float4& v, uint32_t lane) {
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v.x = a0 + a1;
    v.y = b0 + b1;
    v.z = a0 - a1;
    v.w = b0 - b1;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        bool lo = ((lane & static_cast<uint32_t>(d)) == 0u);
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    constexpr float inv = 0.08838834764831845f;
    v.x *= inv;
    v.y *= inv;
    v.z *= inv;
    v.w *= inv;
}

// Bank-free TFQ5 (RATE_X2=6) Direct FP16 B-Fragment Decoder (LUT templated u16 or u32)
template <typename LutT>
__device__ __forceinline__ void tfq5_decode_b_fp16_reg6(
    uint32_t w_tile,
    const LutT* __restrict__ sm_lut,
    uint32_t lane,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
    const uint32_t b0 = 19u + 24u * lane;
    const uint32_t widx = b0 >> 5;
    const uint32_t off  = b0 & 31u;
    const uint32_t t0_raw = __shfl_sync(0xFFFFFFFFu, w_tile, (widx > 0u) ? (widx - 1u) : 0u);
    const uint32_t t0 = (widx == 0u) ? 0x00005A5Au : t0_raw;
    const uint32_t t1 = __shfl_sync(0xFFFFFFFFu, w_tile, widx);
    const uint32_t t2_raw = __shfl_sync(0xFFFFFFFFu, w_tile, (widx + 1u < 24u) ? (widx + 1u) : 23u);
    const uint32_t t2 = (widx + 1u < 24u) ? t2_raw : 0u;

    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);

    const uint32_t s0 =  hi32 >> 16;
    const uint32_t s1 = (hi32 >> 13) & 0xFFFFu;
    const uint32_t s2 = (hi32 >> 10) & 0xFFFFu;
    const uint32_t s3 = (hi32 >>  7) & 0xFFFFu;
    const uint32_t s4 = (hi32 >>  4) & 0xFFFFu;
    const uint32_t s5 = (hi32 >>  1) & 0xFFFFu;
    const uint32_t s6 = __funnelshift_r(lo32, hi32, 30u) & 0xFFFFu;
    const uint32_t s7 = __funnelshift_r(lo32, hi32, 27u) & 0xFFFFu;

    const uint32_t h0 = static_cast<uint32_t>(sm_lut[(s0 * 0x61C88647u) >> 21]);
    const uint32_t h1 = static_cast<uint32_t>(sm_lut[(s1 * 0x61C88647u) >> 21]);
    const uint32_t h2 = static_cast<uint32_t>(sm_lut[(s2 * 0x61C88647u) >> 21]);
    const uint32_t h3 = static_cast<uint32_t>(sm_lut[(s3 * 0x61C88647u) >> 21]);
    const uint32_t h4 = static_cast<uint32_t>(sm_lut[(s4 * 0x61C88647u) >> 21]);
    const uint32_t h5 = static_cast<uint32_t>(sm_lut[(s5 * 0x61C88647u) >> 21]);
    const uint32_t h6 = static_cast<uint32_t>(sm_lut[(s6 * 0x61C88647u) >> 21]);
    const uint32_t h7 = static_cast<uint32_t>(sm_lut[(s7 * 0x61C88647u) >> 21]);

    b0_lo = __byte_perm(h0, h1, 0x5410u);
    b1_lo = __byte_perm(h2, h3, 0x5410u);
    b0_hi = __byte_perm(h4, h5, 0x5410u);
    b1_hi = __byte_perm(h6, h7, 0x5410u);
}

// Bank-free TFQ5 Direct E4M3 16x16 Tile Decoder -> Contiguous 4-byte K-layout!
// Outputs:
//   b_lo: 4 contiguous e4m3 bytes at row=(lane>>2),     k=4*(lane&3)+{0,1,2,3}
//   b_hi: 4 contiguous e4m3 bytes at row=(lane>>2)+8,   k=4*(lane&3)+{0,1,2,3}
// Exact match for mma.m16n8k32 B-fragment (half of K=32) AND coalesced SMEM stores!
__device__ __forceinline__ void tfq5_decode_b_e4m3_contig4(
    uint32_t w_tile,
    const uint32_t* __restrict__ sm_lut_e4m3,
    uint32_t lane,
    uint32_t& b_lo, uint32_t& b_hi
) {
    const uint32_t b0 = 19u + 24u * lane;
    const uint32_t widx = b0 >> 5;
    const uint32_t off  = b0 & 31u;
    const uint32_t t0_raw = __shfl_sync(0xFFFFFFFFu, w_tile, (widx > 0u) ? (widx - 1u) : 0u);
    const uint32_t t0 = (widx == 0u) ? 0x00005A5Au : t0_raw;
    const uint32_t t1 = __shfl_sync(0xFFFFFFFFu, w_tile, widx);
    const uint32_t t2_raw = __shfl_sync(0xFFFFFFFFu, w_tile, (widx + 1u < 24u) ? (widx + 1u) : 23u);
    const uint32_t t2 = (widx + 1u < 24u) ? t2_raw : 0u;

    const uint32_t hi32 = __funnelshift_l(t1, t0, off);
    const uint32_t lo32 = __funnelshift_l(t2, t1, off);

    const uint32_t s0 =  hi32 >> 16;
    const uint32_t s1 = (hi32 >> 13) & 0xFFFFu;
    const uint32_t s2 = (hi32 >> 10) & 0xFFFFu;
    const uint32_t s3 = (hi32 >>  7) & 0xFFFFu;
    const uint32_t s4 = (hi32 >>  4) & 0xFFFFu;
    const uint32_t s5 = (hi32 >>  1) & 0xFFFFu;
    const uint32_t s6 = __funnelshift_r(lo32, hi32, 30u) & 0xFFFFu;
    const uint32_t s7 = __funnelshift_r(lo32, hi32, 27u) & 0xFFFFu;

    const uint32_t e0 = sm_lut_e4m3[(s0 * 0x61C88647u) >> 21];
    const uint32_t e1 = sm_lut_e4m3[(s1 * 0x61C88647u) >> 21];
    const uint32_t e2 = sm_lut_e4m3[(s2 * 0x61C88647u) >> 21];
    const uint32_t e3 = sm_lut_e4m3[(s3 * 0x61C88647u) >> 21];
    const uint32_t e4 = sm_lut_e4m3[(s4 * 0x61C88647u) >> 21];
    const uint32_t e5 = sm_lut_e4m3[(s5 * 0x61C88647u) >> 21];
    const uint32_t e6 = sm_lut_e4m3[(s6 * 0x61C88647u) >> 21];
    const uint32_t e7 = sm_lut_e4m3[(s7 * 0x61C88647u) >> 21];

    // Pack {e0, e1} (k=2t+{0,1}) in lo16, {e2, e3} (k=2t+{8,9}) in hi16
    const uint32_t v_lo = __byte_perm(__byte_perm(e0, e1, 0x0040u), __byte_perm(e2, e3, 0x0040u), 0x5410u);
    const uint32_t v_hi = __byte_perm(__byte_perm(e4, e5, 0x0040u), __byte_perm(e6, e7, 0x0040u), 0x5410u);

    // 4-lane shuffle to contiguous k = 4*t + {0,1,2,3}
    const uint32_t t = lane & 3u;
    const uint32_t base = lane & ~3u;
    const uint32_t src_a = base | ((t & 1u) << 1);
    const uint32_t src_b = src_a | 1u;
    const uint32_t va_lo = __shfl_sync(0xFFFFFFFFu, v_lo, src_a);
    const uint32_t vb_lo = __shfl_sync(0xFFFFFFFFu, v_lo, src_b);
    const uint32_t va_hi = __shfl_sync(0xFFFFFFFFu, v_hi, src_a);
    const uint32_t vb_hi = __shfl_sync(0xFFFFFFFFu, v_hi, src_b);
    const uint32_t sel = (t < 2u) ? 0x5410u : 0x7632u;
    b_lo = __byte_perm(va_lo, vb_lo, sel);
    b_hi = __byte_perm(va_hi, vb_hi, sel);
}

__device__ __forceinline__ void tfq5_mma_f16_16x16x16_smem(
    float (&d)[8], const __half* __restrict__ sm_a, uint32_t stride, uint32_t kc,
    uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane
) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    const __half* a0p = sm_a + g * stride + kc + t;
    const __half* a1p = a0p + 8u * stride;
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 8u);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 8u);
    mma_m16n8k16_f16(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0_lo, b1_lo);
    mma_m16n8k16_f16(d[4], d[5], d[6], d[7], a0, a1, a2, a3, b0_hi, b1_hi);
}

__device__ __forceinline__ void tfq5_mma_e4m3_16x16x32_smem(
    float (&d)[8], const uint8_t* __restrict__ sm_a, uint32_t stride, uint32_t kc,
    uint32_t b0_lo, uint32_t b1_lo, uint32_t b0_hi, uint32_t b1_hi, uint32_t lane
) {
    const uint32_t g = lane >> 2, t = (lane & 3u) << 2;
    const uint8_t* a0p = sm_a + g * stride + kc + t;
    const uint8_t* a1p = a0p + 8u * stride;
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(a0p);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(a1p);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(a0p + 16u);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(a1p + 16u);
    mma_m16n8k32_e4m3(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0_lo, b1_lo);
    mma_m16n8k32_e4m3(d[4], d[5], d[6], d[7], a0, a1, a2, a3, b0_hi, b1_hi);
}

// ============================================================================
// Section 0: EP8 Route Grouper (1 CTA, 256 threads)
//   - Filters global topk_ids[T, top_k] through optional global_to_local[E_global]
//     (if nullptr, treats topk_ids directly as local [0..E_local-1]).
//   - Emits d_counts[E_local], d_offsets[E_local], d_total_routes[1],
//     sorted_tok_ids, sorted_route_idx, route_to_pos[T*top_k], tasks, num_tasks.
//   - 100% static CUDA Graph safe (respects valid_tokens_ptr & active_slots_ptr).
// ============================================================================
template <uint32_t BM>
__device__ __forceinline__ void ep8_route_group_impl(
    const int32_t* __restrict__ topk_ids,          // [max_tokens * top_k]
    const int32_t* __restrict__ valid_tokens_ptr,  // [1] or nullptr
    const int32_t* __restrict__ global_to_local,   // [E_global] or nullptr
    const int32_t* __restrict__ expert_to_slot,    // [E_local] or nullptr
    const int32_t* __restrict__ active_slots_ptr,  // [1] or nullptr
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t* __restrict__ d_counts,               // [E_local]
    uint32_t* __restrict__ d_offsets,              // [E_local]
    uint32_t* __restrict__ d_total_routes,         // [1]
    int32_t* __restrict__ sorted_tok_ids,          // [max_routes]
    int32_t* __restrict__ sorted_route_idx,        // [max_routes]
    int32_t* __restrict__ route_to_pos,            // [max_tokens * top_k] or nullptr
    ErgoTask* __restrict__ tasks,                  // [max_tasks]
    uint32_t* __restrict__ num_tasks_out           // [1]
) {
    __shared__ int32_t  s_g2l[MAX_GLOBAL_EXPERTS];
    __shared__ uint32_t s_w_cnt[8][MAX_LOCAL_EXPERTS];
    __shared__ uint32_t s_counts[MAX_LOCAL_EXPERTS];
    __shared__ uint32_t s_offsets[MAX_LOCAL_EXPERTS];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;
    const uint32_t max_routes_all = max_tokens * top_k;

    for (uint32_t i = tid; i < 8u * MAX_LOCAL_EXPERTS; i += 256u) {
        s_w_cnt[i / MAX_LOCAL_EXPERTS][i % MAX_LOCAL_EXPERTS] = 0u;
    }
    if (global_to_local != nullptr) {
        for (uint32_t g = tid; g < num_global_experts; g += 256u) s_g2l[g] = global_to_local[g];
    }
    __syncthreads();

    // Deterministic 8-warp contiguous partitioning (32-aligned chunks, 0 atomics, strictly ordered by route idx!)
    const uint32_t per_warp = ((n_routes + 255u) >> 8) * 32u;
    const uint32_t c0 = (warp * per_warp < n_routes) ? (warp * per_warp) : n_routes;
    const uint32_t c1 = (c0 + per_warp < n_routes) ? (c0 + per_warp) : n_routes;

    for (uint32_t r_b = c0; r_b < c1; r_b += 32u) {
        const uint32_t r = r_b + lane;
        int32_t key = -1;
        if (r < c1) {
            int32_t ge = topk_ids[r];
            if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
                int32_t le = (global_to_local != nullptr) ? s_g2l[ge] : ge;
                if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) key = le;
            }
        }
        uint32_t m = __match_any_sync(0xFFFFFFFFu, key);
        if (key >= 0 && (m & ((1u << lane) - 1u)) == 0u) {
            s_w_cnt[warp][key] += __popc(m);
        }
    }
    __syncthreads();

    if (tid < num_local_experts) {
        uint32_t tot = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_w_cnt[w][tid];
        s_counts[tid] = tot;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t eff_slots = max_slots;
        if (active_slots_ptr != nullptr) {
            int32_t as = active_slots_ptr[0];
            if (as < 0) as = 0;
            if (static_cast<uint32_t>(as) < eff_slots) eff_slots = static_cast<uint32_t>(as);
        }
        uint32_t acc = 0u, nt = 0u;
        for (uint32_t e = 0u; e < num_local_experts; ++e) {
            uint32_t c = s_counts[e];
            s_offsets[e] = acc;
            d_counts[e] = c;
            d_offsets[e] = acc;
            if (c > 0u) {
                int32_t sl = (expert_to_slot != nullptr) ? expert_to_slot[e] : static_cast<int32_t>(e);
                if (sl >= static_cast<int32_t>(eff_slots)) sl = -1;
                uint32_t off = acc;
                uint32_t rem = c;
                while (rem > 0u) {
                    uint32_t take = (rem < BM) ? rem : BM;
                    tasks[nt++] = ErgoTask{e, sl, off, take};
                    off += take;
                    rem -= take;
                }
                acc += c;
            }
        }
        d_total_routes[0] = acc;
        num_tasks_out[0] = nt;
    }
    __syncthreads();

    // Exclusive prefix across warps into s_w_cnt[w][e] (now holds each warp's exact starting write cursor!)
    if (tid < num_local_experts) {
        uint32_t cur = s_offsets[tid];
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            uint32_t c = s_w_cnt[w][tid];
            s_w_cnt[w][tid] = cur;
            cur += c;
        }
    }
    __syncthreads();

    // Deterministic scatter (strictly ascending route order within every expert, 0 atomics!)
    for (uint32_t r_b = c0; r_b < c1; r_b += 32u) {
        const uint32_t r = r_b + lane;
        int32_t key = -1;
        if (r < c1) {
            int32_t ge = topk_ids[r];
            if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
                int32_t le = (global_to_local != nullptr) ? s_g2l[ge] : ge;
                if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) key = le;
            }
        }
        uint32_t m = __match_any_sync(0xFFFFFFFFu, key);
        uint32_t rank = __popc(m & ((1u << lane) - 1u));
        uint32_t cnt  = __popc(m);
        uint32_t pos = 0u;
        if (key >= 0) pos = s_w_cnt[warp][key] + rank;
        __syncwarp();
        if (key >= 0 && rank == 0u) s_w_cnt[warp][key] += cnt;
        __syncwarp();
        if (r < c1) {
            if (key >= 0) {
                sorted_tok_ids[pos] = static_cast<int32_t>(r / top_k);
                sorted_route_idx[pos] = static_cast<int32_t>(r);
                if (route_to_pos != nullptr) route_to_pos[r] = static_cast<int32_t>(pos);
            } else if (route_to_pos != nullptr) {
                route_to_pos[r] = -1;
            }
        }
    }
    if (route_to_pos != nullptr) {
        for (uint32_t r = n_routes + tid; r < max_routes_all; r += 256u) {
            route_to_pos[r] = -1;
        }
    }
}

#define DEFINE_EP8_GROUP(NAME, BM) \
extern "C" __global__ __launch_bounds__(256, 2) void NAME( \
    const int32_t* topk_ids, const int32_t* valid_tokens_ptr, \
    const int32_t* global_to_local, const int32_t* expert_to_slot, const int32_t* active_slots_ptr, \
    uint32_t max_tokens, uint32_t top_k, uint32_t num_global_experts, uint32_t num_local_experts, uint32_t max_slots, \
    uint32_t* d_counts, uint32_t* d_offsets, uint32_t* d_total_routes, \
    int32_t* sorted_tok_ids, int32_t* sorted_route_idx, int32_t* route_to_pos, \
    ErgoTask* tasks, uint32_t* num_tasks_out \
) { \
    ep8_route_group_impl<BM>( \
        topk_ids, valid_tokens_ptr, global_to_local, expert_to_slot, active_slots_ptr, \
        max_tokens, top_k, num_global_experts, num_local_experts, max_slots, \
        d_counts, d_offsets, d_total_routes, sorted_tok_ids, sorted_route_idx, route_to_pos, tasks, num_tasks_out); \
}

DEFINE_EP8_GROUP(ep8_route_group_bm16,  16)
DEFINE_EP8_GROUP(ep8_route_group_bm32,  32)
DEFINE_EP8_GROUP(ep8_route_group_bm64,  64)
DEFINE_EP8_GROUP(ep8_route_group_bm128, 128)
DEFINE_EP8_GROUP(ep8_route_group_bm256, 256)
DEFINE_EP8_GROUP(ep8_route_group_bm320, 320)

// ============================================================================
// Section 1A: Engine A — Fused Single-Launch BM=64 Grouped TFQ5 (1x8 warps)
//   - Bank-free uint32_t sm_lut[2048] (8 KiB)
//   - Direct register B-fragment (ZERO weight SMEM, ZERO weight L2 writeback)
//   - Supports FP16 (m16n8k16) AND FP8 E4M3 (m16n8k32), plus hybrid FP8->FP16!
// ============================================================================
union Ep8SmBuf64F16 {
    __half a[64 * 136];
    float  out[16 * 128];
};

union Ep8SmBuf64F8 {
    uint8_t a[64 * 144];
    float   out[16 * 128];
};

template <bool OUT_FP8>
__device__ __forceinline__ void ep8_fused_up_bm64_fp16_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_up,
    const __half* __restrict__ su_up,
    const __half* __restrict__ sv_up,
    const __half* __restrict__ su_down,
    const uint16_t* __restrict__ lut_fp16,
    const uint16_t* __restrict__ X_bf16,
    const int32_t* __restrict__ sorted_tok_ids,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    void* __restrict__ act_rot_void,
    float* __restrict__ act_bc_scale,
    uint32_t H,
    uint32_t I_full
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = I_full >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = H >> 7;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start;
    const uint32_t nb = task.count;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint32_t sm_lut[2048];
    __shared__ Ep8SmBuf64F16 sm_buf;
    __shared__ int32_t sm_tok[64];

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = static_cast<uint32_t>(lut_fp16[i]);
    if (tid < nb) sm_tok[tid] = sorted_tok_ids[start + tid];
    __syncthreads();

    const uint64_t up_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* expert_base = (slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words);
    const uint32_t* W_rb = expert_base + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* su_ptr = su_up + static_cast<uint64_t>(eid) * H;
    const __half* sc_row = sc_up + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        const uint32_t c0 = bc * 128u;
        uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
        float2 su01 = __half22float2(u32_to_h2(su_u2.x));
        float2 su23 = __half22float2(u32_to_h2(su_u2.y));

        for (uint32_t m = warp; m < nb; m += 8u) {
            const uint16_t* src = X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0;
            uint2 x_u2 = __ldg(reinterpret_cast<const uint2*>(src + 4u * lane));
            float4 v = make_float4(
                bf16_lo_to_f32(x_u2.x) * su01.x,
                bf16_hi_to_f32(x_u2.x) * su01.y,
                bf16_lo_to_f32(x_u2.y) * su23.x,
                bf16_hi_to_f32(x_u2.y) * su23.y
            );
            tfq5_fwht128_contig4(v, lane);
            *reinterpret_cast<uint2*>(sm_buf.a + m * 136u + 4u * lane) = f32x4_to_h2x2_sat(v);
        }
        const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
        uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_base + lane) : 0u;
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            uint32_t w_next = 0u;
            if (tc8 + 1u < 8u && lane < 24u) {
                w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
            }
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (uint32_t ms = 0u; ms < 4u; ++ms) {
                if (ms * 16u < nb) {
                    tfq5_mma_f16_16x16x16_smem(b0[ms], sm_buf.a + ms * 16u * 136u, 136u, tc8 * 16u,
                                               b0_lo, b1_lo, b0_hi, b1_hi, lane);
                }
            }
            w_cur = w_next;
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[ms][i] = fmaf(b0[ms][i], fsc, acc[ms][i]);
        __syncthreads();
    }

    const uint32_t r0 = br * 128u;
    const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_full + r0;
    const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_full + r0;
    uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_ptr  + 4u * lane));
    uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(dsu_ptr + 4u * lane));
    float2 sv01  = __half22float2(u32_to_h2(sv_u2.x));
    float2 sv23  = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
    float2 dsu23 = __half22float2(u32_to_h2(dsu_u2.y));

    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    #pragma unroll
    for (uint32_t ms = 0u; ms < 4u; ++ms) {
        const uint32_t m_base = ms * 16u;
        if (m_base < nb) {
            const uint32_t pass_rows = (nb - m_base < 16u) ? (nb - m_base) : 16u;
            if (r_lo < pass_rows) {
                float* p = sm_buf.out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (r_hi < pass_rows) {
                float* p = sm_buf.out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (uint32_t r_p = warp; r_p < pass_rows; r_p += 8u) {
                float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                float u0 = fmaxf(v.x * sv01.x, 0.0f);
                float u1 = fmaxf(v.y * sv01.y, 0.0f);
                float u2 = fmaxf(v.z * sv23.x, 0.0f);
                float u3 = fmaxf(v.w * sv23.y, 0.0f);
                float4 z = make_float4(
                    bf16_round_f32(u0 * u0) * dsu01.x,
                    bf16_round_f32(u1 * u1) * dsu01.y,
                    bf16_round_f32(u2 * u2) * dsu23.x,
                    bf16_round_f32(u3 * u3) * dsu23.y
                );
                tfq5_fwht128_contig4(z, lane);
                float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                const uint32_t pos = start + m_base + r_p;
                if constexpr (OUT_FP8) {
                    const float s_bc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_s = 1.0f / s_bc;
                    uint8_t* dst = reinterpret_cast<uint8_t*>(act_rot_void) + static_cast<uint64_t>(pos) * I_full + r0;
                    *reinterpret_cast<uint32_t*>(dst + 4u * lane) = f32x4_to_e4m3x4(
                        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                    if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
                } else {
                    const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
                    const float inv_s = 1.0f / s_bc;
                    __half* dst = reinterpret_cast<__half*>(act_rot_void) + static_cast<uint64_t>(pos) * I_full + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                    if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ep8_fused_up_bm64_fp16(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* su_up, const __half* sv_up, const __half* su_down,
    const uint16_t* lut_fp16, const uint16_t* X_bf16, const int32_t* sorted_tok_ids,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    __half* act_rot, float* act_bc_scale, uint32_t H, uint32_t I_full
) {
    ep8_fused_up_bm64_fp16_impl<false>(
        vram_W_packed, host_W_packed, sc_up, su_up, sv_up, su_down, lut_fp16,
        X_bf16, sorted_tok_ids, tasks, num_tasks, act_rot, act_bc_scale, H, I_full);
}

template <bool OUT_FP8>
__device__ __forceinline__ void ep8_fused_up_bm64_fp8_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_up,
    const __half* __restrict__ su_up,
    const __half* __restrict__ sv_up,
    const __half* __restrict__ su_down,
    const uint8_t* __restrict__ lut_e4m3,
    const uint16_t* __restrict__ X_bf16,
    const int32_t* __restrict__ sorted_tok_ids,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    void* __restrict__ act_rot_void,
    float* __restrict__ act_bc_scale,
    uint32_t H,
    uint32_t I_full
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = I_full >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = H >> 7;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start;
    const uint32_t nb = task.count;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint32_t sm_lut[2048];
    __shared__ Ep8SmBuf64F8 sm_buf;
    __shared__ float sm_asc[64];
    __shared__ int32_t sm_tok[64];

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = static_cast<uint32_t>(lut_e4m3[i]);
    if (tid < nb) sm_tok[tid] = sorted_tok_ids[start + tid];
    __syncthreads();

    const uint64_t up_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* expert_base = (slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words);
    const uint32_t* W_rb = expert_base + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* su_ptr = su_up + static_cast<uint64_t>(eid) * H;
    const __half* sc_row = sc_up + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    const uint32_t r_lo = g, r_hi = g + 8u;

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        const uint32_t c0 = bc * 128u;
        uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
        float2 su01 = __half22float2(u32_to_h2(su_u2.x));
        float2 su23 = __half22float2(u32_to_h2(su_u2.y));

        for (uint32_t m = warp; m < nb; m += 8u) {
            const uint16_t* src = X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0;
            uint2 x_u2 = __ldg(reinterpret_cast<const uint2*>(src + 4u * lane));
            float4 v = make_float4(
                bf16_lo_to_f32(x_u2.x) * su01.x,
                bf16_hi_to_f32(x_u2.x) * su01.y,
                bf16_lo_to_f32(x_u2.y) * su23.x,
                bf16_hi_to_f32(x_u2.y) * su23.y
            );
            tfq5_fwht128_contig4(v, lane);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            const float sa = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_sa = 1.0f / sa;
            *reinterpret_cast<uint32_t*>(sm_buf.a + m * 144u + 4u * lane) = f32x4_to_e4m3x4(
                make_float4(v.x * inv_sa, v.y * inv_sa, v.z * inv_sa, v.w * inv_sa));
            if (lane == 0u) sm_asc[m] = sa;
        }
        const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
        uint32_t w_cur0 = (lane < 24u) ? ld_cs_u32(tw_base + lane) : 0u;
        uint32_t w_cur1 = (lane < 24u) ? ld_cs_u32(tw_base + 8u * TW + lane) : 0u;
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        #pragma unroll
        for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
            uint32_t w_nxt0 = 0u, w_nxt1 = 0u;
            if (k32 + 1u < 4u && lane < 24u) {
                w_nxt0 = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (2u * (k32 + 1u))) * TW + lane);
                w_nxt1 = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (2u * (k32 + 1u) + 1u)) * TW + lane);
            }
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            tfq5_decode_b_e4m3_contig4(w_cur0, sm_lut, lane, b0_lo, b0_hi);
            tfq5_decode_b_e4m3_contig4(w_cur1, sm_lut, lane, b1_lo, b1_hi);
            #pragma unroll
            for (uint32_t ms = 0u; ms < 4u; ++ms) {
                if (ms * 16u < nb) {
                    tfq5_mma_e4m3_16x16x32_smem(b0[ms], sm_buf.a + ms * 16u * 144u, 144u, k32 * 32u,
                                                b0_lo, b1_lo, b0_hi, b1_hi, lane);
                }
            }
            w_cur0 = w_nxt0;
            w_cur1 = w_nxt1;
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            const float s_lo = fsc * sm_asc[ms * 16u + r_lo];
            const float s_hi = fsc * sm_asc[ms * 16u + r_hi];
            acc[ms][0] = fmaf(b0[ms][0], s_lo, acc[ms][0]); acc[ms][1] = fmaf(b0[ms][1], s_lo, acc[ms][1]);
            acc[ms][2] = fmaf(b0[ms][2], s_hi, acc[ms][2]); acc[ms][3] = fmaf(b0[ms][3], s_hi, acc[ms][3]);
            acc[ms][4] = fmaf(b0[ms][4], s_lo, acc[ms][4]); acc[ms][5] = fmaf(b0[ms][5], s_lo, acc[ms][5]);
            acc[ms][6] = fmaf(b0[ms][6], s_hi, acc[ms][6]); acc[ms][7] = fmaf(b0[ms][7], s_hi, acc[ms][7]);
        }
        __syncthreads();
    }

    const uint32_t r0 = br * 128u;
    const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_full + r0;
    const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_full + r0;
    uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_ptr  + 4u * lane));
    uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(dsu_ptr + 4u * lane));
    float2 sv01  = __half22float2(u32_to_h2(sv_u2.x));
    float2 sv23  = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
    float2 dsu23 = __half22float2(u32_to_h2(dsu_u2.y));

    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    #pragma unroll
    for (uint32_t ms = 0u; ms < 4u; ++ms) {
        const uint32_t m_base = ms * 16u;
        if (m_base < nb) {
            const uint32_t pass_rows = (nb - m_base < 16u) ? (nb - m_base) : 16u;
            if (r_lo < pass_rows) {
                float* p = sm_buf.out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (r_hi < pass_rows) {
                float* p = sm_buf.out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (uint32_t r_p = warp; r_p < pass_rows; r_p += 8u) {
                float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                float u0 = fmaxf(v.x * sv01.x, 0.0f);
                float u1 = fmaxf(v.y * sv01.y, 0.0f);
                float u2 = fmaxf(v.z * sv23.x, 0.0f);
                float u3 = fmaxf(v.w * sv23.y, 0.0f);
                float4 z = make_float4(
                    bf16_round_f32(u0 * u0) * dsu01.x,
                    bf16_round_f32(u1 * u1) * dsu01.y,
                    bf16_round_f32(u2 * u2) * dsu23.x,
                    bf16_round_f32(u3 * u3) * dsu23.y
                );
                tfq5_fwht128_contig4(z, lane);
                float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                const uint32_t pos = start + m_base + r_p;
                if constexpr (OUT_FP8) {
                    const float s_bc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_s = 1.0f / s_bc;
                    uint8_t* dst = reinterpret_cast<uint8_t*>(act_rot_void) + static_cast<uint64_t>(pos) * I_full + r0;
                    *reinterpret_cast<uint32_t*>(dst + 4u * lane) = f32x4_to_e4m3x4(
                        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                    if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
                } else {
                    const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
                    const float inv_s = 1.0f / s_bc;
                    __half* dst = reinterpret_cast<__half*>(act_rot_void) + static_cast<uint64_t>(pos) * I_full + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                    if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ep8_fused_up_bm64_fp8(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* su_up, const __half* sv_up, const __half* su_down,
    const uint8_t* lut_e4m3, const uint16_t* X_bf16, const int32_t* sorted_tok_ids,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    uint8_t* act_rot, float* act_bc_scale, uint32_t H, uint32_t I_full
) {
    ep8_fused_up_bm64_fp8_impl<true>(
        vram_W_packed, host_W_packed, sc_up, su_up, sv_up, su_down, lut_e4m3,
        X_bf16, sorted_tok_ids, tasks, num_tasks, act_rot, act_bc_scale, H, I_full);
}

extern "C" __global__ __launch_bounds__(256, 2) void ep8_fused_up_bm64_fp8_outf16(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* su_up, const __half* sv_up, const __half* su_down,
    const uint8_t* lut_e4m3, const uint16_t* X_bf16, const int32_t* sorted_tok_ids,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    __half* act_rot, float* act_bc_scale, uint32_t H, uint32_t I_full
) {
    ep8_fused_up_bm64_fp8_impl<false>(
        vram_W_packed, host_W_packed, sc_up, su_up, sv_up, su_down, lut_e4m3,
        X_bf16, sorted_tok_ids, tasks, num_tasks, act_rot, act_bc_scale, H, I_full);
}

// Engine A BM=64 Down (FP16 & FP8) -> writes local_down_out[pos, H] BF16 (compact sorted pos!)
extern "C" __global__ __launch_bounds__(256, 2) void ep8_fused_down_bm64_fp16(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_down,
    const __half* __restrict__ sv_down,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ act_rot,
    const float* __restrict__ act_bc_scale,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    uint16_t* __restrict__ local_down_out,
    uint32_t H,
    uint32_t I_full
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = H >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = I_full >> 7;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    __shared__ uint32_t sm_lut[2048];
    __shared__ Ep8SmBuf64F16 sm_buf;
    __shared__ float sm_sc[64];

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = static_cast<uint32_t>(lut_fp16[i]);
    __syncthreads();

    const uint64_t up_words = static_cast<uint64_t>(n_bc) * n_br * BLK_WORDS;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words))
        + up_words + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    const uint32_t total_u4 = nb * 16u;
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if (tid < 64u) {
            sm_sc[tid] = (tid < nb)
                ? __ldg(&act_bc_scale[static_cast<uint64_t>(start + tid) * n_bc + bc])
                : 1.0f;
        }
        for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
            uint32_t rl = idx >> 4, cl = (idx & 15u) << 3;
            uint4 xv = *reinterpret_cast<const uint4*>(
                act_rot + static_cast<uint64_t>(start + rl) * I_full + bc * 128u + cl);
            *reinterpret_cast<uint4*>(sm_buf.a + rl * 136u + cl) = xv;
        }
        const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
        uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_base + lane) : 0u;
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            uint32_t w_next = 0u;
            if (tc8 + 1u < 8u && lane < 24u) {
                w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
            }
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            #pragma unroll
            for (uint32_t ms = 0u; ms < 4u; ++ms) {
                if (ms * 16u < nb) {
                    tfq5_mma_f16_16x16x16_smem(b0[ms], sm_buf.a + ms * 16u * 136u, 136u, tc8 * 16u,
                                               b0_lo, b1_lo, b0_hi, b1_hi, lane);
                }
            }
            w_cur = w_next;
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            const float s_lo = fsc * sm_sc[ms * 16u + r_lo];
            const float s_hi = fsc * sm_sc[ms * 16u + r_hi];
            acc[ms][0] = fmaf(b0[ms][0], s_lo, acc[ms][0]); acc[ms][1] = fmaf(b0[ms][1], s_lo, acc[ms][1]);
            acc[ms][2] = fmaf(b0[ms][2], s_hi, acc[ms][2]); acc[ms][3] = fmaf(b0[ms][3], s_hi, acc[ms][3]);
            acc[ms][4] = fmaf(b0[ms][4], s_lo, acc[ms][4]); acc[ms][5] = fmaf(b0[ms][5], s_lo, acc[ms][5]);
            acc[ms][6] = fmaf(b0[ms][6], s_hi, acc[ms][6]); acc[ms][7] = fmaf(b0[ms][7], s_hi, acc[ms][7]);
        }
        __syncthreads();
    }

    const uint32_t r0 = br * 128u;
    const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
    uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
    float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));

    #pragma unroll
    for (uint32_t ms = 0u; ms < 4u; ++ms) {
        const uint32_t m_base = ms * 16u;
        if (m_base < nb) {
            const uint32_t pass_rows = (nb - m_base < 16u) ? (nb - m_base) : 16u;
            if (r_lo < pass_rows) {
                float* p = sm_buf.out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (r_hi < pass_rows) {
                float* p = sm_buf.out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (uint32_t r_p = warp; r_p < pass_rows; r_p += 8u) {
                float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                const uint64_t pos = static_cast<uint64_t>(start + m_base + r_p);
                uint16_t* dst = local_down_out + pos * H + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ep8_fused_down_bm64_fp8(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_down,
    const __half* __restrict__ sv_down,
    const uint8_t* __restrict__ lut_e4m3,
    const uint8_t* __restrict__ act_rot,
    const float* __restrict__ act_bc_scale,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    uint16_t* __restrict__ local_down_out,
    uint32_t H,
    uint32_t I_full
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = H >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = I_full >> 7;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;

    __shared__ uint32_t sm_lut[2048];
    __shared__ Ep8SmBuf64F8 sm_buf;
    __shared__ float sm_sc[64];

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = static_cast<uint32_t>(lut_e4m3[i]);
    __syncthreads();

    const uint64_t up_words = static_cast<uint64_t>(n_bc) * n_br * BLK_WORDS;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words))
        + up_words + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;

    const uint32_t total_u4 = nb * 8u; // 128 bytes/row = 8 uint4s
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if (tid < 64u) {
            sm_sc[tid] = (tid < nb)
                ? __ldg(&act_bc_scale[static_cast<uint64_t>(start + tid) * n_bc + bc])
                : 1.0f;
        }
        for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
            uint32_t rl = idx >> 3, cl = (idx & 7u) << 4;
            uint4 xv = *reinterpret_cast<const uint4*>(
                act_rot + static_cast<uint64_t>(start + rl) * I_full + bc * 128u + cl);
            *reinterpret_cast<uint4*>(sm_buf.a + rl * 144u + cl) = xv;
        }
        const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
        uint32_t w_cur0 = (lane < 24u) ? ld_cs_u32(tw_base + lane) : 0u;
        uint32_t w_cur1 = (lane < 24u) ? ld_cs_u32(tw_base + 8u * TW + lane) : 0u;
        __syncthreads();

        float b0[4][8];
        #pragma unroll
        for (int ms = 0; ms < 4; ++ms)
            #pragma unroll
            for (int i = 0; i < 8; ++i) b0[ms][i] = 0.0f;

        #pragma unroll
        for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
            uint32_t w_nxt0 = 0u, w_nxt1 = 0u;
            if (k32 + 1u < 4u && lane < 24u) {
                w_nxt0 = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (2u * (k32 + 1u))) * TW + lane);
                w_nxt1 = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (2u * (k32 + 1u) + 1u)) * TW + lane);
            }
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            tfq5_decode_b_e4m3_contig4(w_cur0, sm_lut, lane, b0_lo, b0_hi);
            tfq5_decode_b_e4m3_contig4(w_cur1, sm_lut, lane, b1_lo, b1_hi);
            #pragma unroll
            for (uint32_t ms = 0u; ms < 4u; ++ms) {
                if (ms * 16u < nb) {
                    tfq5_mma_e4m3_16x16x32_smem(b0[ms], sm_buf.a + ms * 16u * 144u, 144u, k32 * 32u,
                                                b0_lo, b1_lo, b0_hi, b1_hi, lane);
                }
            }
            w_cur0 = w_nxt0;
            w_cur1 = w_nxt1;
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (uint32_t ms = 0u; ms < 4u; ++ms) {
            const float s_lo = fsc * sm_sc[ms * 16u + r_lo];
            const float s_hi = fsc * sm_sc[ms * 16u + r_hi];
            acc[ms][0] = fmaf(b0[ms][0], s_lo, acc[ms][0]); acc[ms][1] = fmaf(b0[ms][1], s_lo, acc[ms][1]);
            acc[ms][2] = fmaf(b0[ms][2], s_hi, acc[ms][2]); acc[ms][3] = fmaf(b0[ms][3], s_hi, acc[ms][3]);
            acc[ms][4] = fmaf(b0[ms][4], s_lo, acc[ms][4]); acc[ms][5] = fmaf(b0[ms][5], s_lo, acc[ms][5]);
            acc[ms][6] = fmaf(b0[ms][6], s_hi, acc[ms][6]); acc[ms][7] = fmaf(b0[ms][7], s_hi, acc[ms][7]);
        }
        __syncthreads();
    }

    const uint32_t r0 = br * 128u;
    const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
    uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
    float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));

    #pragma unroll
    for (uint32_t ms = 0u; ms < 4u; ++ms) {
        const uint32_t m_base = ms * 16u;
        if (m_base < nb) {
            const uint32_t pass_rows = (nb - m_base < 16u) ? (nb - m_base) : 16u;
            if (r_lo < pass_rows) {
                float* p = sm_buf.out + r_lo * 128u;
                p[c_lo + 0u] = acc[ms][0]; p[c_lo + 1u] = acc[ms][1];
                p[c_hi + 0u] = acc[ms][4]; p[c_hi + 1u] = acc[ms][5];
            }
            if (r_hi < pass_rows) {
                float* p = sm_buf.out + r_hi * 128u;
                p[c_lo + 0u] = acc[ms][2]; p[c_lo + 1u] = acc[ms][3];
                p[c_hi + 0u] = acc[ms][6]; p[c_hi + 1u] = acc[ms][7];
            }
            __syncthreads();
            for (uint32_t r_p = warp; r_p < pass_rows; r_p += 8u) {
                float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                const uint64_t pos = static_cast<uint64_t>(start + m_base + r_p);
                uint16_t* dst = local_down_out + pos * H + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Section 1B: Engine A — Fused Single-Launch BM=128 Grouped TFQ5 (4x4 = 16 warps, 512 th)
//   - All 16 warps collaboratively decode 64 TFQ5 16x16 tiles (ONLY 4 tiles/warp!)
//     into XOR-swizzled SMEM (0 bank conflicts!), then run 4x4 warp-tiled
//     ldmatrix.x4 + Tensor Core MMAs (32x32 per warp -> 32 acc + 32 b0 = 64 floats!).
//   - All static SMEM <= 46 KiB (0 dynamic SMEM needed, 0 spills, 0 stack!).
// ============================================================================
union Ep8SmBuf128F16 {
    __half a[128 * 128]; // 32 KiB (16 x 16B chunks/row, XOR swizzled c ^ (r & 7))
    float  out[64 * 128]; // 32 KiB (holds 64 rows at once in epilogue!)
};

union Ep8SmBuf128F8 {
    struct {
        uint8_t a[128 * 128]; // 16 KiB (8 x 16B chunks/row, XOR swizzled c ^ (r & 7))
        uint8_t b[128 * 128]; // 16 KiB (8 x 16B chunks/row, XOR swizzled c ^ (r & 7))
    } ab;
    float out[64 * 128];      // 32 KiB (holds 64 rows at once in epilogue!)
};

// Engine A BM=128 FP16 Up (4x4 warps = 512 threads, static SMEM = 44.5 KiB!)
extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_up_bm128_fp16(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_up,
    const __half* __restrict__ su_up,
    const __half* __restrict__ sv_up,
    const __half* __restrict__ su_down,
    const uint16_t* __restrict__ lut_fp16,
    const uint16_t* __restrict__ X_bf16,
    const int32_t* __restrict__ sorted_tok_ids,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    __half* __restrict__ act_rot,
    float* __restrict__ act_bc_scale,
    uint32_t H,
    uint32_t I_full
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = I_full >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = H >> 7;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 2, wn = warp & 3u; // 4x4 warp tile: each owns 32M x 32N
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint16_t sm_lut[2048];     // 4 KiB
    __shared__ Ep8SmBuf128F16 sm_buf;     // 32 KiB
    __shared__ __half sm_b[128 * 32];     // 8 KiB (K_STEP=32, 4 x 16B chunks/row, swiz c^((r>>1)&3))
    __shared__ int32_t sm_tok[128];       // 0.5 KiB

    for (uint32_t i = tid; i < 2048u; i += 512u) sm_lut[i] = lut_fp16[i];
    if (tid < nb) sm_tok[tid] = sorted_tok_ids[start + tid];
    __syncthreads();

    const uint64_t up_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words))
        + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* su_ptr = su_up + static_cast<uint64_t>(eid) * H;
    const __half* sc_row = sc_up + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

    float acc[2][2][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[mi][ni][k] = 0.0f;

    const uint32_t sm_a_base = smem_u32addr(sm_buf.a);
    const uint32_t sm_b_base = smem_u32addr(sm_b);
    const uint32_t dec_tr8 = warp & 7u;
    const uint32_t dec_tc_loc = warp >> 3; // 0 or 1

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        const uint32_t c0 = bc * 128u;
        uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
        float2 su01 = __half22float2(u32_to_h2(su_u2.x));
        float2 su23 = __half22float2(u32_to_h2(su_u2.y));

        // 16 warps compute FWHT128 for up to 128 rows (8 rows/warp), storing XOR-swizzled into sm_buf.a
        for (uint32_t m = warp; m < nb; m += 16u) {
            const uint16_t* src = X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0;
            uint2 x_u2 = __ldg(reinterpret_cast<const uint2*>(src + 4u * lane));
            float4 v = make_float4(
                bf16_lo_to_f32(x_u2.x) * su01.x,
                bf16_hi_to_f32(x_u2.x) * su01.y,
                bf16_lo_to_f32(x_u2.y) * su23.x,
                bf16_hi_to_f32(x_u2.y) * su23.y
            );
            tfq5_fwht128_contig4(v, lane);
            uint2 h2x2 = f32x4_to_h2x2_sat(v);
            uint32_t chunk = lane >> 1;          // 0..15 (16B chunks = 8 halfs)
            uint32_t c_swiz = chunk ^ (m & 7u);
            uint32_t sub = lane & 1u;            // 0 or 1 (which 4-half uint2 in 8-half chunk)
            *reinterpret_cast<uint2*>(sm_buf.a + m * 128u + c_swiz * 8u + sub * 4u) = h2x2;
        }

        const uint32_t* W_blk = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS;
        float b0[2][2][8];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) b0[mi][ni][k] = 0.0f;

        // 4 K_STEP=32 phases: 16 warps decode 16 tiles (1 tile/warp!) -> sm_b -> 16 MMAs/warp!
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t tc8 = ks * 2u + dec_tc_loc;
            const uint32_t* tw = W_blk + static_cast<uint64_t>(tc8 * 8u + dec_tr8) * TW;
            uint32_t w_tile = (lane < 24u) ? ld_cs_u32(tw + lane) : 0u;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_fp16_reg6(w_tile, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            const uint32_t r_lo = dec_tr8 * 16u + g;
            const uint32_t r_hi = r_lo + 8u;
            const uint32_t c0_sw = (dec_tc_loc * 2u + 0u) ^ ((r_lo >> 1) & 3u);
            const uint32_t c1_sw = (dec_tc_loc * 2u + 1u) ^ ((r_lo >> 1) & 3u);
            const uint32_t c0_hi = (dec_tc_loc * 2u + 0u) ^ ((r_hi >> 1) & 3u);
            const uint32_t c1_hi = (dec_tc_loc * 2u + 1u) ^ ((r_hi >> 1) & 3u);
            *reinterpret_cast<uint32_t*>(sm_b + r_lo * 32u + c0_sw * 8u + t * 2u) = b0_lo;
            *reinterpret_cast<uint32_t*>(sm_b + r_lo * 32u + c1_sw * 8u + t * 2u) = b1_lo;
            *reinterpret_cast<uint32_t*>(sm_b + r_hi * 32u + c0_hi * 8u + t * 2u) = b0_hi;
            *reinterpret_cast<uint32_t*>(sm_b + r_hi * 32u + c1_hi * 8u + t * 2u) = b1_hi;
            __syncthreads();

            #pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                uint32_t a_reg[2][4];
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    uint32_t row = wm * 32u + mi * 16u + (lane & 15u);
                    uint32_t chunk = (ks * 4u + k16 * 2u + (lane >> 4)) ^ (row & 7u);
                    ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                sm_a_base + (row * 128u + chunk * 8u) * 2u);
                }
                #pragma unroll
                for (uint32_t ni = 0u; ni < 2u; ++ni) {
                    uint32_t n_row = wn * 32u + ni * 16u + ((lane >> 4) * 8u + (lane & 7u));
                    uint32_t b_chunk = (k16 * 2u + ((lane >> 3) & 1u)) ^ ((n_row >> 1) & 3u);
                    uint32_t br0, br1, br2, br3;
                    ldmatrix_x4(br0, br1, br2, br3, sm_b_base + (n_row * 32u + b_chunk * 8u) * 2u);
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 2u; ++mi) {
                        mma_m16n8k16_f16(b0[mi][ni][0], b0[mi][ni][1], b0[mi][ni][2], b0[mi][ni][3],
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br0, br1);
                        mma_m16n8k16_f16(b0[mi][ni][4], b0[mi][ni][5], b0[mi][ni][6], b0[mi][ni][7],
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br2, br3);
                    }
                }
            }
            __syncthreads();
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[mi][ni][k] = fmaf(b0[mi][ni][k], fsc, acc[mi][ni][k]);
    }

    // Epilogue in 2 halves of 64 rows (uses sm_buf.out[64 * 128] = 32 KiB)
    const uint32_t r0 = br * 128u;
    const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_full + r0;
    const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_full + r0;
    uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_ptr  + 4u * lane));
    uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(dsu_ptr + 4u * lane));
    float2 sv01  = __half22float2(u32_to_h2(sv_u2.x));
    float2 sv23  = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
    float2 dsu23 = __half22float2(u32_to_h2(dsu_u2.y));

    #pragma unroll
    for (uint32_t half_m = 0u; half_m < 2u; ++half_m) {
        const uint32_t m_off = half_m * 64u;
        if (m_off < nb) {
            const uint32_t pass_rows = (nb - m_off < 64u) ? (nb - m_off) : 64u;
            if ((wm >> 1) == half_m) {
                const uint32_t local_wm = wm & 1u;
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    const uint32_t r_lo = local_wm * 32u + mi * 16u + g;
                    const uint32_t r_hi = r_lo + 8u;
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                        const uint32_t c_hi = c_lo + 8u;
                        if (r_lo < pass_rows) {
                            float* p = sm_buf.out + r_lo * 128u;
                            p[c_lo + 0u] = acc[mi][ni][0]; p[c_lo + 1u] = acc[mi][ni][1];
                            p[c_hi + 0u] = acc[mi][ni][4]; p[c_hi + 1u] = acc[mi][ni][5];
                        }
                        if (r_hi < pass_rows) {
                            float* p = sm_buf.out + r_hi * 128u;
                            p[c_lo + 0u] = acc[mi][ni][2]; p[c_lo + 1u] = acc[mi][ni][3];
                            p[c_hi + 0u] = acc[mi][ni][6]; p[c_hi + 1u] = acc[mi][ni][7];
                        }
                    }
                }
            }
            __syncthreads();
            for (uint32_t r_p = warp; r_p < pass_rows; r_p += 16u) {
                float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                float u0 = fmaxf(v.x * sv01.x, 0.0f);
                float u1 = fmaxf(v.y * sv01.y, 0.0f);
                float u2 = fmaxf(v.z * sv23.x, 0.0f);
                float u3 = fmaxf(v.w * sv23.y, 0.0f);
                float4 z = make_float4(
                    bf16_round_f32(u0 * u0) * dsu01.x,
                    bf16_round_f32(u1 * u1) * dsu01.y,
                    bf16_round_f32(u2 * u2) * dsu23.x,
                    bf16_round_f32(u3 * u3) * dsu23.y
                );
                tfq5_fwht128_contig4(z, lane);
                float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
                const float inv_s = 1.0f / s_bc;
                const uint32_t pos = start + m_off + r_p;
                __half* dst = act_rot + static_cast<uint64_t>(pos) * I_full + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                    make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
            }
            __syncthreads();
        }
    }
}

// Engine A BM=128 FP16 Down (4x4 warps = 512 threads, static SMEM = 44.5 KiB!)
extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_down_bm128_fp16(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_down,
    const __half* __restrict__ sv_down,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ act_rot,
    const float* __restrict__ act_bc_scale,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    uint16_t* __restrict__ local_down_out,
    uint32_t H,
    uint32_t I_full
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = H >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = I_full >> 7;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 2, wn = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint16_t sm_lut[2048];
    __shared__ Ep8SmBuf128F16 sm_buf;
    __shared__ __half sm_b[128 * 32];
    __shared__ float sm_sc[128];

    for (uint32_t i = tid; i < 2048u; i += 512u) sm_lut[i] = lut_fp16[i];
    __syncthreads();

    const uint64_t up_words = static_cast<uint64_t>(n_bc) * n_br * BLK_WORDS;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words))
        + up_words + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

    float acc[2][2][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[mi][ni][k] = 0.0f;

    const uint32_t sm_a_base = smem_u32addr(sm_buf.a);
    const uint32_t sm_b_base = smem_u32addr(sm_b);
    const uint32_t dec_tr8 = warp & 7u;
    const uint32_t dec_tc_loc = warp >> 3;
    const uint32_t total_u4 = nb * 16u;

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if (tid < 128u) {
            sm_sc[tid] = (tid < nb)
                ? __ldg(&act_bc_scale[static_cast<uint64_t>(start + tid) * n_bc + bc])
                : 1.0f;
        }
        for (uint32_t idx = tid; idx < total_u4; idx += 512u) {
            uint32_t rl = idx >> 4, chunk = idx & 15u;
            uint4 xv = *reinterpret_cast<const uint4*>(
                act_rot + static_cast<uint64_t>(start + rl) * I_full + bc * 128u + chunk * 8u);
            uint32_t c_swiz = chunk ^ (rl & 7u);
            *reinterpret_cast<uint4*>(sm_buf.a + rl * 128u + c_swiz * 8u) = xv;
        }

        const uint32_t* W_blk = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS;
        float b0[2][2][8];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) b0[mi][ni][k] = 0.0f;

        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t tc8 = ks * 2u + dec_tc_loc;
            const uint32_t* tw = W_blk + static_cast<uint64_t>(tc8 * 8u + dec_tr8) * TW;
            uint32_t w_tile = (lane < 24u) ? ld_cs_u32(tw + lane) : 0u;
            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
            tfq5_decode_b_fp16_reg6(w_tile, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
            const uint32_t r_lo = dec_tr8 * 16u + g;
            const uint32_t r_hi = r_lo + 8u;
            const uint32_t c0_sw = (dec_tc_loc * 2u + 0u) ^ ((r_lo >> 1) & 3u);
            const uint32_t c1_sw = (dec_tc_loc * 2u + 1u) ^ ((r_lo >> 1) & 3u);
            const uint32_t c0_hi = (dec_tc_loc * 2u + 0u) ^ ((r_hi >> 1) & 3u);
            const uint32_t c1_hi = (dec_tc_loc * 2u + 1u) ^ ((r_hi >> 1) & 3u);
            *reinterpret_cast<uint32_t*>(sm_b + r_lo * 32u + c0_sw * 8u + t * 2u) = b0_lo;
            *reinterpret_cast<uint32_t*>(sm_b + r_lo * 32u + c1_sw * 8u + t * 2u) = b1_lo;
            *reinterpret_cast<uint32_t*>(sm_b + r_hi * 32u + c0_hi * 8u + t * 2u) = b0_hi;
            *reinterpret_cast<uint32_t*>(sm_b + r_hi * 32u + c1_hi * 8u + t * 2u) = b1_hi;
            __syncthreads();

            #pragma unroll
            for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                uint32_t a_reg[2][4];
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    uint32_t row = wm * 32u + mi * 16u + (lane & 15u);
                    uint32_t chunk = (ks * 4u + k16 * 2u + (lane >> 4)) ^ (row & 7u);
                    ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                sm_a_base + (row * 128u + chunk * 8u) * 2u);
                }
                #pragma unroll
                for (uint32_t ni = 0u; ni < 2u; ++ni) {
                    uint32_t n_row = wn * 32u + ni * 16u + ((lane >> 4) * 8u + (lane & 7u));
                    uint32_t b_chunk = (k16 * 2u + ((lane >> 3) & 1u)) ^ ((n_row >> 1) & 3u);
                    uint32_t br0, br1, br2, br3;
                    ldmatrix_x4(br0, br1, br2, br3, sm_b_base + (n_row * 32u + b_chunk * 8u) * 2u);
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 2u; ++mi) {
                        mma_m16n8k16_f16(b0[mi][ni][0], b0[mi][ni][1], b0[mi][ni][2], b0[mi][ni][3],
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br0, br1);
                        mma_m16n8k16_f16(b0[mi][ni][4], b0[mi][ni][5], b0[mi][ni][6], b0[mi][ni][7],
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br2, br3);
                    }
                }
            }
            __syncthreads();
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const float s_lo = fsc * sm_sc[wm * 32u + mi * 16u + g];
            const float s_hi = fsc * sm_sc[wm * 32u + mi * 16u + g + 8u];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                acc[mi][ni][0] = fmaf(b0[mi][ni][0], s_lo, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(b0[mi][ni][1], s_lo, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(b0[mi][ni][2], s_hi, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(b0[mi][ni][3], s_hi, acc[mi][ni][3]);
                acc[mi][ni][4] = fmaf(b0[mi][ni][4], s_lo, acc[mi][ni][4]);
                acc[mi][ni][5] = fmaf(b0[mi][ni][5], s_lo, acc[mi][ni][5]);
                acc[mi][ni][6] = fmaf(b0[mi][ni][6], s_hi, acc[mi][ni][6]);
                acc[mi][ni][7] = fmaf(b0[mi][ni][7], s_hi, acc[mi][ni][7]);
            }
        }
    }

    const uint32_t r0 = br * 128u;
    const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
    uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
    float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));

    #pragma unroll
    for (uint32_t half_m = 0u; half_m < 2u; ++half_m) {
        const uint32_t m_off = half_m * 64u;
        if (m_off < nb) {
            const uint32_t pass_rows = (nb - m_off < 64u) ? (nb - m_off) : 64u;
            if ((wm >> 1) == half_m) {
                const uint32_t local_wm = wm & 1u;
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    const uint32_t r_lo = local_wm * 32u + mi * 16u + g;
                    const uint32_t r_hi = r_lo + 8u;
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                        const uint32_t c_hi = c_lo + 8u;
                        if (r_lo < pass_rows) {
                            float* p = sm_buf.out + r_lo * 128u;
                            p[c_lo + 0u] = acc[mi][ni][0]; p[c_lo + 1u] = acc[mi][ni][1];
                            p[c_hi + 0u] = acc[mi][ni][4]; p[c_hi + 1u] = acc[mi][ni][5];
                        }
                        if (r_hi < pass_rows) {
                            float* p = sm_buf.out + r_hi * 128u;
                            p[c_lo + 0u] = acc[mi][ni][2]; p[c_lo + 1u] = acc[mi][ni][3];
                            p[c_hi + 0u] = acc[mi][ni][6]; p[c_hi + 1u] = acc[mi][ni][7];
                        }
                    }
                }
            }
            __syncthreads();
            for (uint32_t r_p = warp; r_p < pass_rows; r_p += 16u) {
                float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                const uint64_t pos = static_cast<uint64_t>(start + m_off + r_p);
                uint16_t* dst = local_down_out + pos * H + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            }
            __syncthreads();
        }
    }
}

// Engine A BM=128 FP8 E4M3 Up (4x4 warps = 512 threads, FULL K=128 sm_b, ONLY 2 barriers/bc, 41 KiB static SMEM!)
template <bool OUT_FP8>
__device__ __forceinline__ void ep8_fused_up_bm128_fp8_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_up,
    const __half* __restrict__ su_up,
    const __half* __restrict__ sv_up,
    const __half* __restrict__ su_down,
    const uint8_t* __restrict__ lut_e4m3,
    const uint16_t* __restrict__ X_bf16,
    const int32_t* __restrict__ sorted_tok_ids,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    void* __restrict__ act_rot_void,
    float* __restrict__ act_bc_scale,
    uint32_t H,
    uint32_t I_full
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = I_full >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = H >> 7;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 2, wn = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint32_t sm_lut[2048];     // 8 KiB bank-free!
    __shared__ Ep8SmBuf128F8 sm_buf;      // 32 KiB (a=16KiB + b=16KiB, unioned with out[64*128])
    __shared__ float sm_asc[128];         // 0.5 KiB
    __shared__ int32_t sm_tok[128];       // 0.5 KiB

    for (uint32_t i = tid; i < 2048u; i += 512u) sm_lut[i] = static_cast<uint32_t>(lut_e4m3[i]);
    if (tid < nb) sm_tok[tid] = sorted_tok_ids[start + tid];
    __syncthreads();

    const uint64_t up_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words))
        + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* su_ptr = su_up + static_cast<uint64_t>(eid) * H;
    const __half* sc_row = sc_up + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

    float acc[2][2][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[mi][ni][k] = 0.0f;

    const uint32_t sm_a_base = smem_u32addr(sm_buf.ab.a);
    const uint32_t sm_b_base = smem_u32addr(sm_buf.ab.b);
    const uint32_t dec_tr8 = warp & 7u;
    const uint32_t dec_tc_half = warp >> 3; // 0 (tc8=0..3) or 1 (tc8=4..7)

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        const uint32_t c0 = bc * 128u;
        uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
        float2 su01 = __half22float2(u32_to_h2(su_u2.x));
        float2 su23 = __half22float2(u32_to_h2(su_u2.y));

        // 1) FWHT128 + per-128 E4M3 quant -> XOR-swizzled sm_buf.ab.a
        for (uint32_t m = warp; m < nb; m += 16u) {
            const uint16_t* src = X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0;
            uint2 x_u2 = __ldg(reinterpret_cast<const uint2*>(src + 4u * lane));
            float4 v = make_float4(
                bf16_lo_to_f32(x_u2.x) * su01.x,
                bf16_hi_to_f32(x_u2.x) * su01.y,
                bf16_lo_to_f32(x_u2.y) * su23.x,
                bf16_hi_to_f32(x_u2.y) * su23.y
            );
            tfq5_fwht128_contig4(v, lane);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            const float sa = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_sa = 1.0f / sa;
            uint32_t q4 = f32x4_to_e4m3x4(make_float4(v.x * inv_sa, v.y * inv_sa, v.z * inv_sa, v.w * inv_sa));
            uint32_t chunk = (lane >> 2) ^ (m & 7u);
            *reinterpret_cast<uint32_t*>(sm_buf.ab.a + m * 128u + chunk * 16u + (lane & 3u) * 4u) = q4;
            if (lane == 0u) sm_asc[m] = sa;
        }
        // 2) Simultaneously decode all 64 tiles (4 tiles/warp!) -> XOR-swizzled sm_buf.ab.b!
        const uint32_t* W_blk = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS;
        const uint32_t tc0 = dec_tc_half * 4u;
        uint32_t w_cur = (lane < 24u) ? ld_cs_u32(W_blk + static_cast<uint64_t>(tc0 * 8u + dec_tr8) * TW + lane) : 0u;
        #pragma unroll
        for (uint32_t dt = 0u; dt < 4u; ++dt) {
            const uint32_t tc8 = tc0 + dt;
            uint32_t w_nxt = (dt + 1u < 4u && lane < 24u)
                ? ld_cs_u32(W_blk + static_cast<uint64_t>((tc8 + 1u) * 8u + dec_tr8) * TW + lane) : 0u;
            uint32_t b_lo, b_hi;
            tfq5_decode_b_e4m3_contig4(w_cur, sm_lut, lane, b_lo, b_hi);
            const uint32_t r_lo = dec_tr8 * 16u + g;
            const uint32_t r_hi = r_lo + 8u;
            const uint32_t c_lo = tc8 ^ (r_lo & 7u);
            const uint32_t c_hi = tc8 ^ (r_hi & 7u);
            *reinterpret_cast<uint32_t*>(sm_buf.ab.b + r_lo * 128u + c_lo * 16u + t * 4u) = b_lo;
            *reinterpret_cast<uint32_t*>(sm_buf.ab.b + r_hi * 128u + c_hi * 16u + t * 4u) = b_hi;
            w_cur = w_nxt;
        }
        __syncthreads();

        // 3) 32 FP8 m16n8k32 MMAs per warp!
        float b0[2][2][8];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) b0[mi][ni][k] = 0.0f;

        #pragma unroll
        for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                uint32_t row = wm * 32u + mi * 16u + (lane & 15u);
                uint32_t chunk = (k32 * 2u + (lane >> 4)) ^ (row & 7u);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                            sm_a_base + row * 128u + chunk * 16u);
            }
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                uint32_t n_row = wn * 32u + ni * 16u + ((lane >> 4) * 8u + (lane & 7u));
                uint32_t b_chunk = (k32 * 2u + ((lane >> 3) & 1u)) ^ (n_row & 7u);
                uint32_t br0, br1, br2, br3;
                ldmatrix_x4(br0, br1, br2, br3, sm_b_base + n_row * 128u + b_chunk * 16u);
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    mma_m16n8k32_e4m3(b0[mi][ni][0], b0[mi][ni][1], b0[mi][ni][2], b0[mi][ni][3],
                                      a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br0, br1);
                    mma_m16n8k32_e4m3(b0[mi][ni][4], b0[mi][ni][5], b0[mi][ni][6], b0[mi][ni][7],
                                      a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br2, br3);
                }
            }
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const float s_lo = fsc * sm_asc[wm * 32u + mi * 16u + g];
            const float s_hi = fsc * sm_asc[wm * 32u + mi * 16u + g + 8u];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                acc[mi][ni][0] = fmaf(b0[mi][ni][0], s_lo, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(b0[mi][ni][1], s_lo, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(b0[mi][ni][2], s_hi, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(b0[mi][ni][3], s_hi, acc[mi][ni][3]);
                acc[mi][ni][4] = fmaf(b0[mi][ni][4], s_lo, acc[mi][ni][4]);
                acc[mi][ni][5] = fmaf(b0[mi][ni][5], s_lo, acc[mi][ni][5]);
                acc[mi][ni][6] = fmaf(b0[mi][ni][6], s_hi, acc[mi][ni][6]);
                acc[mi][ni][7] = fmaf(b0[mi][ni][7], s_hi, acc[mi][ni][7]);
            }
        }
        __syncthreads();
    }

    const uint32_t r0 = br * 128u;
    const __half* sv_ptr  = sv_up   + static_cast<uint64_t>(eid) * I_full + r0;
    const __half* dsu_ptr = su_down + static_cast<uint64_t>(eid) * I_full + r0;
    uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_ptr  + 4u * lane));
    uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(dsu_ptr + 4u * lane));
    float2 sv01  = __half22float2(u32_to_h2(sv_u2.x));
    float2 sv23  = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
    float2 dsu23 = __half22float2(u32_to_h2(dsu_u2.y));

    #pragma unroll
    for (uint32_t half_m = 0u; half_m < 2u; ++half_m) {
        const uint32_t m_off = half_m * 64u;
        if (m_off < nb) {
            const uint32_t pass_rows = (nb - m_off < 64u) ? (nb - m_off) : 64u;
            if ((wm >> 1) == half_m) {
                const uint32_t local_wm = wm & 1u;
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    const uint32_t r_lo = local_wm * 32u + mi * 16u + g;
                    const uint32_t r_hi = r_lo + 8u;
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                        const uint32_t c_hi = c_lo + 8u;
                        if (r_lo < pass_rows) {
                            float* p = sm_buf.out + r_lo * 128u;
                            p[c_lo + 0u] = acc[mi][ni][0]; p[c_lo + 1u] = acc[mi][ni][1];
                            p[c_hi + 0u] = acc[mi][ni][4]; p[c_hi + 1u] = acc[mi][ni][5];
                        }
                        if (r_hi < pass_rows) {
                            float* p = sm_buf.out + r_hi * 128u;
                            p[c_lo + 0u] = acc[mi][ni][2]; p[c_lo + 1u] = acc[mi][ni][3];
                            p[c_hi + 0u] = acc[mi][ni][6]; p[c_hi + 1u] = acc[mi][ni][7];
                        }
                    }
                }
            }
            __syncthreads();
            for (uint32_t r_p = warp; r_p < pass_rows; r_p += 16u) {
                float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                float u0 = fmaxf(v.x * sv01.x, 0.0f);
                float u1 = fmaxf(v.y * sv01.y, 0.0f);
                float u2 = fmaxf(v.z * sv23.x, 0.0f);
                float u3 = fmaxf(v.w * sv23.y, 0.0f);
                float4 z = make_float4(
                    bf16_round_f32(u0 * u0) * dsu01.x,
                    bf16_round_f32(u1 * u1) * dsu01.y,
                    bf16_round_f32(u2 * u2) * dsu23.x,
                    bf16_round_f32(u3 * u3) * dsu23.y
                );
                tfq5_fwht128_contig4(z, lane);
                float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                const uint32_t pos = start + m_off + r_p;
                if constexpr (OUT_FP8) {
                    const float s_bc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_s = 1.0f / s_bc;
                    uint8_t* dst = reinterpret_cast<uint8_t*>(act_rot_void) + static_cast<uint64_t>(pos) * I_full + r0;
                    *reinterpret_cast<uint32_t*>(dst + 4u * lane) = f32x4_to_e4m3x4(
                        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                    if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
                } else {
                    const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
                    const float inv_s = 1.0f / s_bc;
                    __half* dst = reinterpret_cast<__half*>(act_rot_void) + static_cast<uint64_t>(pos) * I_full + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                    if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_up_bm128_fp8(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* su_up, const __half* sv_up, const __half* su_down,
    const uint8_t* lut_e4m3, const uint16_t* X_bf16, const int32_t* sorted_tok_ids,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    uint8_t* act_rot, float* act_bc_scale, uint32_t H, uint32_t I_full
) {
    ep8_fused_up_bm128_fp8_impl<true>(
        vram_W_packed, host_W_packed, sc_up, su_up, sv_up, su_down, lut_e4m3,
        X_bf16, sorted_tok_ids, tasks, num_tasks, act_rot, act_bc_scale, H, I_full);
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_up_bm128_fp8_outf16(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* su_up, const __half* sv_up, const __half* su_down,
    const uint8_t* lut_e4m3, const uint16_t* X_bf16, const int32_t* sorted_tok_ids,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    __half* act_rot, float* act_bc_scale, uint32_t H, uint32_t I_full
) {
    ep8_fused_up_bm128_fp8_impl<false>(
        vram_W_packed, host_W_packed, sc_up, su_up, sv_up, su_down, lut_e4m3,
        X_bf16, sorted_tok_ids, tasks, num_tasks, act_rot, act_bc_scale, H, I_full);
}

// Engine A BM=128 FP8 Down (4x4 warps = 512 threads, 41 KiB static SMEM!)
extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_down_bm128_fp8(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_down,
    const __half* __restrict__ sv_down,
    const uint8_t* __restrict__ lut_e4m3,
    const uint8_t* __restrict__ act_rot,
    const float* __restrict__ act_bc_scale,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    uint16_t* __restrict__ local_down_out,
    uint32_t H,
    uint32_t I_full
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = H >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = I_full >> 7;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 2, wn = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint32_t sm_lut[2048];
    __shared__ Ep8SmBuf128F8 sm_buf;
    __shared__ float sm_sc[128];

    for (uint32_t i = tid; i < 2048u; i += 512u) sm_lut[i] = static_cast<uint32_t>(lut_e4m3[i]);
    __syncthreads();

    const uint64_t up_words = static_cast<uint64_t>(n_bc) * n_br * BLK_WORDS;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words))
        + up_words + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;

    float acc[2][2][8];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[mi][ni][k] = 0.0f;

    const uint32_t sm_a_base = smem_u32addr(sm_buf.ab.a);
    const uint32_t sm_b_base = smem_u32addr(sm_buf.ab.b);
    const uint32_t dec_tr8 = warp & 7u;
    const uint32_t dec_tc_half = warp >> 3;
    const uint32_t total_u4 = nb * 8u;

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if (tid < 128u) {
            sm_sc[tid] = (tid < nb)
                ? __ldg(&act_bc_scale[static_cast<uint64_t>(start + tid) * n_bc + bc])
                : 1.0f;
        }
        for (uint32_t idx = tid; idx < total_u4; idx += 512u) {
            uint32_t rl = idx >> 3, chunk = idx & 7u;
            uint4 xv = *reinterpret_cast<const uint4*>(
                act_rot + static_cast<uint64_t>(start + rl) * I_full + bc * 128u + chunk * 16u);
            uint32_t c_swiz = chunk ^ (rl & 7u);
            *reinterpret_cast<uint4*>(sm_buf.ab.a + rl * 128u + c_swiz * 16u) = xv;
        }
        const uint32_t* W_blk = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS;
        const uint32_t tc0 = dec_tc_half * 4u;
        uint32_t w_cur = (lane < 24u) ? ld_cs_u32(W_blk + static_cast<uint64_t>(tc0 * 8u + dec_tr8) * TW + lane) : 0u;
        #pragma unroll
        for (uint32_t dt = 0u; dt < 4u; ++dt) {
            const uint32_t tc8 = tc0 + dt;
            uint32_t w_nxt = (dt + 1u < 4u && lane < 24u)
                ? ld_cs_u32(W_blk + static_cast<uint64_t>((tc8 + 1u) * 8u + dec_tr8) * TW + lane) : 0u;
            uint32_t b_lo, b_hi;
            tfq5_decode_b_e4m3_contig4(w_cur, sm_lut, lane, b_lo, b_hi);
            const uint32_t r_lo = dec_tr8 * 16u + g;
            const uint32_t r_hi = r_lo + 8u;
            const uint32_t c_lo = tc8 ^ (r_lo & 7u);
            const uint32_t c_hi = tc8 ^ (r_hi & 7u);
            *reinterpret_cast<uint32_t*>(sm_buf.ab.b + r_lo * 128u + c_lo * 16u + t * 4u) = b_lo;
            *reinterpret_cast<uint32_t*>(sm_buf.ab.b + r_hi * 128u + c_hi * 16u + t * 4u) = b_hi;
            w_cur = w_nxt;
        }
        __syncthreads();

        float b0[2][2][8];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) b0[mi][ni][k] = 0.0f;

        #pragma unroll
        for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                uint32_t row = wm * 32u + mi * 16u + (lane & 15u);
                uint32_t chunk = (k32 * 2u + (lane >> 4)) ^ (row & 7u);
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                            sm_a_base + row * 128u + chunk * 16u);
            }
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                uint32_t n_row = wn * 32u + ni * 16u + ((lane >> 4) * 8u + (lane & 7u));
                uint32_t b_chunk = (k32 * 2u + ((lane >> 3) & 1u)) ^ (n_row & 7u);
                uint32_t br0, br1, br2, br3;
                ldmatrix_x4(br0, br1, br2, br3, sm_b_base + n_row * 128u + b_chunk * 16u);
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    mma_m16n8k32_e4m3(b0[mi][ni][0], b0[mi][ni][1], b0[mi][ni][2], b0[mi][ni][3],
                                      a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br0, br1);
                    mma_m16n8k32_e4m3(b0[mi][ni][4], b0[mi][ni][5], b0[mi][ni][6], b0[mi][ni][7],
                                      a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br2, br3);
                }
            }
        }
        const float fsc = __half2float(__ldg(&sc_row[bc]));
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const float s_lo = fsc * sm_sc[wm * 32u + mi * 16u + g];
            const float s_hi = fsc * sm_sc[wm * 32u + mi * 16u + g + 8u];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                acc[mi][ni][0] = fmaf(b0[mi][ni][0], s_lo, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(b0[mi][ni][1], s_lo, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(b0[mi][ni][2], s_hi, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(b0[mi][ni][3], s_hi, acc[mi][ni][3]);
                acc[mi][ni][4] = fmaf(b0[mi][ni][4], s_lo, acc[mi][ni][4]);
                acc[mi][ni][5] = fmaf(b0[mi][ni][5], s_lo, acc[mi][ni][5]);
                acc[mi][ni][6] = fmaf(b0[mi][ni][6], s_hi, acc[mi][ni][6]);
                acc[mi][ni][7] = fmaf(b0[mi][ni][7], s_hi, acc[mi][ni][7]);
            }
        }
        __syncthreads();
    }

    const uint32_t r0 = br * 128u;
    const __half* sv_ptr = sv_down + static_cast<uint64_t>(eid) * H + r0;
    uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_ptr + 4u * lane));
    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
    float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));

    #pragma unroll
    for (uint32_t half_m = 0u; half_m < 2u; ++half_m) {
        const uint32_t m_off = half_m * 64u;
        if (m_off < nb) {
            const uint32_t pass_rows = (nb - m_off < 64u) ? (nb - m_off) : 64u;
            if ((wm >> 1) == half_m) {
                const uint32_t local_wm = wm & 1u;
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    const uint32_t r_lo = local_wm * 32u + mi * 16u + g;
                    const uint32_t r_hi = r_lo + 8u;
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                        const uint32_t c_hi = c_lo + 8u;
                        if (r_lo < pass_rows) {
                            float* p = sm_buf.out + r_lo * 128u;
                            p[c_lo + 0u] = acc[mi][ni][0]; p[c_lo + 1u] = acc[mi][ni][1];
                            p[c_hi + 0u] = acc[mi][ni][4]; p[c_hi + 1u] = acc[mi][ni][5];
                        }
                        if (r_hi < pass_rows) {
                            float* p = sm_buf.out + r_hi * 128u;
                            p[c_lo + 0u] = acc[mi][ni][2]; p[c_lo + 1u] = acc[mi][ni][3];
                            p[c_hi + 0u] = acc[mi][ni][6]; p[c_hi + 1u] = acc[mi][ni][7];
                        }
                    }
                }
            }
            __syncthreads();
            for (uint32_t r_p = warp; r_p < pass_rows; r_p += 16u) {
                float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                const uint64_t pos = static_cast<uint64_t>(start + m_off + r_p);
                uint16_t* dst = local_down_out + pos * H + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Section 2A: Engine B — Bank-Free Direct TFQ5 Dequant (E4M3 & FP16)
//   - Zero sc multiply, zero FP16->FP8 conversion! Pure bank-free LUT decode!
//   - Decodes B_exp experts (starting at e0) into L2-hot W_dq[B_exp, N, K]
//     with 100% coalesced 128-byte uint4 stores. Skips d_counts[e] == 0!
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void ep8_tfq5_dequant_e4m3(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const int32_t* __restrict__ expert_to_slot,
    const uint32_t* __restrict__ d_counts,
    const uint8_t* __restrict__ lut_e4m3,
    uint8_t* __restrict__ W_dq,       // [B_exp, N, K] row-major e4m3
    uint32_t e0,
    uint32_t B_exp,
    uint32_t is_down,
    uint32_t N,
    uint32_t K
) {
    const uint32_t b_idx = blockIdx.y;
    if (b_idx >= B_exp) return;
    const uint32_t eid = e0 + b_idx;
    if (d_counts != nullptr && d_counts[eid] == 0u) return;

    const uint32_t n_br = N >> 7;
    const uint32_t n_bc = K >> 7;
    const uint32_t blk = blockIdx.x;
    if (blk >= n_br * n_bc) return;
    const uint32_t br = blk / n_bc;
    const uint32_t bc = blk - br * n_bc;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint32_t sm_lut[2048];     // 8 KiB bank-free
    __shared__ uint8_t  sm_tile[128 * 128]; // 16 KiB XOR-swizzled

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = static_cast<uint32_t>(lut_e4m3[i]);
    __syncthreads();

    const int32_t slot = (expert_to_slot != nullptr) ? expert_to_slot[eid] : static_cast<int32_t>(eid);
    const uint64_t mat_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint64_t slab_words = mat_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_mat = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words)) + (is_down ? mat_words : 0ull);
    const uint32_t* tw_base = W_mat + static_cast<uint64_t>(blk) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;

    uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_base + lane) : 0u;
    const uint32_t r_lo = warp * 16u + g;
    const uint32_t r_hi = r_lo + 8u;
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t w_nxt = (tc8 + 1u < 8u && lane < 24u)
            ? ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane) : 0u;
        uint32_t b_lo, b_hi;
        tfq5_decode_b_e4m3_contig4(w_cur, sm_lut, lane, b_lo, b_hi);
        const uint32_t c_lo = tc8 ^ (r_lo & 7u);
        const uint32_t c_hi = tc8 ^ (r_hi & 7u);
        *reinterpret_cast<uint32_t*>(sm_tile + r_lo * 128u + c_lo * 16u + t * 4u) = b_lo;
        *reinterpret_cast<uint32_t*>(sm_tile + r_hi * 128u + c_hi * 16u + t * 4u) = b_hi;
        w_cur = w_nxt;
    }
    __syncthreads();

    // Flush 128x128 bytes with 100% coalesced 16-byte uint4 stores (8 threads/row = 128B full cache line!)
    uint8_t* dst_base = W_dq + static_cast<uint64_t>(b_idx) * N * K
                      + static_cast<uint64_t>(br * 128u) * K + bc * 128u;
    const uint32_t row_in_blk = tid >> 3;  // 0..31
    const uint32_t chunk = tid & 7u;       // 0..7 (16B each)
    #pragma unroll
    for (uint32_t r_step = 0u; r_step < 128u; r_step += 32u) {
        const uint32_t r = r_step + row_in_blk;
        const uint32_t c_swiz = chunk ^ (r & 7u);
        uint4 v = *reinterpret_cast<const uint4*>(sm_tile + r * 128u + c_swiz * 16u);
        st_wb_u4(reinterpret_cast<uint4*>(dst_base + static_cast<uint64_t>(r) * K + chunk * 16u), v);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ep8_tfq5_dequant_fp16(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const int32_t* __restrict__ expert_to_slot,
    const uint32_t* __restrict__ d_counts,
    const uint16_t* __restrict__ lut_fp16,
    __half* __restrict__ W_dq,       // [B_exp, N, K] row-major fp16
    uint32_t e0,
    uint32_t B_exp,
    uint32_t is_down,
    uint32_t N,
    uint32_t K
) {
    const uint32_t b_idx = blockIdx.y;
    if (b_idx >= B_exp) return;
    const uint32_t eid = e0 + b_idx;
    if (d_counts != nullptr && d_counts[eid] == 0u) return;

    const uint32_t n_br = N >> 7;
    const uint32_t n_bc = K >> 7;
    const uint32_t blk = blockIdx.x;
    if (blk >= n_br * n_bc) return;
    const uint32_t br = blk / n_bc;
    const uint32_t bc = blk - br * n_bc;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint32_t sm_lut[2048];      // 8 KiB bank-free
    __shared__ __half   sm_tile[128 * 128]; // 32 KiB XOR-swizzled (total 40 KiB <= 48 KiB!)

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = static_cast<uint32_t>(lut_fp16[i]);
    __syncthreads();

    const int32_t slot = (expert_to_slot != nullptr) ? expert_to_slot[eid] : static_cast<int32_t>(eid);
    const uint64_t mat_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint64_t slab_words = mat_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_mat = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words)) + (is_down ? mat_words : 0ull);
    const uint32_t* tw_base = W_mat + static_cast<uint64_t>(blk) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;

    uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_base + lane) : 0u;
    const uint32_t r_lo = warp * 16u + g;
    const uint32_t r_hi = r_lo + 8u;
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint32_t w_nxt = (tc8 + 1u < 8u && lane < 24u)
            ? ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane) : 0u;
        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
        tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
        const uint32_t c0_lo = (tc8 * 2u + 0u) ^ (r_lo & 7u);
        const uint32_t c1_lo = (tc8 * 2u + 1u) ^ (r_lo & 7u);
        const uint32_t c0_hi = (tc8 * 2u + 0u) ^ (r_hi & 7u);
        const uint32_t c1_hi = (tc8 * 2u + 1u) ^ (r_hi & 7u);
        *reinterpret_cast<uint32_t*>(sm_tile + r_lo * 128u + c0_lo * 8u + t * 2u) = b0_lo;
        *reinterpret_cast<uint32_t*>(sm_tile + r_lo * 128u + c1_lo * 8u + t * 2u) = b1_lo;
        *reinterpret_cast<uint32_t*>(sm_tile + r_hi * 128u + c0_hi * 8u + t * 2u) = b0_hi;
        *reinterpret_cast<uint32_t*>(sm_tile + r_hi * 128u + c1_hi * 8u + t * 2u) = b1_hi;
        w_cur = w_nxt;
    }
    __syncthreads();

    // Flush 128x128 halfs (256 B/row) with 100% coalesced 16-byte uint4 stores (16 threads/row!)
    __half* dst_base = W_dq + static_cast<uint64_t>(b_idx) * N * K
                     + static_cast<uint64_t>(br * 128u) * K + bc * 128u;
    const uint32_t row_in_blk = tid >> 4;  // 0..15
    const uint32_t chunk = tid & 15u;      // 0..15 (8 halfs = 16B each)
    #pragma unroll
    for (uint32_t r_step = 0u; r_step < 128u; r_step += 16u) {
        const uint32_t r = r_step + row_in_blk;
        const uint32_t c_swiz = chunk ^ (r & 7u);
        uint4 v = *reinterpret_cast<const uint4*>(sm_tile + r * 128u + c_swiz * 8u);
        st_wb_u4(reinterpret_cast<uint4*>(dst_base + static_cast<uint64_t>(r) * K + chunk * 8u), v);
    }
}

// ============================================================================
// Section 2B: Engine B — Custom Device-Count-Aware Persistent SM89 TC GEMMs
//   - Reads d_counts[e] & d_offsets[e] on GPU (100% CUDA Graph safe, 0 CPU sync!)
//   - Supports B_exp batched L2-hot experts in a single persistent launch!
//   - 3-stage cp.async.cg.shared.global + XOR-swizzled ldmatrix.x4 +
//     full-rate m16n8k16 (FP16) & m16n8k32 (FP8 E4M3) with native 128x128
//     TFQ5 block scale sc_w[e, br, bc] * optional 1x128 act_sc[pos, bc]!
// ============================================================================
template <uint32_t BN, uint32_t WARP_N>
__device__ __forceinline__ void ep8_gemm_fp16_blocksc_impl(
    const __half* __restrict__ A_all,       // [R_cap, K] row-major fp16 (indexed by off_e + m)
    const float* __restrict__ A_sc_all,     // [R_cap, K/128] fp32 or nullptr (1.0f)
    const __half* __restrict__ W_dq,        // [B_exp, N, K] row-major fp16
    const __half* __restrict__ sc_w,        // [E_local, N/128, K/128] fp16
    const uint32_t* __restrict__ d_counts,  // [E_local]
    const uint32_t* __restrict__ d_offsets, // [E_local]
    float* __restrict__ Y_out,              // [Y_stride_b_or_R, N] fp32 (indexed by (y_use_off ? off_e : b_base) + m)
    uint32_t e0,
    uint32_t B_exp,
    uint32_t N,
    uint32_t K,
    uint32_t y_use_global_off
) {
    // BM = 64, BK = 32, 3-stage cp.async!
    // WARP_M = 2, WARP_N = 4 (BN=128, 256 th) or WARP_N = 2 (BN=64, 128 th).
    // Each warp computes 32M x 32N = 2 M16 x 4 N8 -> 32 acc + 32 b0 = 64 floats!
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BK = 32u;
    constexpr uint32_t STAGES = 3u;
    constexpr uint32_t NTHREADS = 2u * WARP_N * 32u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp / WARP_N;
    const uint32_t wn = warp - wm * WARP_N;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ __half sm_a[STAGES * BM * BK]; // 3 * 64 * 32 * 2 = 12 KiB
    __shared__ __half sm_b[STAGES * BN * BK]; // 3 * 128 * 32 * 2 = 24 KiB (or 12 KiB for BN=64)
    __shared__ float  sm_asc[2][BM];          // 512 B double-buffered (0 WAR races across bc)

    const uint32_t n_tiles = N / BN;
    const uint32_t n_br_total = N >> 7;
    const uint32_t n_bc = K >> 7;
    const uint32_t sm_a_base = smem_u32addr(sm_a);
    const uint32_t sm_b_base = smem_u32addr(sm_b);

    // Compute total tiles across B_exp experts (B_exp <= 4, pure scalar regs -> 0 stack!)
    uint32_t total_tiles = 0u;
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        if (b < B_exp) {
            total_tiles += ((d_counts[e0 + b] + BM - 1u) / BM) * n_tiles;
        }
    }
    if (total_tiles == 0u) return;

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        // Locate (b_idx, local_tile, M_e, mt) without local array indexing (0 stack frame!)
        uint32_t b_idx = 0u;
        uint32_t base_tile = 0u;
        uint32_t acc_t = 0u;
        uint32_t M_e = 0u;
        uint32_t mt = 1u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (b < B_exp) {
                uint32_t mb = d_counts[e0 + b];
                uint32_t mtb = (mb + BM - 1u) / BM;
                uint32_t next_t = acc_t + mtb * n_tiles;
                if (tile >= acc_t && tile < next_t) {
                    b_idx = b;
                    base_tile = acc_t;
                    M_e = mb;
                    mt = mtb;
                }
                acc_t = next_t;
            }
        }
        const uint32_t eid = e0 + b_idx;
        const uint32_t off_e = d_offsets[eid];
        const uint32_t local_tile = tile - base_tile;

        // L2-friendly tile swizzle: group 4 N-tiles across all M-tiles so W_dq stays hot in L2!
        const uint32_t n_grp = local_tile / (mt * 4u);
        const uint32_t rem_g = local_tile - n_grp * (mt * 4u);
        const uint32_t n_in_g = ((n_grp * 4u + 4u <= n_tiles) ? 4u : (n_tiles - n_grp * 4u));
        const uint32_t m_tile = rem_g / n_in_g;
        const uint32_t n_tile = n_grp * 4u + (rem_g - m_tile * n_in_g);

        const uint32_t m0 = m_tile * BM;
        const uint32_t n0 = n_tile * BN;
        const uint32_t br = n0 >> 7;
        const __half* A_base = A_all + static_cast<uint64_t>(off_e) * K;
        const __half* W_base = W_dq + static_cast<uint64_t>(b_idx) * N * K;
        const __half* sc_row = sc_w + (static_cast<uint64_t>(eid) * n_br_total + br) * n_bc;
        const float*  Asc_base = (A_sc_all != nullptr) ? (A_sc_all + static_cast<uint64_t>(off_e) * n_bc) : nullptr;

        float acc[2][2][8];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[mi][ni][k] = 0.0f;

        const uint32_t total_ks = K / BK; // 4 * n_bc

        auto issue_stage = [&](uint32_t ks_idx, uint32_t stg) {
            const uint32_t k0 = ks_idx * BK;
            // A: BM x 4 chunks (256 chunks total)
            const uint32_t a_stg_off = stg * BM * BK;
            #pragma unroll
            for (uint32_t idx = tid; idx < BM * 4u; idx += NTHREADS) {
                uint32_t r = idx >> 2, c = idx & 3u;
                uint32_t c_sw = c ^ ((r >> 1) & 3u);
                uint32_t gm = m0 + r;
                cp_async_16_zfill(
                    sm_a_base + (a_stg_off + r * BK + c_sw * 8u) * 2u,
                    A_base + static_cast<uint64_t>(gm) * K + k0 + c * 8u,
                    gm < M_e);
            }
            // B: BN x 4 chunks (512 or 256 chunks total)
            const uint32_t b_stg_off = stg * BN * BK;
            #pragma unroll
            for (uint32_t idx = tid; idx < BN * 4u; idx += NTHREADS) {
                uint32_t r = idx >> 2, c = idx & 3u;
                uint32_t c_sw = c ^ ((r >> 1) & 3u);
                cp_async_16_zfill(
                    sm_b_base + (b_stg_off + r * BK + c_sw * 8u) * 2u,
                    W_base + static_cast<uint64_t>(n0 + r) * K + k0 + c * 8u,
                    true);
            }
            cp_async_commit();
        };

        // Prime first (STAGES - 1) stages
        issue_stage(0u, 0u);
        if (total_ks > 1u) issue_stage(1u, 1u);

        for (uint32_t bc = 0u; bc < n_bc; ++bc) {
            if (Asc_base != nullptr && tid < BM) {
                uint32_t gm = m0 + tid;
                sm_asc[bc & 1u][tid] = (gm < M_e) ? __ldg(&Asc_base[static_cast<uint64_t>(gm) * n_bc + bc]) : 1.0f;
            }
            float b0[2][2][8];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) b0[mi][ni][k] = 0.0f;

            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t ks = bc * 4u + sub;
                const uint32_t stg = ks % STAGES;
                if (ks + 2u < total_ks) {
                    issue_stage(ks + 2u, (ks + 2u) % STAGES);
                }
                if (ks + 2u < total_ks) cp_async_wait<2>();
                else if (ks + 1u < total_ks) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncthreads();

                const uint32_t a_stg_off = stg * BM * BK;
                const uint32_t b_stg_off = stg * BN * BK;
                #pragma unroll
                for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                    uint32_t a_reg[2][4];
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 2u; ++mi) {
                        uint32_t row = wm * 32u + mi * 16u + (lane & 15u);
                        uint32_t c_sw = (k16 * 2u + (lane >> 4)) ^ ((row >> 1) & 3u);
                        ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                    sm_a_base + (a_stg_off + row * BK + c_sw * 8u) * 2u);
                    }
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        uint32_t n_row = wn * 32u + ni * 16u + ((lane >> 4) * 8u + (lane & 7u));
                        uint32_t c_sw = (k16 * 2u + ((lane >> 3) & 1u)) ^ ((n_row >> 1) & 3u);
                        uint32_t br0, br1, br2, br3;
                        ldmatrix_x4(br0, br1, br2, br3, sm_b_base + (b_stg_off + n_row * BK + c_sw * 8u) * 2u);
                        #pragma unroll
                        for (uint32_t mi = 0u; mi < 2u; ++mi) {
                            mma_m16n8k16_f16(b0[mi][ni][0], b0[mi][ni][1], b0[mi][ni][2], b0[mi][ni][3],
                                             a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br0, br1);
                            mma_m16n8k16_f16(b0[mi][ni][4], b0[mi][ni][5], b0[mi][ni][6], b0[mi][ni][7],
                                             a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br2, br3);
                        }
                    }
                }
                __syncthreads();
            }
            const float fsc = __half2float(__ldg(&sc_row[bc]));
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const float s_lo = (Asc_base != nullptr) ? (fsc * sm_asc[bc & 1u][wm * 32u + mi * 16u + g]) : fsc;
                const float s_hi = (Asc_base != nullptr) ? (fsc * sm_asc[bc & 1u][wm * 32u + mi * 16u + g + 8u]) : fsc;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    acc[mi][ni][0] = fmaf(b0[mi][ni][0], s_lo, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(b0[mi][ni][1], s_lo, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(b0[mi][ni][2], s_hi, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(b0[mi][ni][3], s_hi, acc[mi][ni][3]);
                    acc[mi][ni][4] = fmaf(b0[mi][ni][4], s_lo, acc[mi][ni][4]);
                    acc[mi][ni][5] = fmaf(b0[mi][ni][5], s_lo, acc[mi][ni][5]);
                    acc[mi][ni][6] = fmaf(b0[mi][ni][6], s_hi, acc[mi][ni][6]);
                    acc[mi][ni][7] = fmaf(b0[mi][ni][7], s_hi, acc[mi][ni][7]);
                }
            }
        }

        const uint64_t y_row_base = y_use_global_off ? static_cast<uint64_t>(off_e)
                                                     : static_cast<uint64_t>(off_e - d_offsets[e0]);
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t gm_lo = m0 + wm * 32u + mi * 16u + g;
            const uint32_t gm_hi = gm_lo + 8u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                const uint32_t gn_lo = n0 + wn * 32u + ni * 16u + (t << 1);
                const uint32_t gn_hi = gn_lo + 8u;
                if (gm_lo < M_e) {
                    float* p = Y_out + (y_row_base + gm_lo) * N;
                    *reinterpret_cast<float2*>(p + gn_lo) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<float2*>(p + gn_hi) = make_float2(acc[mi][ni][4], acc[mi][ni][5]);
                }
                if (gm_hi < M_e) {
                    float* p = Y_out + (y_row_base + gm_hi) * N;
                    *reinterpret_cast<float2*>(p + gn_lo) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                    *reinterpret_cast<float2*>(p + gn_hi) = make_float2(acc[mi][ni][6], acc[mi][ni][7]);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ep8_gemm_fp16_blocksc_64x128(
    const __half* A_all, const float* A_sc_all, const __half* W_dq, const __half* sc_w,
    const uint32_t* d_counts, const uint32_t* d_offsets, float* Y_out,
    uint32_t e0, uint32_t B_exp, uint32_t N, uint32_t K, uint32_t y_use_global_off
) {
    ep8_gemm_fp16_blocksc_impl<128u, 4u>(
        A_all, A_sc_all, W_dq, sc_w, d_counts, d_offsets, Y_out, e0, B_exp, N, K, y_use_global_off);
}

extern "C" __global__ __launch_bounds__(128, 4) void ep8_gemm_fp16_blocksc_64x64(
    const __half* A_all, const float* A_sc_all, const __half* W_dq, const __half* sc_w,
    const uint32_t* d_counts, const uint32_t* d_offsets, float* Y_out,
    uint32_t e0, uint32_t B_exp, uint32_t N, uint32_t K, uint32_t y_use_global_off
) {
    ep8_gemm_fp16_blocksc_impl<64u, 2u>(
        A_all, A_sc_all, W_dq, sc_w, d_counts, d_offsets, Y_out, e0, B_exp, N, K, y_use_global_off);
}

// Custom Device-Count-Aware SM89 FP8 128x128 Block-Scaled TC GEMM (3-stage cp.async, BK=64!)
template <uint32_t BN, uint32_t WARP_N>
__device__ __forceinline__ void ep8_gemm_fp8_blocksc_impl(
    const uint8_t* __restrict__ A_all,      // [R_cap, K] row-major e4m3
    const float* __restrict__ A_sc_all,     // [R_cap, K/128] fp32
    const uint8_t* __restrict__ W_dq,       // [B_exp, N, K] row-major e4m3
    const __half* __restrict__ sc_w,        // [E_local, N/128, K/128] fp16
    const uint32_t* __restrict__ d_counts,  // [E_local]
    const uint32_t* __restrict__ d_offsets, // [E_local]
    float* __restrict__ Y_out,              // [Y_stride, N] fp32
    uint32_t e0,
    uint32_t B_exp,
    uint32_t N,
    uint32_t K,
    uint32_t y_use_global_off
) {
    constexpr uint32_t BM = 64u;
    constexpr uint32_t BK = 64u; // 64 bytes = 4 x 16B chunks per row -> identical swizzle to FP16 BK=32!
    constexpr uint32_t STAGES = 3u;
    constexpr uint32_t NTHREADS = 2u * WARP_N * 32u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp / WARP_N;
    const uint32_t wn = warp - wm * WARP_N;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint8_t sm_a[STAGES * BM * BK]; // 12 KiB
    __shared__ uint8_t sm_b[STAGES * BN * BK]; // 24 KiB (BN=128) or 12 KiB (BN=64)
    __shared__ float   sm_asc[2][BM];          // 512 B double-buffered (0 WAR races across bc)

    const uint32_t n_tiles = N / BN;
    const uint32_t n_br_total = N >> 7;
    const uint32_t n_bc = K >> 7;
    const uint32_t sm_a_base = smem_u32addr(sm_a);
    const uint32_t sm_b_base = smem_u32addr(sm_b);

    uint32_t total_tiles = 0u;
    #pragma unroll
    for (uint32_t b = 0u; b < 4u; ++b) {
        if (b < B_exp) {
            total_tiles += ((d_counts[e0 + b] + BM - 1u) / BM) * n_tiles;
        }
    }
    if (total_tiles == 0u) return;

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        uint32_t b_idx = 0u;
        uint32_t base_tile = 0u;
        uint32_t acc_t = 0u;
        uint32_t M_e = 0u;
        uint32_t mt = 1u;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (b < B_exp) {
                uint32_t mb = d_counts[e0 + b];
                uint32_t mtb = (mb + BM - 1u) / BM;
                uint32_t next_t = acc_t + mtb * n_tiles;
                if (tile >= acc_t && tile < next_t) {
                    b_idx = b;
                    base_tile = acc_t;
                    M_e = mb;
                    mt = mtb;
                }
                acc_t = next_t;
            }
        }
        const uint32_t eid = e0 + b_idx;
        const uint32_t off_e = d_offsets[eid];
        const uint32_t local_tile = tile - base_tile;

        const uint32_t n_grp = local_tile / (mt * 4u);
        const uint32_t rem_g = local_tile - n_grp * (mt * 4u);
        const uint32_t n_in_g = ((n_grp * 4u + 4u <= n_tiles) ? 4u : (n_tiles - n_grp * 4u));
        const uint32_t m_tile = rem_g / n_in_g;
        const uint32_t n_tile = n_grp * 4u + (rem_g - m_tile * n_in_g);

        const uint32_t m0 = m_tile * BM;
        const uint32_t n0 = n_tile * BN;
        const uint32_t br = n0 >> 7;
        const uint8_t* A_base = A_all + static_cast<uint64_t>(off_e) * K;
        const uint8_t* W_base = W_dq + static_cast<uint64_t>(b_idx) * N * K;
        const __half*  sc_row = sc_w + (static_cast<uint64_t>(eid) * n_br_total + br) * n_bc;
        const float*   Asc_base = A_sc_all + static_cast<uint64_t>(off_e) * n_bc;

        float acc[2][2][8];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[mi][ni][k] = 0.0f;

        const uint32_t total_ks = K / BK; // 2 * n_bc

        auto issue_stage = [&](uint32_t ks_idx, uint32_t stg) {
            const uint32_t k0 = ks_idx * BK;
            const uint32_t a_stg_off = stg * BM * BK;
            #pragma unroll
            for (uint32_t idx = tid; idx < BM * 4u; idx += NTHREADS) {
                uint32_t r = idx >> 2, c = idx & 3u;
                uint32_t c_sw = c ^ ((r >> 1) & 3u);
                uint32_t gm = m0 + r;
                cp_async_16_zfill(
                    sm_a_base + a_stg_off + r * BK + c_sw * 16u,
                    A_base + static_cast<uint64_t>(gm) * K + k0 + c * 16u,
                    gm < M_e);
            }
            const uint32_t b_stg_off = stg * BN * BK;
            #pragma unroll
            for (uint32_t idx = tid; idx < BN * 4u; idx += NTHREADS) {
                uint32_t r = idx >> 2, c = idx & 3u;
                uint32_t c_sw = c ^ ((r >> 1) & 3u);
                cp_async_16_zfill(
                    sm_b_base + b_stg_off + r * BK + c_sw * 16u,
                    W_base + static_cast<uint64_t>(n0 + r) * K + k0 + c * 16u,
                    true);
            }
            cp_async_commit();
        };

        issue_stage(0u, 0u);
        if (total_ks > 1u) issue_stage(1u, 1u);

        for (uint32_t bc = 0u; bc < n_bc; ++bc) {
            if (tid < BM) {
                uint32_t gm = m0 + tid;
                sm_asc[bc & 1u][tid] = (gm < M_e) ? __ldg(&Asc_base[static_cast<uint64_t>(gm) * n_bc + bc]) : 1.0f;
            }
            float b0[2][2][8];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) b0[mi][ni][k] = 0.0f;

            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t ks = bc * 2u + sub;
                const uint32_t stg = ks % STAGES;
                if (ks + 2u < total_ks) {
                    issue_stage(ks + 2u, (ks + 2u) % STAGES);
                }
                if (ks + 2u < total_ks) cp_async_wait<2>();
                else if (ks + 1u < total_ks) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncthreads();

                const uint32_t a_stg_off = stg * BM * BK;
                const uint32_t b_stg_off = stg * BN * BK;
                #pragma unroll
                for (uint32_t k32 = 0u; k32 < 2u; ++k32) {
                    uint32_t a_reg[2][4];
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 2u; ++mi) {
                        uint32_t row = wm * 32u + mi * 16u + (lane & 15u);
                        uint32_t c_sw = (k32 * 2u + (lane >> 4)) ^ ((row >> 1) & 3u);
                        ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                    sm_a_base + a_stg_off + row * BK + c_sw * 16u);
                    }
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        uint32_t n_row = wn * 32u + ni * 16u + ((lane >> 4) * 8u + (lane & 7u));
                        uint32_t c_sw = (k32 * 2u + ((lane >> 3) & 1u)) ^ ((n_row >> 1) & 3u);
                        uint32_t br0, br1, br2, br3;
                        ldmatrix_x4(br0, br1, br2, br3, sm_b_base + b_stg_off + n_row * BK + c_sw * 16u);
                        #pragma unroll
                        for (uint32_t mi = 0u; mi < 2u; ++mi) {
                            mma_m16n8k32_e4m3(b0[mi][ni][0], b0[mi][ni][1], b0[mi][ni][2], b0[mi][ni][3],
                                              a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br0, br1);
                            mma_m16n8k32_e4m3(b0[mi][ni][4], b0[mi][ni][5], b0[mi][ni][6], b0[mi][ni][7],
                                              a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], br2, br3);
                        }
                    }
                }
                __syncthreads();
            }
            const float fsc = __half2float(__ldg(&sc_row[bc]));
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const float s_lo = fsc * sm_asc[bc & 1u][wm * 32u + mi * 16u + g];
                const float s_hi = fsc * sm_asc[bc & 1u][wm * 32u + mi * 16u + g + 8u];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    acc[mi][ni][0] = fmaf(b0[mi][ni][0], s_lo, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(b0[mi][ni][1], s_lo, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(b0[mi][ni][2], s_hi, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(b0[mi][ni][3], s_hi, acc[mi][ni][3]);
                    acc[mi][ni][4] = fmaf(b0[mi][ni][4], s_lo, acc[mi][ni][4]);
                    acc[mi][ni][5] = fmaf(b0[mi][ni][5], s_lo, acc[mi][ni][5]);
                    acc[mi][ni][6] = fmaf(b0[mi][ni][6], s_hi, acc[mi][ni][6]);
                    acc[mi][ni][7] = fmaf(b0[mi][ni][7], s_hi, acc[mi][ni][7]);
                }
            }
        }

        const uint64_t y_row_base = y_use_global_off ? static_cast<uint64_t>(off_e)
                                                     : static_cast<uint64_t>(off_e - d_offsets[e0]);
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t gm_lo = m0 + wm * 32u + mi * 16u + g;
            const uint32_t gm_hi = gm_lo + 8u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                const uint32_t gn_lo = n0 + wn * 32u + ni * 16u + (t << 1);
                const uint32_t gn_hi = gn_lo + 8u;
                if (gm_lo < M_e) {
                    float* p = Y_out + (y_row_base + gm_lo) * N;
                    *reinterpret_cast<float2*>(p + gn_lo) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<float2*>(p + gn_hi) = make_float2(acc[mi][ni][4], acc[mi][ni][5]);
                }
                if (gm_hi < M_e) {
                    float* p = Y_out + (y_row_base + gm_hi) * N;
                    *reinterpret_cast<float2*>(p + gn_lo) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                    *reinterpret_cast<float2*>(p + gn_hi) = make_float2(acc[mi][ni][6], acc[mi][ni][7]);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ep8_gemm_fp8_blocksc_64x128(
    const uint8_t* A_all, const float* A_sc_all, const uint8_t* W_dq, const __half* sc_w,
    const uint32_t* d_counts, const uint32_t* d_offsets, float* Y_out,
    uint32_t e0, uint32_t B_exp, uint32_t N, uint32_t K, uint32_t y_use_global_off
) {
    ep8_gemm_fp8_blocksc_impl<128u, 4u>(
        A_all, A_sc_all, W_dq, sc_w, d_counts, d_offsets, Y_out, e0, B_exp, N, K, y_use_global_off);
}

extern "C" __global__ __launch_bounds__(128, 4) void ep8_gemm_fp8_blocksc_64x64(
    const uint8_t* A_all, const float* A_sc_all, const uint8_t* W_dq, const __half* sc_w,
    const uint32_t* d_counts, const uint32_t* d_offsets, float* Y_out,
    uint32_t e0, uint32_t B_exp, uint32_t N, uint32_t K, uint32_t y_use_global_off
) {
    ep8_gemm_fp8_blocksc_impl<64u, 2u>(
        A_all, A_sc_all, W_dq, sc_w, d_counts, d_offsets, Y_out, e0, B_exp, N, K, y_use_global_off);
}

// ============================================================================
// Section 2C: Engine B Glue Kernels (100% Persistent & Device-Count-Aware!)
//   1. ep8_up_prep_{fp16,fp8}: gather X_bf16 * su_up -> FWHT128 -> A_up_rot
//   2. ep8_up_epilogue_to_dn_prep_{fp16,fp8}: Y_up_rot -> FWHT128 -> *sv_up ->
//        ReLU^2 -> bf16_round -> *su_dn -> FWHT128 -> dynamic scale -> A_dn_rot
//   3. ep8_dn_fwht_rmsnorm_accum: Y_dn_rot -> FWHT128 -> *sv_dn -> bf16_round ->
//        FP32 RMSNorm -> *expert_output_norm -> bf16_round -> *weight -> FP32 accum
//   4. ep8_zero_f32 & ep8_cast_accum_to_bf16
// ============================================================================
template <bool OUT_FP8>
__device__ __forceinline__ void ep8_up_prep_impl(
    const uint16_t* __restrict__ X_bf16,
    const __half* __restrict__ su_up,
    const int32_t* __restrict__ sorted_tok_ids,
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_offsets,
    void* __restrict__ A_rot_void,
    float* __restrict__ A_sc,
    uint32_t E_local,
    uint32_t H
) {
    // Persistent over all (eid, row, bc_block): 1 CTA = 8 warps = 8 bc blocks of 128!
    const uint32_t n_bc = H >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total_routes = d_offsets[E_local - 1u] + d_counts[E_local - 1u];
    if (total_routes == 0u) return;

    const uint32_t bc_groups = n_bc >> 3; // 64 / 8 = 8 groups per row
    const uint32_t total_work = total_routes * bc_groups;

    // Cache offsets in SMEM for fast expert lookup
    __shared__ uint32_t s_end[MAX_LOCAL_EXPERTS];
    if (threadIdx.x < E_local) s_end[threadIdx.x] = d_offsets[threadIdx.x] + d_counts[threadIdx.x];
    __syncthreads();

    for (uint32_t wid = blockIdx.x; wid < total_work; wid += gridDim.x) {
        const uint32_t pos = wid / bc_groups;
        const uint32_t bg = wid - pos * bc_groups;
        const uint32_t bc = bg * 8u + warp;

        // Binary search eid such that pos < s_end[eid]
        uint32_t lo = 0u, hi = E_local - 1u;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (pos < s_end[mid]) hi = mid; else lo = mid + 1u;
        }
        const uint32_t eid = lo;
        const uint32_t tok = static_cast<uint32_t>(sorted_tok_ids[pos]);
        const uint32_t c0 = bc * 128u;

        uint2 x_u2  = __ldg(reinterpret_cast<const uint2*>(X_bf16 + static_cast<uint64_t>(tok) * H + c0 + 4u * lane));
        uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_up  + static_cast<uint64_t>(eid) * H + c0 + 4u * lane));
        float2 su01 = __half22float2(u32_to_h2(su_u2.x));
        float2 su23 = __half22float2(u32_to_h2(su_u2.y));
        float4 v = make_float4(
            bf16_lo_to_f32(x_u2.x) * su01.x,
            bf16_hi_to_f32(x_u2.x) * su01.y,
            bf16_lo_to_f32(x_u2.y) * su23.x,
            bf16_hi_to_f32(x_u2.y) * su23.y
        );
        tfq5_fwht128_contig4(v, lane);
        if constexpr (OUT_FP8) {
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            const float sa = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_sa = 1.0f / sa;
            uint8_t* dst = reinterpret_cast<uint8_t*>(A_rot_void) + static_cast<uint64_t>(pos) * H + c0;
            *reinterpret_cast<uint32_t*>(dst + 4u * lane) = f32x4_to_e4m3x4(
                make_float4(v.x * inv_sa, v.y * inv_sa, v.z * inv_sa, v.w * inv_sa));
            if (lane == 0u) A_sc[static_cast<uint64_t>(pos) * n_bc + bc] = sa;
        } else {
            __half* dst = reinterpret_cast<__half*>(A_rot_void) + static_cast<uint64_t>(pos) * H + c0;
            *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(v);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void ep8_up_prep_fp16(
    const uint16_t* X_bf16, const __half* su_up, const int32_t* sorted_tok_ids,
    const uint32_t* d_counts, const uint32_t* d_offsets,
    __half* A_rot, uint32_t E_local, uint32_t H
) {
    ep8_up_prep_impl<false>(X_bf16, su_up, sorted_tok_ids, d_counts, d_offsets, A_rot, nullptr, E_local, H);
}

extern "C" __global__ __launch_bounds__(256, 4) void ep8_up_prep_fp8(
    const uint16_t* X_bf16, const __half* su_up, const int32_t* sorted_tok_ids,
    const uint32_t* d_counts, const uint32_t* d_offsets,
    uint8_t* A_rot, float* A_sc, uint32_t E_local, uint32_t H
) {
    ep8_up_prep_impl<true>(X_bf16, su_up, sorted_tok_ids, d_counts, d_offsets, A_rot, A_sc, E_local, H);
}

template <bool OUT_FP8>
__device__ __forceinline__ void ep8_up_epilogue_to_dn_prep_impl(
    const float* __restrict__ Y_up_rot,     // [M_batch, I_full] fp32 (local to batch e0..e0+B_exp-1)
    const __half* __restrict__ sv_up,       // [E_local, I_full]
    const __half* __restrict__ su_down,     // [E_local, I_full]
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_offsets,
    void* __restrict__ act_rot_void,        // [R_cap, I_full] fp16 or e4m3 (indexed by global pos!)
    float* __restrict__ act_bc_scale,       // [R_cap, I_full/128] fp32
    uint32_t e0,
    uint32_t B_exp,
    uint32_t I_full
) {
    const uint32_t n_br = I_full >> 7; // 32
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t base_off = d_offsets[e0];
    const uint32_t total_m = (d_offsets[e0 + B_exp - 1u] + d_counts[e0 + B_exp - 1u]) - base_off;
    if (total_m == 0u) return;

    const uint32_t br_groups = n_br >> 3; // 32 / 8 = 4 groups per row
    const uint32_t total_work = total_m * br_groups;

    for (uint32_t wid = blockIdx.x; wid < total_work; wid += gridDim.x) {
        const uint32_t lm = wid / br_groups;
        const uint32_t bg = wid - lm * br_groups;
        const uint32_t br = bg * 8u + warp;
        const uint32_t pos = base_off + lm;

        uint32_t eid = e0;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (b + 1u < B_exp && pos >= d_offsets[e0 + b + 1u]) eid = e0 + b + 1u;
        }
        const uint32_t r0 = br * 128u;
        float4 v = *reinterpret_cast<const float4*>(Y_up_rot + static_cast<uint64_t>(lm) * I_full + r0 + 4u * lane);
        tfq5_fwht128_contig4(v, lane);
        uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_up   + static_cast<uint64_t>(eid) * I_full + r0 + 4u * lane));
        uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_down + static_cast<uint64_t>(eid) * I_full + r0 + 4u * lane));
        float2 sv01  = __half22float2(u32_to_h2(sv_u2.x));
        float2 sv23  = __half22float2(u32_to_h2(sv_u2.y));
        float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
        float2 dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
        float u0 = fmaxf(v.x * sv01.x, 0.0f);
        float u1 = fmaxf(v.y * sv01.y, 0.0f);
        float u2 = fmaxf(v.z * sv23.x, 0.0f);
        float u3 = fmaxf(v.w * sv23.y, 0.0f);
        float4 z = make_float4(
            bf16_round_f32(u0 * u0) * dsu01.x,
            bf16_round_f32(u1 * u1) * dsu01.y,
            bf16_round_f32(u2 * u2) * dsu23.x,
            bf16_round_f32(u3 * u3) * dsu23.y
        );
        tfq5_fwht128_contig4(z, lane);
        float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
        if constexpr (OUT_FP8) {
            const float s_bc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_s = 1.0f / s_bc;
            uint8_t* dst = reinterpret_cast<uint8_t*>(act_rot_void) + static_cast<uint64_t>(pos) * I_full + r0;
            *reinterpret_cast<uint32_t*>(dst + 4u * lane) = f32x4_to_e4m3x4(
                make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
            if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
        } else {
            const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
            const float inv_s = 1.0f / s_bc;
            __half* dst = reinterpret_cast<__half*>(act_rot_void) + static_cast<uint64_t>(pos) * I_full + r0;
            *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
            if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void ep8_up_epilogue_to_dn_prep_fp16(
    const float* Y_up_rot, const __half* sv_up, const __half* su_down,
    const uint32_t* d_counts, const uint32_t* d_offsets,
    __half* act_rot, float* act_bc_scale, uint32_t e0, uint32_t B_exp, uint32_t I_full
) {
    ep8_up_epilogue_to_dn_prep_impl<false>(
        Y_up_rot, sv_up, su_down, d_counts, d_offsets, act_rot, act_bc_scale, e0, B_exp, I_full);
}

extern "C" __global__ __launch_bounds__(256, 4) void ep8_up_epilogue_to_dn_prep_fp8(
    const float* Y_up_rot, const __half* sv_up, const __half* su_down,
    const uint32_t* d_counts, const uint32_t* d_offsets,
    uint8_t* act_rot, float* act_bc_scale, uint32_t e0, uint32_t B_exp, uint32_t I_full
) {
    ep8_up_epilogue_to_dn_prep_impl<true>(
        Y_up_rot, sv_up, su_down, d_counts, d_offsets, act_rot, act_bc_scale, e0, B_exp, I_full);
}

// Fused Down Epilogue: FWHT128 -> *sv_dn -> bf16_round -> FP32 RMSNorm (eps) ->
//   *expert_output_norm -> bf16_round -> *router_weight -> FP32 accumulate into out_acc[T, H]!
// Single pass over L2-hot Y_dn_rot (holds all 8192 elems in 32 regs/thread across 256 threads!).
// Uses atomicAdd on out_acc when B_exp > 1 (different experts in batch can share tokens),
// and direct non-atomic FP32 add when B_exp == 1!
extern "C" __global__ __launch_bounds__(256, 2) void ep8_dn_fwht_rmsnorm_accum(
    const float* __restrict__ Y_dn_rot,          // [M_batch, H] fp32
    const __half* __restrict__ sv_dn,            // [E_local, H] fp16
    const float* __restrict__ expert_out_norm,   // [E_local, H] fp32
    const float* __restrict__ topk_weights,      // [T * top_k] fp32
    const int32_t* __restrict__ sorted_tok_ids,  // [R_cap]
    const int32_t* __restrict__ sorted_route_idx,// [R_cap]
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_offsets,
    float* __restrict__ out_acc,                 // [T, H] fp32
    uint32_t e0,
    uint32_t B_exp,
    uint32_t H,
    float eps,
    float extra_scale
) {
    // Specialized for H = 8192 (64 blocks of 128 -> 8 blocks per warp = 8 float4 per thread!)
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t base_off = d_offsets[e0];
    const uint32_t total_m = (d_offsets[e0 + B_exp - 1u] + d_counts[e0 + B_exp - 1u]) - base_off;
    if (total_m == 0u) return;

    __shared__ float s_warp_sq[8];

    for (uint32_t lm = blockIdx.x; lm < total_m; lm += gridDim.x) {
        const uint32_t pos = base_off + lm;
        uint32_t eid = e0;
        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            if (b + 1u < B_exp && pos >= d_offsets[e0 + b + 1u]) eid = e0 + b + 1u;
        }
        const uint32_t tok = static_cast<uint32_t>(sorted_tok_ids[pos]);
        const uint32_t ridx = static_cast<uint32_t>(sorted_route_idx[pos]);
        const float w = topk_weights[ridx] * extra_scale;

        const float* y_row = Y_dn_rot + static_cast<uint64_t>(lm) * H;
        const __half* sv_row = sv_dn + static_cast<uint64_t>(eid) * H;
        const float* norm_row = expert_out_norm + static_cast<uint64_t>(eid) * H;

        float4 x_reg[8];
        float local_sq = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            const uint32_t col = (bi * 8u + warp) * 128u + 4u * lane;
            float4 v = *reinterpret_cast<const float4*>(y_row + col);
            tfq5_fwht128_contig4(v, lane);
            uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_row + col));
            float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
            float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
            // Match canonical BF16 down_proj output before RMSNorm!
            float4 x = make_float4(
                bf16_round_f32(v.x * sv01.x),
                bf16_round_f32(v.y * sv01.y),
                bf16_round_f32(v.z * sv23.x),
                bf16_round_f32(v.w * sv23.y)
            );
            x_reg[bi] = x;
            local_sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, local_sq))));
        }

        // Warp + Block reduction for sum(x^2)
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, d);
        if (lane == 0u) s_warp_sq[warp] = local_sq;
        __syncthreads();
        float total_sq = (lane < 8u) ? s_warp_sq[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, d);
        total_sq = __shfl_sync(0xFFFFFFFFu, total_sq, 0);
        const float rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + eps);

        float* dst_row = out_acc + static_cast<uint64_t>(tok) * H;
        if (B_exp == 1u) {
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                const uint32_t col = (bi * 8u + warp) * 128u + 4u * lane;
                float4 sc = __ldg(reinterpret_cast<const float4*>(norm_row + col));
                float4 x = x_reg[bi];
                float4 cur = *reinterpret_cast<const float4*>(dst_row + col);
                cur.x = fmaf(bf16_round_f32(x.x * rstd * sc.x), w, cur.x);
                cur.y = fmaf(bf16_round_f32(x.y * rstd * sc.y), w, cur.y);
                cur.z = fmaf(bf16_round_f32(x.z * rstd * sc.z), w, cur.z);
                cur.w = fmaf(bf16_round_f32(x.w * rstd * sc.w), w, cur.w);
                *reinterpret_cast<float4*>(dst_row + col) = cur;
            }
        } else {
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                const uint32_t col = (bi * 8u + warp) * 128u + 4u * lane;
                float4 sc = __ldg(reinterpret_cast<const float4*>(norm_row + col));
                float4 x = x_reg[bi];
                atomicAdd(dst_row + col + 0u, bf16_round_f32(x.x * rstd * sc.x) * w);
                atomicAdd(dst_row + col + 1u, bf16_round_f32(x.y * rstd * sc.y) * w);
                atomicAdd(dst_row + col + 2u, bf16_round_f32(x.z * rstd * sc.z) * w);
                atomicAdd(dst_row + col + 3u, bf16_round_f32(x.w * rstd * sc.w) * w);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void ep8_zero_f32(
    float* __restrict__ buf, uint64_t n_elems
) {
    uint64_t n4 = n_elems >> 2;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ull;
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint64_t i = idx; i < n4; i += stride) {
        reinterpret_cast<float4*>(buf)[i] = z;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void ep8_cast_accum_to_bf16(
    const float* __restrict__ out_acc,
    const uint16_t* __restrict__ shared_partial, // optional [T, H] BF16 or nullptr
    const int32_t* __restrict__ valid_tokens_ptr,
    uint16_t* __restrict__ out_bf16,
    uint32_t max_tokens,
    uint32_t H
) {
    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint64_t n4 = (static_cast<uint64_t>(n_tok) * H) >> 2;
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ull;
    for (uint64_t i = idx; i < n4; i += stride) {
        float4 v = reinterpret_cast<const float4*>(out_acc)[i];
        if (shared_partial != nullptr) {
            uint2 sp = reinterpret_cast<const uint2*>(shared_partial)[i];
            v.x += bf16_lo_to_f32(sp.x);
            v.y += bf16_hi_to_f32(sp.x);
            v.z += bf16_lo_to_f32(sp.y);
            v.w += bf16_hi_to_f32(sp.y);
        }
        reinterpret_cast<uint2*>(out_bf16)[i] = f32x4_to_bf16x4(v);
    }
}

// ============================================================================
// Section 3A: EP8 Fused Local Finalize (Token-Centric, Zero Atomics, Exact!)
//   - 1 CTA (256 th) per token t in [0..T); single pass over local_down_out[pos, H]
//   - Exact match to route_finalizer.py:_per_expert_norm_weight_sum:
//       rstd = rsqrt(mean(x^2) + eps)
//       normed = bf16_round_f32(x * rstd * expert_output_norm[e_local])
//       acc += normed * (topk_weights[t, k] * extra_scale)
//       out[t] = bf16(acc [+ shared_partial[t]])
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void ep8_local_finalize_bf16(
    const uint16_t* __restrict__ local_down_out,   // [R_cap, H] BF16 (compact sorted pos!)
    const float* __restrict__ expert_out_norm,     // [E_local, H] FP32
    const float* __restrict__ topk_weights,        // [T * top_k] FP32
    const int32_t* __restrict__ topk_ids,          // [T * top_k] int32
    const int32_t* __restrict__ global_to_local,   // [E_global] int32 or nullptr
    const int32_t* __restrict__ route_to_pos,      // [T * top_k] int32 (-1 if remote)
    const int32_t* __restrict__ valid_tokens_ptr,  // [1] or nullptr
    const uint16_t* __restrict__ shared_partial,   // [T, H] BF16 or nullptr
    uint16_t* __restrict__ out_bf16,               // [T, H] BF16
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t H,
    float eps,
    float extra_scale
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= max_tokens) return;
    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_warp_sq[8];

    const uint32_t n_bi = H >> 10;  // 8 for H=8192, 1 for H=1024
    float4 acc[8];
    #pragma unroll
    for (uint32_t bi = 0u; bi < 8u; ++bi) acc[bi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (tok < n_tok) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t ridx = tok * top_k + k;
            const int32_t pos = route_to_pos[ridx];
            if (pos < 0) continue;

            const int32_t ge = topk_ids[ridx];
            if (ge < 0) continue;
            const int32_t eid_s = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (eid_s < 0) continue;
            const uint32_t eid = static_cast<uint32_t>(eid_s);
            const float w = topk_weights[ridx] * extra_scale;

            const uint16_t* src_row = local_down_out + static_cast<uint64_t>(pos) * H;
            const float* norm_row = expert_out_norm + static_cast<uint64_t>(eid) * H;

            float4 x_reg[8];
            float local_sq = 0.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_bi) {
                    const uint32_t col = (bi * 256u + tid) * 4u;
                    uint2 xu2 = *reinterpret_cast<const uint2*>(src_row + col);
                    float4 x = make_float4(
                        bf16_lo_to_f32(xu2.x), bf16_hi_to_f32(xu2.x),
                        bf16_lo_to_f32(xu2.y), bf16_hi_to_f32(xu2.y));
                    x_reg[bi] = x;
                    local_sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, local_sq))));
                }
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, d);
            if (lane == 0u) s_warp_sq[warp] = local_sq;
            __syncthreads();
            float total_sq = (lane < 8u) ? s_warp_sq[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, d);
            total_sq = __shfl_sync(0xFFFFFFFFu, total_sq, 0);
            const float rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + eps);

            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_bi) {
                    const uint32_t col = (bi * 256u + tid) * 4u;
                    float4 sc = __ldg(reinterpret_cast<const float4*>(norm_row + col));
                    float4 x = x_reg[bi];
                    acc[bi].x = fmaf(bf16_round_f32(x.x * rstd * sc.x), w, acc[bi].x);
                    acc[bi].y = fmaf(bf16_round_f32(x.y * rstd * sc.y), w, acc[bi].y);
                    acc[bi].z = fmaf(bf16_round_f32(x.z * rstd * sc.z), w, acc[bi].z);
                    acc[bi].w = fmaf(bf16_round_f32(x.w * rstd * sc.w), w, acc[bi].w);
                }
            }
            __syncthreads();
        }
    }

    uint16_t* dst_row = out_bf16 + static_cast<uint64_t>(tok) * H;
    if (shared_partial != nullptr && tok < n_tok) {
        const uint16_t* sp_row = shared_partial + static_cast<uint64_t>(tok) * H;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            if (bi < n_bi) {
                const uint32_t col = (bi * 256u + tid) * 4u;
                uint2 sp = *reinterpret_cast<const uint2*>(sp_row + col);
                acc[bi].x += bf16_lo_to_f32(sp.x);
                acc[bi].y += bf16_hi_to_f32(sp.x);
                acc[bi].z += bf16_lo_to_f32(sp.y);
                acc[bi].w += bf16_hi_to_f32(sp.y);
                *reinterpret_cast<uint2*>(dst_row + col) = f32x4_to_bf16x4(acc[bi]);
            }
        }
    } else {
        #pragma unroll
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            if (bi < n_bi) {
                const uint32_t col = (bi * 256u + tid) * 4u;
                *reinterpret_cast<uint2*>(dst_row + col) = f32x4_to_bf16x4(acc[bi]);
            }
        }
    }
}

// ============================================================================
// Section 3B: EP8 Decode Kernels (T = 1, 9, 18, 36, 72, 144; I_full = 4096!)
//   - Bank-free uint32_t sm_lut[2048] (8 KiB)
//   - Up: BM=16, BR_PER_CTA in {1, 2, 4}, USE_KSPLIT in {false, true}
//   - Down (NEW for I_full=4096, n_bc=32!):
//       * Fast nb==1 chunked-8 path (1 barrier per 8 bc blocks, direct FMA!)
//       * Full USE_KSPLIT support + ep8_dec_down_sk_epilogue (saturates 114 SMs at T=1!)
//       * Coarsened BR_PER_CTA in {1, 2, 4} for multi-row nb >= 2!
// ============================================================================
union Ep8DecSmBuf16 {
    __half a[16 * 136]; // 4352 B
    float  out[16 * 128]; // 8192 B
};

template <uint32_t BR_PER_CTA, bool USE_KSPLIT>
__device__ __forceinline__ void ep8_dec_up_bm16_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_up,
    const __half* __restrict__ su_up,
    const __half* __restrict__ sv_up,
    const __half* __restrict__ su_down,
    const uint16_t* __restrict__ lut_fp16,
    const uint16_t* __restrict__ X_bf16,
    const int32_t* __restrict__ sorted_tok_ids,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    __half* __restrict__ act_rot,
    float* __restrict__ act_bc_scale,
    float* __restrict__ sk_partials,
    uint32_t H,
    uint32_t I_full,
    uint32_t max_routes,
    uint32_t ksplit
) {
    const uint32_t task_idx = USE_KSPLIT ? blockIdx.z : blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t n_br = I_full >> 7;
    const uint32_t br_base = blockIdx.x * BR_PER_CTA;
    if (br_base >= n_br) return;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;
    const uint32_t kp = USE_KSPLIT ? blockIdx.y : 0u;

    const uint32_t n_bc = H >> 7;
    const uint32_t chunk = USE_KSPLIT ? ((n_bc + ksplit - 1u) / ksplit) : n_bc;
    const uint32_t bc0 = USE_KSPLIT ? (kp * chunk) : 0u;
    const uint32_t bc1 = USE_KSPLIT ? ((bc0 + chunk < n_bc) ? (bc0 + chunk) : n_bc) : n_bc;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint32_t sm_lut[2048];
    __shared__ Ep8DecSmBuf16 sm_buf;
    __shared__ int32_t sm_tok[16];
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = static_cast<uint32_t>(lut_fp16[i]);
    if (tid < nb) sm_tok[tid] = sorted_tok_ids[start + tid];
    __syncthreads();

    const uint64_t br_w_stride = static_cast<uint64_t>(n_bc) * BLK_WORDS;
    const uint64_t up_words = static_cast<uint64_t>(n_br) * br_w_stride;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_base0 = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words))
        + static_cast<uint64_t>(br_base) * br_w_stride;
    const __half* su_ptr = su_up + static_cast<uint64_t>(eid) * H;

    if (nb == 1u) {
        const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(sm_tok[0]) * H;
        float acc_lo[BR_PER_CTA], acc_hi[BR_PER_CTA];
        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) { acc_lo[db] = 0.0f; acc_hi[db] = 0.0f; }

        for (uint32_t bc_blk = bc0; bc_blk < bc1; bc_blk += 8u) {
            const uint32_t chunk_n = (bc1 - bc_blk < 8u) ? (bc1 - bc_blk) : 8u;
            if (warp < chunk_n) {
                const uint32_t c0 = (bc_blk + warp) * 128u;
                uint2 x_u2  = __ldg(reinterpret_cast<const uint2*>(x_row + c0 + 4u * lane));
                uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
                float2 su01 = __half22float2(u32_to_h2(su_u2.x));
                float2 su23 = __half22float2(u32_to_h2(su_u2.y));
                float4 v = make_float4(
                    bf16_lo_to_f32(x_u2.x) * su01.x, bf16_hi_to_f32(x_u2.x) * su01.y,
                    bf16_lo_to_f32(x_u2.y) * su23.x, bf16_hi_to_f32(x_u2.y) * su23.y);
                tfq5_fwht128_contig4(v, lane);
                *reinterpret_cast<uint2*>(sm_buf.a + warp * 128u + 4u * lane) = f32x4_to_h2x2_sat(v);
            }
            const uint32_t* tw_first = W_base0 + static_cast<uint64_t>(bc_blk) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
            uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_first + lane) : 0u;
            __syncthreads();

            #pragma unroll
            for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
                const uint32_t br = br_base + db;
                if (br >= n_br) break;
                const uint32_t* W_rb = W_base0 + static_cast<uint64_t>(db) * br_w_stride;
                const __half* sc_row = sc_up + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;
                for (uint32_t bi = 0u; bi < chunk_n; ++bi) {
                    const uint32_t bc = bc_blk + bi;
                    const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
                    const uint32_t* sm_x_h2 = reinterpret_cast<const uint32_t*>(sm_buf.a + bi * 128u);
                    float blk_lo = 0.0f, blk_hi = 0.0f;
                    #pragma unroll
                    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                        uint32_t w_next = 0u;
                        if (lane < 24u) {
                            if (tc8 + 1u < 8u) {
                                w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
                            } else if (bi + 1u < chunk_n) {
                                w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(BLK_WORDS) + lane);
                            } else if (db + 1u < BR_PER_CTA && (br + 1u) < n_br) {
                                w_next = ld_cs_u32(W_rb + br_w_stride + static_cast<uint64_t>(bc_blk) * BLK_WORDS
                                                   + static_cast<uint64_t>(warp) * TW + lane);
                            }
                        }
                        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                        tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                        float2 x0 = __half22float2(u32_to_h2(sm_x_h2[tc8 * 8u + t]));
                        float2 x1 = __half22float2(u32_to_h2(sm_x_h2[tc8 * 8u + 4u + t]));
                        float2 w0 = __half22float2(u32_to_h2(b0_lo));
                        float2 w1 = __half22float2(u32_to_h2(b1_lo));
                        float2 w2 = __half22float2(u32_to_h2(b0_hi));
                        float2 w3 = __half22float2(u32_to_h2(b1_hi));
                        blk_lo = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, blk_lo))));
                        blk_hi = fmaf(w2.x, x0.x, fmaf(w2.y, x0.y, fmaf(w3.x, x1.x, fmaf(w3.y, x1.y, blk_hi))));
                        w_cur = w_next;
                    }
                    const float fsc = __half2float(__ldg(&sc_row[bc]));
                    acc_lo[db] = fmaf(blk_lo, fsc, acc_lo[db]);
                    acc_hi[db] = fmaf(blk_hi, fsc, acc_hi[db]);
                }
            }
            if (bc_blk + 8u < bc1) __syncthreads();
        }
        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            acc_lo[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[db], 1);
            acc_lo[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[db], 2);
            acc_hi[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[db], 1);
            acc_hi[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[db], 2);
        }
        if constexpr (USE_KSPLIT) {
            if (t == 0u) {
                float* base_yr = sk_partials + static_cast<uint64_t>(kp) * max_routes * I_full
                                 + static_cast<uint64_t>(start) * I_full + warp * 16u + g;
                #pragma unroll
                for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
                    const uint32_t br = br_base + db;
                    if (br < n_br) {
                        base_yr[br * 128u + 0u] = acc_lo[db];
                        base_yr[br * 128u + 8u] = acc_hi[db];
                    }
                }
            }
            return;
        } else {
            __syncthreads();
            if (t == 0u) {
                #pragma unroll
                for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
                    if (br_base + db < n_br) {
                        sm_buf.out[db * 128u + warp * 16u + g]      = acc_lo[db];
                        sm_buf.out[db * 128u + warp * 16u + g + 8u] = acc_hi[db];
                    }
                }
            }
            __syncthreads();
            if (warp < BR_PER_CTA) {
                const uint32_t br = br_base + warp;
                if (br < n_br) {
                    const uint32_t r0 = br * 128u;
                    uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_up   + static_cast<uint64_t>(eid) * I_full + r0 + 4u * lane));
                    uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_down + static_cast<uint64_t>(eid) * I_full + r0 + 4u * lane));
                    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));
                    float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x)), dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
                    float4 v = *reinterpret_cast<const float4*>(sm_buf.out + warp * 128u + 4u * lane);
                    tfq5_fwht128_contig4(v, lane);
                    float u0 = fmaxf(v.x * sv01.x, 0.0f), u1 = fmaxf(v.y * sv01.y, 0.0f);
                    float u2 = fmaxf(v.z * sv23.x, 0.0f), u3 = fmaxf(v.w * sv23.y, 0.0f);
                    float4 z = make_float4(
                        bf16_round_f32(u0 * u0) * dsu01.x, bf16_round_f32(u1 * u1) * dsu01.y,
                        bf16_round_f32(u2 * u2) * dsu23.x, bf16_round_f32(u3 * u3) * dsu23.y);
                    tfq5_fwht128_contig4(z, lane);
                    float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                    #pragma unroll
                    for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                    const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
                    const float inv_s = 1.0f / s_bc;
                    __half* dst = act_rot + static_cast<uint64_t>(start) * I_full + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                    if (lane == 0u) act_bc_scale[static_cast<uint64_t>(start) * n_br + br] = s_bc;
                }
            }
            return;
        }
    }

    // Multi-row MMA path (nb >= 2, BM = 16)
    float acc[BR_PER_CTA][8];
    #pragma unroll
    for (uint32_t db = 0u; db < BR_PER_CTA; ++db)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[db][i] = 0.0f;

    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        const uint32_t c0 = bc * 128u;
        uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_ptr + c0 + 4u * lane));
        float2 su01 = __half22float2(u32_to_h2(su_u2.x)), su23 = __half22float2(u32_to_h2(su_u2.y));
        for (uint32_t m = warp; m < nb; m += 8u) {
            uint2 x_u2 = __ldg(reinterpret_cast<const uint2*>(X_bf16 + static_cast<uint64_t>(sm_tok[m]) * H + c0 + 4u * lane));
            float4 v = make_float4(
                bf16_lo_to_f32(x_u2.x) * su01.x, bf16_hi_to_f32(x_u2.x) * su01.y,
                bf16_lo_to_f32(x_u2.y) * su23.x, bf16_hi_to_f32(x_u2.y) * su23.y);
            tfq5_fwht128_contig4(v, lane);
            *reinterpret_cast<uint2*>(sm_buf.a + m * 136u + 4u * lane) = f32x4_to_h2x2_sat(v);
        }
        const uint32_t* tw_bc0 = W_base0 + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
        uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_bc0 + lane) : 0u;
        __syncthreads();

        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            const uint32_t br = br_base + db;
            if (br >= n_br) break;
            const uint32_t* tw_base = tw_bc0 + static_cast<uint64_t>(db) * br_w_stride;
            float b0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t w_next = 0u;
                if (lane < 24u) {
                    if (tc8 + 1u < 8u) w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
                    else if (db + 1u < BR_PER_CTA && (br + 1u) < n_br) w_next = ld_cs_u32(tw_base + br_w_stride + lane);
                }
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                tfq5_mma_f16_16x16x16_smem(b0, sm_buf.a, 136u, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
                w_cur = w_next;
            }
            const float fsc = __half2float(__ldg(&sc_up[(static_cast<uint64_t>(eid) * n_br + br) * n_bc + bc]));
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[db][i] = fmaf(b0[i], fsc, acc[db][i]);
        }
        if (!USE_KSPLIT || (bc + 1u < bc1)) __syncthreads();
    }

    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;
    if constexpr (USE_KSPLIT) {
        float* plane = sk_partials + static_cast<uint64_t>(kp) * max_routes * I_full;
        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            const uint32_t br = br_base + db;
            if (br >= n_br) break;
            const uint32_t r0 = br * 128u;
            if (r_lo < nb) {
                float* p = plane + static_cast<uint64_t>(start + r_lo) * I_full + r0;
                p[c_lo + 0u] = acc[db][0]; p[c_lo + 1u] = acc[db][1];
                p[c_hi + 0u] = acc[db][4]; p[c_hi + 1u] = acc[db][5];
            }
            if (r_hi < nb) {
                float* p = plane + static_cast<uint64_t>(start + r_hi) * I_full + r0;
                p[c_lo + 0u] = acc[db][2]; p[c_lo + 1u] = acc[db][3];
                p[c_hi + 0u] = acc[db][6]; p[c_hi + 1u] = acc[db][7];
            }
        }
    } else {
        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            const uint32_t br = br_base + db;
            if (br >= n_br) break;
            const uint32_t r0 = br * 128u;
            uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_up   + static_cast<uint64_t>(eid) * I_full + r0 + 4u * lane));
            uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_down + static_cast<uint64_t>(eid) * I_full + r0 + 4u * lane));
            float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));
            float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x)), dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
            if (r_lo < nb) {
                float* p = sm_buf.out + r_lo * 128u;
                p[c_lo + 0u] = acc[db][0]; p[c_lo + 1u] = acc[db][1];
                p[c_hi + 0u] = acc[db][4]; p[c_hi + 1u] = acc[db][5];
            }
            if (r_hi < nb) {
                float* p = sm_buf.out + r_hi * 128u;
                p[c_lo + 0u] = acc[db][2]; p[c_lo + 1u] = acc[db][3];
                p[c_hi + 0u] = acc[db][6]; p[c_hi + 1u] = acc[db][7];
            }
            __syncthreads();
            for (uint32_t r_p = warp; r_p < nb; r_p += 8u) {
                float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                float u0 = fmaxf(v.x * sv01.x, 0.0f), u1 = fmaxf(v.y * sv01.y, 0.0f);
                float u2 = fmaxf(v.z * sv23.x, 0.0f), u3 = fmaxf(v.w * sv23.y, 0.0f);
                float4 z = make_float4(
                    bf16_round_f32(u0 * u0) * dsu01.x, bf16_round_f32(u1 * u1) * dsu01.y,
                    bf16_round_f32(u2 * u2) * dsu23.x, bf16_round_f32(u3 * u3) * dsu23.y);
                tfq5_fwht128_contig4(z, lane);
                float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
                const float inv_s = 1.0f / s_bc;
                const uint32_t pos = start + r_p;
                __half* dst = act_rot + static_cast<uint64_t>(pos) * I_full + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                    make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
            }
            __syncthreads();
        }
    }
}

#define DEFINE_DEC_UP(NAME, BR, SK, MIN_B) \
extern "C" __global__ __launch_bounds__(256, MIN_B) void NAME( \
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed, \
    const __half* sc_up, const __half* su_up, const __half* sv_up, const __half* su_down, \
    const uint16_t* lut_fp16, const uint16_t* X_bf16, const int32_t* sorted_tok_ids, \
    const ErgoTask* tasks, const uint32_t* num_tasks, __half* act_rot, float* act_bc_scale, \
    float* sk_partials, uint32_t H, uint32_t I_full, uint32_t max_routes, uint32_t ksplit \
) { \
    ep8_dec_up_bm16_impl<BR, SK>( \
        vram_W_packed, host_W_packed, sc_up, su_up, sv_up, su_down, lut_fp16, X_bf16, \
        sorted_tok_ids, tasks, num_tasks, act_rot, act_bc_scale, sk_partials, H, I_full, max_routes, ksplit); \
}

DEFINE_DEC_UP(ep8_dec_up_bm16_br1,    1, false, 3)
DEFINE_DEC_UP(ep8_dec_up_bm16_br1_sk, 1, true,  3)
DEFINE_DEC_UP(ep8_dec_up_bm16_br2,    2, false, 2)
DEFINE_DEC_UP(ep8_dec_up_bm16_br2_sk, 2, true,  2)
DEFINE_DEC_UP(ep8_dec_up_bm16_br4,    4, false, 2)
DEFINE_DEC_UP(ep8_dec_up_bm16_br4_sk, 4, true,  1)

extern "C" __global__ void ep8_dec_up_sk_epilogue(
    const float* __restrict__ sk_partials,
    const __half* __restrict__ sv_up,
    const __half* __restrict__ su_down,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    __half* __restrict__ act_rot,
    float* __restrict__ act_bc_scale,
    uint32_t I_full,
    uint32_t max_routes,
    uint32_t ksplit
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const ErgoTask task = tasks[task_idx];
    const uint32_t warp = threadIdx.x >> 5;
    if (warp >= task.count) return;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t eid = task.expert_id;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = I_full >> 7;
    const uint32_t r0 = br * 128u;

    uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_up   + static_cast<uint64_t>(eid) * I_full + r0 + 4u * lane));
    uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_down + static_cast<uint64_t>(eid) * I_full + r0 + 4u * lane));
    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x)), dsu23 = __half22float2(u32_to_h2(dsu_u2.y));

    const uint64_t plane_elems = static_cast<uint64_t>(max_routes) * I_full;
    for (uint32_t m = warp; m < task.count; m += n_warps) {
        const uint32_t pos = task.start + m;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t kp = 0u; kp < ksplit; ++kp) {
            float4 pv = *reinterpret_cast<const float4*>(
                sk_partials + static_cast<uint64_t>(kp) * plane_elems + static_cast<uint64_t>(pos) * I_full + r0 + 4u * lane);
            v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
        }
        tfq5_fwht128_contig4(v, lane);
        float u0 = fmaxf(v.x * sv01.x, 0.0f), u1 = fmaxf(v.y * sv01.y, 0.0f);
        float u2 = fmaxf(v.z * sv23.x, 0.0f), u3 = fmaxf(v.w * sv23.y, 0.0f);
        float4 z = make_float4(
            bf16_round_f32(u0 * u0) * dsu01.x, bf16_round_f32(u1 * u1) * dsu01.y,
            bf16_round_f32(u2 * u2) * dsu23.x, bf16_round_f32(u3 * u3) * dsu23.y);
        tfq5_fwht128_contig4(z, lane);
        float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
        const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
        const float inv_s = 1.0f / s_bc;
        __half* dst = act_rot + static_cast<uint64_t>(pos) * I_full + r0;
        *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
            make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
        if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
    }
}

// Brand-new EP8 Decode Down (I_full = 4096, n_bc = 32): fast nb==1 chunked-8 + ksplit + multi-BR!
template <uint32_t BR_PER_CTA, bool USE_KSPLIT>
__device__ __forceinline__ void ep8_dec_down_bm16_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_down,
    const __half* __restrict__ sv_down,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ act_rot,
    const float* __restrict__ act_bc_scale,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    uint16_t* __restrict__ local_down_out,
    float* __restrict__ sk_partials,
    uint32_t H,
    uint32_t I_full,
    uint32_t max_routes,
    uint32_t ksplit
) {
    const uint32_t task_idx = USE_KSPLIT ? blockIdx.z : blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t n_br = H >> 7;
    const uint32_t br_base = blockIdx.x * BR_PER_CTA;
    if (br_base >= n_br) return;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;
    const uint32_t kp = USE_KSPLIT ? blockIdx.y : 0u;

    const uint32_t n_bc = I_full >> 7;
    const uint32_t chunk = USE_KSPLIT ? ((n_bc + ksplit - 1u) / ksplit) : n_bc;
    const uint32_t bc0 = USE_KSPLIT ? (kp * chunk) : 0u;
    const uint32_t bc1 = USE_KSPLIT ? ((bc0 + chunk < n_bc) ? (bc0 + chunk) : n_bc) : n_bc;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint32_t sm_lut[2048];
    __shared__ Ep8DecSmBuf16 sm_buf;
    __shared__ float sm_sc[16];
    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = static_cast<uint32_t>(lut_fp16[i]);
    __syncthreads();

    const uint64_t br_w_stride = static_cast<uint64_t>(n_bc) * BLK_WORDS;
    const uint64_t up_words = static_cast<uint64_t>(n_br) * br_w_stride;
    const uint64_t slab_words = up_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_base0 = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words))
        + up_words + static_cast<uint64_t>(br_base) * br_w_stride;

    // Fast nb == 1 path: 8-warp parallel load of <= 8 bc blocks into sm_buf.a (only 1 barrier per 8 bc!)
    if (nb == 1u) {
        const __half* act_row = act_rot + static_cast<uint64_t>(start) * I_full;
        const float* asc_row = act_bc_scale + static_cast<uint64_t>(start) * n_bc;
        float acc_lo[BR_PER_CTA], acc_hi[BR_PER_CTA];
        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) { acc_lo[db] = 0.0f; acc_hi[db] = 0.0f; }

        for (uint32_t bc_blk = bc0; bc_blk < bc1; bc_blk += 8u) {
            const uint32_t chunk_n = (bc1 - bc_blk < 8u) ? (bc1 - bc_blk) : 8u;
            if (warp < chunk_n) {
                const uint32_t c0 = (bc_blk + warp) * 128u;
                *reinterpret_cast<uint2*>(sm_buf.a + warp * 128u + 4u * lane) =
                    __ldg(reinterpret_cast<const uint2*>(act_row + c0 + 4u * lane));
                if (lane == 0u) sm_sc[warp] = __ldg(&asc_row[bc_blk + warp]);
            }
            const uint32_t* tw_first = W_base0 + static_cast<uint64_t>(bc_blk) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
            uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_first + lane) : 0u;
            __syncthreads();

            #pragma unroll
            for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
                const uint32_t br = br_base + db;
                if (br >= n_br) break;
                const uint32_t* W_rb = W_base0 + static_cast<uint64_t>(db) * br_w_stride;
                const __half* sc_row = sc_down + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;
                for (uint32_t bi = 0u; bi < chunk_n; ++bi) {
                    const uint32_t bc = bc_blk + bi;
                    const uint32_t* tw_base = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
                    const uint32_t* sm_x_h2 = reinterpret_cast<const uint32_t*>(sm_buf.a + bi * 128u);
                    float blk_lo = 0.0f, blk_hi = 0.0f;
                    #pragma unroll
                    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                        uint32_t w_next = 0u;
                        if (lane < 24u) {
                            if (tc8 + 1u < 8u) {
                                w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
                            } else if (bi + 1u < chunk_n) {
                                w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(BLK_WORDS) + lane);
                            } else if (db + 1u < BR_PER_CTA && (br + 1u) < n_br) {
                                w_next = ld_cs_u32(W_rb + br_w_stride + static_cast<uint64_t>(bc_blk) * BLK_WORDS
                                                   + static_cast<uint64_t>(warp) * TW + lane);
                            }
                        }
                        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                        tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                        float2 x0 = __half22float2(u32_to_h2(sm_x_h2[tc8 * 8u + t]));
                        float2 x1 = __half22float2(u32_to_h2(sm_x_h2[tc8 * 8u + 4u + t]));
                        float2 w0 = __half22float2(u32_to_h2(b0_lo));
                        float2 w1 = __half22float2(u32_to_h2(b1_lo));
                        float2 w2 = __half22float2(u32_to_h2(b0_hi));
                        float2 w3 = __half22float2(u32_to_h2(b1_hi));
                        blk_lo = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, blk_lo))));
                        blk_hi = fmaf(w2.x, x0.x, fmaf(w2.y, x0.y, fmaf(w3.x, x1.x, fmaf(w3.y, x1.y, blk_hi))));
                        w_cur = w_next;
                    }
                    const float fsc = __half2float(__ldg(&sc_row[bc])) * sm_sc[bi];
                    acc_lo[db] = fmaf(blk_lo, fsc, acc_lo[db]);
                    acc_hi[db] = fmaf(blk_hi, fsc, acc_hi[db]);
                }
            }
            if (bc_blk + 8u < bc1) __syncthreads();
        }
        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            acc_lo[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[db], 1);
            acc_lo[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_lo[db], 2);
            acc_hi[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[db], 1);
            acc_hi[db] += __shfl_xor_sync(0xFFFFFFFFu, acc_hi[db], 2);
        }
        if constexpr (USE_KSPLIT) {
            if (t == 0u) {
                float* base_yr = sk_partials + static_cast<uint64_t>(kp) * max_routes * H
                                 + static_cast<uint64_t>(start) * H + warp * 16u + g;
                #pragma unroll
                for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
                    const uint32_t br = br_base + db;
                    if (br < n_br) {
                        base_yr[br * 128u + 0u] = acc_lo[db];
                        base_yr[br * 128u + 8u] = acc_hi[db];
                    }
                }
            }
            return;
        } else {
            __syncthreads();
            if (t == 0u) {
                #pragma unroll
                for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
                    if (br_base + db < n_br) {
                        sm_buf.out[db * 128u + warp * 16u + g]      = acc_lo[db];
                        sm_buf.out[db * 128u + warp * 16u + g + 8u] = acc_hi[db];
                    }
                }
            }
            __syncthreads();
            if (warp < BR_PER_CTA) {
                const uint32_t br = br_base + warp;
                if (br < n_br) {
                    const uint32_t r0 = br * 128u;
                    uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_down + static_cast<uint64_t>(eid) * H + r0 + 4u * lane));
                    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));
                    float4 v = *reinterpret_cast<const float4*>(sm_buf.out + warp * 128u + 4u * lane);
                    tfq5_fwht128_contig4(v, lane);
                    uint16_t* dst = local_down_out + static_cast<uint64_t>(start) * H + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                        make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
                }
            }
            return;
        }
    }

    // Multi-row MMA path (nb >= 2, BM = 16, streaming over bc0..bc1)
    float acc[BR_PER_CTA][8];
    #pragma unroll
    for (uint32_t db = 0u; db < BR_PER_CTA; ++db)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[db][i] = 0.0f;

    const uint32_t r_lo = g, r_hi = g + 8u;
    const uint32_t total_u4 = nb * 16u;

    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        if (tid < 16u) {
            sm_sc[tid] = (tid < nb)
                ? __ldg(&act_bc_scale[static_cast<uint64_t>(start + tid) * n_bc + bc]) : 1.0f;
        }
        for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
            uint32_t rl = idx >> 4, cl = (idx & 15u) << 3;
            uint4 xv = *reinterpret_cast<const uint4*>(
                act_rot + static_cast<uint64_t>(start + rl) * I_full + bc * 128u + cl);
            *reinterpret_cast<uint4*>(sm_buf.a + rl * 136u + cl) = xv;
        }
        const uint32_t* tw_bc0 = W_base0 + static_cast<uint64_t>(bc) * BLK_WORDS + static_cast<uint64_t>(warp) * TW;
        uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_bc0 + lane) : 0u;
        __syncthreads();

        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            const uint32_t br = br_base + db;
            if (br >= n_br) break;
            const uint32_t* tw_base = tw_bc0 + static_cast<uint64_t>(db) * br_w_stride;
            float b0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t w_next = 0u;
                if (lane < 24u) {
                    if (tc8 + 1u < 8u) w_next = ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane);
                    else if (db + 1u < BR_PER_CTA && (br + 1u) < n_br) w_next = ld_cs_u32(tw_base + br_w_stride + lane);
                }
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                tfq5_mma_f16_16x16x16_smem(b0, sm_buf.a, 136u, tc8 * 16u, b0_lo, b1_lo, b0_hi, b1_hi, lane);
                w_cur = w_next;
            }
            const float fsc = __half2float(__ldg(&sc_down[(static_cast<uint64_t>(eid) * n_br + br) * n_bc + bc]));
            const float s_lo = fsc * sm_sc[r_lo];
            const float s_hi = fsc * sm_sc[r_hi];
            acc[db][0] = fmaf(b0[0], s_lo, acc[db][0]); acc[db][1] = fmaf(b0[1], s_lo, acc[db][1]);
            acc[db][2] = fmaf(b0[2], s_hi, acc[db][2]); acc[db][3] = fmaf(b0[3], s_hi, acc[db][3]);
            acc[db][4] = fmaf(b0[4], s_lo, acc[db][4]); acc[db][5] = fmaf(b0[5], s_lo, acc[db][5]);
            acc[db][6] = fmaf(b0[6], s_hi, acc[db][6]); acc[db][7] = fmaf(b0[7], s_hi, acc[db][7]);
        }
        if (!USE_KSPLIT || (bc + 1u < bc1)) __syncthreads();
    }

    const uint32_t c_lo = warp * 16u + (t << 1), c_hi = c_lo + 8u;
    if constexpr (USE_KSPLIT) {
        float* plane = sk_partials + static_cast<uint64_t>(kp) * max_routes * H;
        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            const uint32_t br = br_base + db;
            if (br >= n_br) break;
            const uint32_t r0 = br * 128u;
            if (r_lo < nb) {
                float* p = plane + static_cast<uint64_t>(start + r_lo) * H + r0;
                p[c_lo + 0u] = acc[db][0]; p[c_lo + 1u] = acc[db][1];
                p[c_hi + 0u] = acc[db][4]; p[c_hi + 1u] = acc[db][5];
            }
            if (r_hi < nb) {
                float* p = plane + static_cast<uint64_t>(start + r_hi) * H + r0;
                p[c_lo + 0u] = acc[db][2]; p[c_lo + 1u] = acc[db][3];
                p[c_hi + 0u] = acc[db][6]; p[c_hi + 1u] = acc[db][7];
            }
        }
    } else {
        #pragma unroll
        for (uint32_t db = 0u; db < BR_PER_CTA; ++db) {
            const uint32_t br = br_base + db;
            if (br >= n_br) break;
            const uint32_t r0 = br * 128u;
            uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_down + static_cast<uint64_t>(eid) * H + r0 + 4u * lane));
            float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));
            if (r_lo < nb) {
                float* p = sm_buf.out + r_lo * 128u;
                p[c_lo + 0u] = acc[db][0]; p[c_lo + 1u] = acc[db][1];
                p[c_hi + 0u] = acc[db][4]; p[c_hi + 1u] = acc[db][5];
            }
            if (r_hi < nb) {
                float* p = sm_buf.out + r_hi * 128u;
                p[c_lo + 0u] = acc[db][2]; p[c_lo + 1u] = acc[db][3];
                p[c_hi + 0u] = acc[db][6]; p[c_hi + 1u] = acc[db][7];
            }
            __syncthreads();
            for (uint32_t r_p = warp; r_p < nb; r_p += 8u) {
                float4 v = *reinterpret_cast<const float4*>(sm_buf.out + r_p * 128u + 4u * lane);
                tfq5_fwht128_contig4(v, lane);
                uint16_t* dst = local_down_out + static_cast<uint64_t>(start + r_p) * H + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            }
            __syncthreads();
        }
    }
}

#define DEFINE_DEC_DOWN(NAME, BR, SK, MIN_B) \
extern "C" __global__ __launch_bounds__(256, MIN_B) void NAME( \
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed, \
    const __half* sc_down, const __half* sv_down, const uint16_t* lut_fp16, \
    const __half* act_rot, const float* act_bc_scale, \
    const ErgoTask* tasks, const uint32_t* num_tasks, \
    uint16_t* local_down_out, float* sk_partials, \
    uint32_t H, uint32_t I_full, uint32_t max_routes, uint32_t ksplit \
) { \
    ep8_dec_down_bm16_impl<BR, SK>( \
        vram_W_packed, host_W_packed, sc_down, sv_down, lut_fp16, act_rot, act_bc_scale, \
        tasks, num_tasks, local_down_out, sk_partials, H, I_full, max_routes, ksplit); \
}

DEFINE_DEC_DOWN(ep8_dec_down_bm16_br1,    1, false, 3)
DEFINE_DEC_DOWN(ep8_dec_down_bm16_br1_sk, 1, true,  3)
DEFINE_DEC_DOWN(ep8_dec_down_bm16_br2,    2, false, 2)
DEFINE_DEC_DOWN(ep8_dec_down_bm16_br2_sk, 2, true,  2)
DEFINE_DEC_DOWN(ep8_dec_down_bm16_br4,    4, false, 2)

extern "C" __global__ void ep8_dec_down_sk_epilogue(
    const float* __restrict__ sk_partials,
    const __half* __restrict__ sv_down,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    uint16_t* __restrict__ local_down_out,
    uint32_t H,
    uint32_t max_routes,
    uint32_t ksplit
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const ErgoTask task = tasks[task_idx];
    const uint32_t warp = threadIdx.x >> 5;
    if (warp >= task.count) return;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t eid = task.expert_id;
    const uint32_t br = blockIdx.x;
    const uint32_t r0 = br * 128u;

    uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_down + static_cast<uint64_t>(eid) * H + r0 + 4u * lane));
    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));

    const uint64_t plane_elems = static_cast<uint64_t>(max_routes) * H;
    for (uint32_t m = warp; m < task.count; m += n_warps) {
        const uint32_t pos = task.start + m;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t kp = 0u; kp < ksplit; ++kp) {
            float4 pv = *reinterpret_cast<const float4*>(
                sk_partials + static_cast<uint64_t>(kp) * plane_elems + static_cast<uint64_t>(pos) * H + r0 + 4u * lane);
            v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
        }
        tfq5_fwht128_contig4(v, lane);
        uint16_t* dst = local_down_out + static_cast<uint64_t>(pos) * H + r0;
        *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
            make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
    }
}


// ============================================================================
// Section 4: Wave-5 v2 Championship Upgrades
//   - Engine B-v2:
//       * Persistent sm_lut-once bank-free dequant (e4m3 & 32-MiB half-matrix fp16)
//       * High-AI BM=128 x BN=128 (512 th, 4x4 warps) 2-stage 1-barrier cp.async +
//         register-pipelined ldmatrix.x4 + DYNAMIC DEVICE-SIDE SPLIT-K TC GEMMs
//         (FP8 m16n8k32 AI=128 FLOPs/B, FP16 m16n8k16 AI=64 FLOPs/B)!
//   - Engine A-v2:
//       * Pre-rotated A + cp.async + BM=256 (decode each TFQ5 128x128 block ONCE
//         across up to 256 rows -> ZERO tail-task re-decoding at T=4096/8192!)
// ============================================================================

// Persistent bank-free TFQ5 E4M3 dequant: loads sm_lut ONCE per CTA (456 CTAs),
// supports optional row-block slice [br0 .. br0 + n_br_slice) for L2-resident tiling!
extern "C" __global__ __launch_bounds__(256, 4) void ep8_tfq5_dequant_e4m3_v2(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const int32_t* __restrict__ expert_to_slot,
    const uint32_t* __restrict__ d_counts,
    const uint8_t* __restrict__ lut_e4m3,
    uint8_t* __restrict__ W_dq,       // [N_slice, K] row-major e4m3
    uint32_t eid,
    uint32_t is_down,
    uint32_t N_full,
    uint32_t K,
    uint32_t br0,
    uint32_t n_br_slice
) {
    if (d_counts != nullptr && d_counts[eid] == 0u) return;

    const uint32_t n_br_full = N_full >> 7;
    const uint32_t n_bc = K >> 7;
    const uint32_t total_blks = n_br_slice * n_bc;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint32_t sm_lut[2048];      // 8 KiB bank-free (loaded ONCE!)
    __shared__ uint8_t  sm_tile[128 * 128]; // 16 KiB XOR-swizzled -> 24 KiB total = 4 CTAs/SM!

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = static_cast<uint32_t>(lut_e4m3[i]);
    __syncthreads();

    const int32_t slot = (expert_to_slot != nullptr) ? expert_to_slot[eid] : static_cast<int32_t>(eid);
    const uint64_t mat_words = static_cast<uint64_t>(n_br_full) * n_bc * BLK_WORDS;
    const uint64_t slab_words = mat_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_mat = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words)) + (is_down ? mat_words : 0ull);

    const uint32_t r_lo = warp * 16u + g;
    const uint32_t r_hi = r_lo + 8u;
    const uint32_t row_in_blk = tid >> 3;
    const uint32_t chunk = tid & 7u;

    for (uint32_t blk_l = blockIdx.x; blk_l < total_blks; blk_l += gridDim.x) {
        const uint32_t br_l = blk_l / n_bc;
        const uint32_t bc = blk_l - br_l * n_bc;
        const uint32_t br = br0 + br_l;
        const uint32_t* tw_base = W_mat + static_cast<uint64_t>(br * n_bc + bc) * BLK_WORDS
                                + static_cast<uint64_t>(warp) * TW;

        uint32_t w_cur = (lane < 24u) ? ld_cs_u32(tw_base + lane) : 0u;
        #pragma unroll
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            uint32_t w_nxt = (tc8 + 1u < 8u && lane < 24u)
                ? ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc8 + 1u)) * TW + lane) : 0u;
            uint32_t b_lo, b_hi;
            tfq5_decode_b_e4m3_contig4(w_cur, sm_lut, lane, b_lo, b_hi);
            const uint32_t c_lo = tc8 ^ (r_lo & 7u);
            const uint32_t c_hi = tc8 ^ (r_hi & 7u);
            *reinterpret_cast<uint32_t*>(sm_tile + r_lo * 128u + c_lo * 16u + t * 4u) = b_lo;
            *reinterpret_cast<uint32_t*>(sm_tile + r_hi * 128u + c_hi * 16u + t * 4u) = b_hi;
            w_cur = w_nxt;
        }
        __syncthreads();

        uint8_t* dst_base = W_dq + static_cast<uint64_t>(br_l * 128u) * K + bc * 128u;
        #pragma unroll
        for (uint32_t r_step = 0u; r_step < 128u; r_step += 32u) {
            const uint32_t r = r_step + row_in_blk;
            const uint32_t c_swiz = chunk ^ (r & 7u);
            uint4 v = *reinterpret_cast<const uint4*>(sm_tile + r * 128u + c_swiz * 16u);
            st_wb_u4(reinterpret_cast<uint4*>(dst_base + static_cast<uint64_t>(r) * K + chunk * 16u), v);
        }
        __syncthreads();
    }
}

// Persistent bank-free TFQ5 FP16 dequant (24 KiB SMEM -> 4 CTAs/SM!, half-matrix 32 MiB L2-hot!)
extern "C" __global__ __launch_bounds__(256, 4) void ep8_tfq5_dequant_fp16_v2(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const int32_t* __restrict__ expert_to_slot,
    const uint32_t* __restrict__ d_counts,
    const uint16_t* __restrict__ lut_fp16,
    __half* __restrict__ W_dq,       // [N_slice, K] row-major fp16 (32 MiB when n_br_slice = n_br/2!)
    uint32_t eid,
    uint32_t is_down,
    uint32_t N_full,
    uint32_t K,
    uint32_t br0,
    uint32_t n_br_slice
) {
    if (d_counts != nullptr && d_counts[eid] == 0u) return;

    const uint32_t n_br_full = N_full >> 7;
    const uint32_t n_bc = K >> 7;
    const uint32_t total_blks = n_br_slice * n_bc;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    __shared__ uint32_t sm_lut[2048];     // 8 KiB bank-free (loaded ONCE!)
    __shared__ __half   sm_half[128 * 64]; // 16 KiB (64 halfs = 128B/row = 8 chunks, swiz c^(r&7)) -> 24 KiB = 4 CTAs/SM!

    for (uint32_t i = tid; i < 2048u; i += 256u) sm_lut[i] = static_cast<uint32_t>(lut_fp16[i]);
    __syncthreads();

    const int32_t slot = (expert_to_slot != nullptr) ? expert_to_slot[eid] : static_cast<int32_t>(eid);
    const uint64_t mat_words = static_cast<uint64_t>(n_br_full) * n_bc * BLK_WORDS;
    const uint64_t slab_words = mat_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_mat = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words)) + (is_down ? mat_words : 0ull);

    const uint32_t r_lo = warp * 16u + g;
    const uint32_t r_hi = r_lo + 8u;
    const uint32_t row_in_blk = tid >> 3; // 0..31
    const uint32_t chunk = tid & 7u;      // 0..7 (8 halfs = 16B -> 8 threads = 128B full cache line!)

    for (uint32_t blk_l = blockIdx.x; blk_l < total_blks; blk_l += gridDim.x) {
        const uint32_t br_l = blk_l / n_bc;
        const uint32_t bc = blk_l - br_l * n_bc;
        const uint32_t br = br0 + br_l;
        const uint32_t* tw_base = W_mat + static_cast<uint64_t>(br * n_bc + bc) * BLK_WORDS
                                + static_cast<uint64_t>(warp) * TW;

        // Process 2 halves of 64 cols (tc8 = 0..3 then 4..7), each flushing full 128B cache lines!
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t tc_start = h * 4u;
            uint32_t w_cur = (lane < 24u)
                ? ld_cs_u32(tw_base + static_cast<uint64_t>(8u * tc_start) * TW + lane) : 0u;
            #pragma unroll 1
            for (uint32_t dt = 0u; dt < 4u; ++dt) {
                uint32_t w_nxt = (dt + 1u < 4u && lane < 24u)
                    ? ld_cs_u32(tw_base + static_cast<uint64_t>(8u * (tc_start + dt + 1u)) * TW + lane) : 0u;
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                const uint32_t c0_lo = (dt * 2u + 0u) ^ (r_lo & 7u);
                const uint32_t c1_lo = (dt * 2u + 1u) ^ (r_lo & 7u);
                const uint32_t c0_hi = (dt * 2u + 0u) ^ (r_hi & 7u);
                const uint32_t c1_hi = (dt * 2u + 1u) ^ (r_hi & 7u);
                *reinterpret_cast<uint32_t*>(sm_half + r_lo * 64u + c0_lo * 8u + t * 2u) = b0_lo;
                *reinterpret_cast<uint32_t*>(sm_half + r_lo * 64u + c1_lo * 8u + t * 2u) = b1_lo;
                *reinterpret_cast<uint32_t*>(sm_half + r_hi * 64u + c0_hi * 8u + t * 2u) = b0_hi;
                *reinterpret_cast<uint32_t*>(sm_half + r_hi * 64u + c1_hi * 8u + t * 2u) = b1_hi;
                w_cur = w_nxt;
            }
            __syncthreads();

            __half* dst_base = W_dq + static_cast<uint64_t>(br_l * 128u) * K + bc * 128u + h * 64u;
            #pragma unroll
            for (uint32_t r_step = 0u; r_step < 128u; r_step += 32u) {
                const uint32_t r = r_step + row_in_blk;
                const uint32_t c_swiz = chunk ^ (r & 7u);
                uint4 v = *reinterpret_cast<const uint4*>(sm_half + r * 64u + c_swiz * 8u);
                st_wb_u4(reinterpret_cast<uint4*>(dst_base + static_cast<uint64_t>(r) * K + chunk * 8u), v);
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// High-AI BM=128 x BN=128 Custom SM89 TC GEMMs w/ Wave-Exact Dynamic Split-K
//   - 512 threads (4x4 warps = 32M x 32N/warp -> 64 accum floats, 0 spills!)
//   - 3-stage cp.async in 49 KiB dynamic SMEM (2 stages ALWAYS in flight!)
//   - ONLY ONE __syncthreads() per stage!
//   - Wave-exact ks in {1, 2, 3, 4} so total_tiles <= 114 (ZERO wave tail!)
//   - Deterministic zero-atomic Split-K planes (100% CUDA Graph bit-exact!)
// ============================================================================
__device__ __forceinline__ uint32_t ep8_choose_dsk_ks(uint32_t base_tiles, uint32_t max_split_k) {
    if (max_split_k >= 4u && base_tiles <= 28u) return 4u; // <= 112 CTAs (1 wave on 114 SMs)
    if (max_split_k >= 3u && base_tiles <= 38u) return 3u; // <= 114 CTAs (1 wave on 114 SMs)
    if (max_split_k >= 2u && base_tiles <= 57u) return 2u; // <= 114 CTAs (1 wave on 114 SMs)
    return 1u;
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_gemm_fp8_128x128_dsk(
    const uint8_t* __restrict__ A_all,      // [R_cap, K] e4m3
    const float* __restrict__ A_sc_all,     // [R_cap, K/128] fp32
    const uint8_t* __restrict__ W_dq,       // [N_slice, K] e4m3 (32 MiB L2-hot!)
    const __half* __restrict__ sc_w,        // [E_local, N_full/128, K/128] fp16
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_offsets,
    float* __restrict__ Y_out,              // [ks * M_e, N_full] fp32 deterministic planes
    uint32_t eid,
    uint32_t N_full,
    uint32_t K,
    uint32_t br0,
    uint32_t n_br_slice,
    uint32_t max_split_k
) {
    const uint32_t M_e = d_counts[eid];
    if (M_e == 0u) return;
    const uint32_t off_e = d_offsets[eid];

    constexpr uint32_t BM = 128u;
    constexpr uint32_t BN = 128u;
    constexpr uint32_t BK = 64u;
    constexpr uint32_t STG_BYTES = BM * BK; // 8,192 B per stage for A and for B
    const uint32_t mt = (M_e + BM - 1u) / BM;
    const uint32_t nt = n_br_slice;
    const uint32_t base_tiles = mt * nt;
    const uint32_t ks = ep8_choose_dsk_ks(base_tiles, max_split_k);

    const uint32_t n_bc = K >> 7;
    const uint32_t total_tiles = base_tiles * ks;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp >> 2;
    const uint32_t wn = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    // 50,176 B (49 KiB) dynamic SMEM: sm_a[3*8KiB] + sm_b[3*8KiB] + sm_asc[2*128 f32]
    extern __shared__ uint8_t sm_dyn[];
    uint8_t* sm_a = sm_dyn;
    uint8_t* sm_b = sm_dyn + 3u * STG_BYTES;
    float*   sm_asc = reinterpret_cast<float*>(sm_dyn + 6u * STG_BYTES);

    const uint32_t sm_a_base = smem_u32addr(sm_a);
    const uint32_t sm_b_base = smem_u32addr(sm_b);
    const uint32_t n_br_full = N_full >> 7;
    const uint8_t* A_base = A_all + static_cast<uint64_t>(off_e) * K;
    const float*   Asc_base = A_sc_all + static_cast<uint64_t>(off_e) * n_bc;

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const uint32_t kp = tile / base_tiles;
        const uint32_t mn_tile = tile - kp * base_tiles;
        const uint32_t n_grp = mn_tile / (mt * 4u);
        const uint32_t rem_g = mn_tile - n_grp * (mt * 4u);
        const uint32_t n_in_g = ((n_grp * 4u + 4u <= nt) ? 4u : (nt - n_grp * 4u));
        const uint32_t m_tile = rem_g / n_in_g;
        const uint32_t n_tile = n_grp * 4u + (rem_g - m_tile * n_in_g);

        const uint32_t m0 = m_tile * BM;
        const uint32_t n0_l = n_tile * BN;
        const uint32_t br = br0 + n_tile;
        const uint32_t n0_g = br * BN;

        const uint32_t bc0 = (kp * n_bc) / ks;
        const uint32_t bc1 = ((kp + 1u) * n_bc) / ks;
        if (bc0 >= bc1) continue;
        const __half* sc_row = sc_w + (static_cast<uint64_t>(eid) * n_br_full + br) * n_bc;

        float acc[2][2][8];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[mi][ni][k] = 0.0f;

        const uint32_t ld_r = tid >> 2;
        const uint32_t ld_c = tid & 3u;
        const uint32_t ld_c_sw = ld_c ^ ((ld_r >> 1) & 3u);
        const uint32_t gm_ld = m0 + ld_r;
        const bool m_in_b = gm_ld < M_e;
        const uint8_t* a_row_p = A_base + static_cast<uint64_t>(gm_ld) * K + ld_c * 16u;
        const uint8_t* b_row_p = W_dq   + static_cast<uint64_t>(n0_l + ld_r) * K + ld_c * 16u;
        const uint32_t a_off_sw = ld_r * BK + ld_c_sw * 16u;
        const uint32_t b_off_sw = ld_r * BK + ld_c_sw * 16u;

        const uint32_t ks_start = bc0 * 2u;
        const uint32_t total_sub = (bc1 - bc0) * 2u;

        // Prime 2 stages (stage 0 & stage 1); wait only for stage 0!
        cp_async_16_zfill(sm_a_base + 0u * STG_BYTES + a_off_sw, a_row_p + (ks_start + 0u) * BK, m_in_b);
        cp_async_16_zfill(sm_b_base + 0u * STG_BYTES + b_off_sw, b_row_p + (ks_start + 0u) * BK, true);
        cp_async_commit();
        cp_async_16_zfill(sm_a_base + 1u * STG_BYTES + a_off_sw, a_row_p + (ks_start + 1u) * BK, m_in_b);
        cp_async_16_zfill(sm_b_base + 1u * STG_BYTES + b_off_sw, b_row_p + (ks_start + 1u) * BK, true);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        for (uint32_t bc = bc0; bc < bc1; ++bc) {
            const uint32_t asc_buf = (bc & 1u) * BM;
            if (tid < BM) {
                uint32_t gm = m0 + tid;
                sm_asc[asc_buf + tid] = (gm < M_e) ? __ldg(&Asc_base[static_cast<uint64_t>(gm) * n_bc + bc]) : 1.0f;
            }
            float b0[2][2][8];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) b0[mi][ni][k] = 0.0f;

            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t s_idx = (bc - bc0) * 2u + sub;
                const uint32_t cur_stg = s_idx % 3u;
                if (s_idx + 2u < total_sub) {
                    const uint32_t nxt_stg = (s_idx + 2u) % 3u;
                    const uint32_t k_nxt = (ks_start + s_idx + 2u) * BK;
                    cp_async_16_zfill(sm_a_base + nxt_stg * STG_BYTES + a_off_sw, a_row_p + k_nxt, m_in_b);
                    cp_async_16_zfill(sm_b_base + nxt_stg * STG_BYTES + b_off_sw, b_row_p + k_nxt, true);
                    cp_async_commit();
                }

                const uint32_t a_stg = sm_a_base + cur_stg * STG_BYTES;
                const uint32_t b_stg = sm_b_base + cur_stg * STG_BYTES;

                uint32_t a0[2][4], b0r[2][4], a1[2][4], b1r[2][4];
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    uint32_t row = wm * 32u + mi * 16u + (lane & 15u);
                    uint32_t c_sw = (0u + (lane >> 4)) ^ ((row >> 1) & 3u);
                    ldmatrix_x4(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], a_stg + row * BK + c_sw * 16u);
                }
                #pragma unroll
                for (uint32_t ni = 0u; ni < 2u; ++ni) {
                    uint32_t n_row = wn * 32u + ni * 16u + ((lane >> 4) * 8u + (lane & 7u));
                    uint32_t c_sw = (0u + ((lane >> 3) & 1u)) ^ ((n_row >> 1) & 3u);
                    ldmatrix_x4(b0r[ni][0], b0r[ni][1], b0r[ni][2], b0r[ni][3], b_stg + n_row * BK + c_sw * 16u);
                }
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    uint32_t row = wm * 32u + mi * 16u + (lane & 15u);
                    uint32_t c_sw = (2u + (lane >> 4)) ^ ((row >> 1) & 3u);
                    ldmatrix_x4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], a_stg + row * BK + c_sw * 16u);
                }
                #pragma unroll
                for (uint32_t ni = 0u; ni < 2u; ++ni) {
                    uint32_t n_row = wn * 32u + ni * 16u + ((lane >> 4) * 8u + (lane & 7u));
                    uint32_t c_sw = (2u + ((lane >> 3) & 1u)) ^ ((n_row >> 1) & 3u);
                    ldmatrix_x4(b1r[ni][0], b1r[ni][1], b1r[ni][2], b1r[ni][3], b_stg + n_row * BK + c_sw * 16u);
                }

                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        mma_m16n8k32_e4m3(b0[mi][ni][0], b0[mi][ni][1], b0[mi][ni][2], b0[mi][ni][3],
                                          a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0r[ni][0], b0r[ni][1]);
                        mma_m16n8k32_e4m3(b0[mi][ni][4], b0[mi][ni][5], b0[mi][ni][6], b0[mi][ni][7],
                                          a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0r[ni][2], b0r[ni][3]);
                    }
                }
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        mma_m16n8k32_e4m3(b0[mi][ni][0], b0[mi][ni][1], b0[mi][ni][2], b0[mi][ni][3],
                                          a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1r[ni][0], b1r[ni][1]);
                        mma_m16n8k32_e4m3(b0[mi][ni][4], b0[mi][ni][5], b0[mi][ni][6], b0[mi][ni][7],
                                          a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1r[ni][2], b1r[ni][3]);
                    }
                }
                if (s_idx + 2u < total_sub) {
                    cp_async_wait<1>();
                    __syncthreads();
                } else if (s_idx + 1u < total_sub) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            const float fsc = __half2float(__ldg(&sc_row[bc]));
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const float s_lo = fsc * sm_asc[asc_buf + wm * 32u + mi * 16u + g];
                const float s_hi = fsc * sm_asc[asc_buf + wm * 32u + mi * 16u + g + 8u];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    acc[mi][ni][0] = fmaf(b0[mi][ni][0], s_lo, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(b0[mi][ni][1], s_lo, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(b0[mi][ni][2], s_hi, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(b0[mi][ni][3], s_hi, acc[mi][ni][3]);
                    acc[mi][ni][4] = fmaf(b0[mi][ni][4], s_lo, acc[mi][ni][4]);
                    acc[mi][ni][5] = fmaf(b0[mi][ni][5], s_lo, acc[mi][ni][5]);
                    acc[mi][ni][6] = fmaf(b0[mi][ni][6], s_hi, acc[mi][ni][6]);
                    acc[mi][ni][7] = fmaf(b0[mi][ni][7], s_hi, acc[mi][ni][7]);
                }
            }
        }

        const uint64_t plane_off = static_cast<uint64_t>(kp) * static_cast<uint64_t>(M_e) * N_full;
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t gm_lo = m0 + wm * 32u + mi * 16u + g;
            const uint32_t gm_hi = gm_lo + 8u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                const uint32_t gn_lo = n0_g + wn * 32u + ni * 16u + (t << 1);
                const uint32_t gn_hi = gn_lo + 8u;
                if (gm_lo < M_e) {
                    float* p = Y_out + plane_off + static_cast<uint64_t>(gm_lo) * N_full;
                    *reinterpret_cast<float2*>(p + gn_lo) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<float2*>(p + gn_hi) = make_float2(acc[mi][ni][4], acc[mi][ni][5]);
                }
                if (gm_hi < M_e) {
                    float* p = Y_out + plane_off + static_cast<uint64_t>(gm_hi) * N_full;
                    *reinterpret_cast<float2*>(p + gn_lo) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                    *reinterpret_cast<float2*>(p + gn_hi) = make_float2(acc[mi][ni][6], acc[mi][ni][7]);
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_gemm_fp16_128x128_dsk(
    const __half* __restrict__ A_all,       // [R_cap, K] fp16
    const float* __restrict__ A_sc_all,     // [R_cap, K/128] fp32 or nullptr
    const __half* __restrict__ W_dq,        // [N_slice, K] fp16 (32 MiB L2-hot!)
    const __half* __restrict__ sc_w,        // [E_local, N_full/128, K/128] fp16
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_offsets,
    float* __restrict__ Y_out,              // [ks * M_e, N_full] fp32 deterministic planes
    uint32_t eid,
    uint32_t N_full,
    uint32_t K,
    uint32_t br0,
    uint32_t n_br_slice,
    uint32_t max_split_k
) {
    const uint32_t M_e = d_counts[eid];
    if (M_e == 0u) return;
    const uint32_t off_e = d_offsets[eid];

    constexpr uint32_t BM = 128u;
    constexpr uint32_t BN = 128u;
    constexpr uint32_t BK = 32u;
    constexpr uint32_t STG_BYTES = BM * BK * 2u; // 8,192 B per stage
    const uint32_t mt = (M_e + BM - 1u) / BM;
    const uint32_t nt = n_br_slice;
    const uint32_t base_tiles = mt * nt;
    const uint32_t ks = ep8_choose_dsk_ks(base_tiles, max_split_k);

    const uint32_t n_bc = K >> 7;
    const uint32_t total_tiles = base_tiles * ks;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp >> 2;
    const uint32_t wn = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    // 50,176 B (49 KiB) dynamic SMEM: sm_a[3*8KiB] + sm_b[3*8KiB] + sm_asc[2*128 f32]
    extern __shared__ uint8_t sm_dyn[];
    uint8_t* sm_a = sm_dyn;
    uint8_t* sm_b = sm_dyn + 3u * STG_BYTES;
    float*   sm_asc = reinterpret_cast<float*>(sm_dyn + 6u * STG_BYTES);

    const uint32_t sm_a_base = smem_u32addr(sm_a);
    const uint32_t sm_b_base = smem_u32addr(sm_b);
    const uint32_t n_br_full = N_full >> 7;
    const __half* A_base = A_all + static_cast<uint64_t>(off_e) * K;
    const float*  Asc_base = (A_sc_all != nullptr) ? (A_sc_all + static_cast<uint64_t>(off_e) * n_bc) : nullptr;

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const uint32_t kp = tile / base_tiles;
        const uint32_t mn_tile = tile - kp * base_tiles;
        const uint32_t n_grp = mn_tile / (mt * 4u);
        const uint32_t rem_g = mn_tile - n_grp * (mt * 4u);
        const uint32_t n_in_g = ((n_grp * 4u + 4u <= nt) ? 4u : (nt - n_grp * 4u));
        const uint32_t m_tile = rem_g / n_in_g;
        const uint32_t n_tile = n_grp * 4u + (rem_g - m_tile * n_in_g);

        const uint32_t m0 = m_tile * BM;
        const uint32_t n0_l = n_tile * BN;
        const uint32_t br = br0 + n_tile;
        const uint32_t n0_g = br * BN;

        const uint32_t bc0 = (kp * n_bc) / ks;
        const uint32_t bc1 = ((kp + 1u) * n_bc) / ks;
        if (bc0 >= bc1) continue;
        const __half* sc_row = sc_w + (static_cast<uint64_t>(eid) * n_br_full + br) * n_bc;

        float acc[2][2][8];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[mi][ni][k] = 0.0f;

        const uint32_t ld_r = tid >> 2;
        const uint32_t ld_c = tid & 3u;
        const uint32_t ld_c_sw = ld_c ^ ((ld_r >> 1) & 3u);
        const uint32_t gm_ld = m0 + ld_r;
        const bool m_in_b = gm_ld < M_e;
        const __half* a_row_p = A_base + static_cast<uint64_t>(gm_ld) * K + ld_c * 8u;
        const __half* b_row_p = W_dq   + static_cast<uint64_t>(n0_l + ld_r) * K + ld_c * 8u;
        const uint32_t a_off_sw = (ld_r * BK + ld_c_sw * 8u) * 2u;
        const uint32_t b_off_sw = (ld_r * BK + ld_c_sw * 8u) * 2u;

        const uint32_t ks_start = bc0 * 4u;
        const uint32_t total_sub = (bc1 - bc0) * 4u;

        cp_async_16_zfill(sm_a_base + 0u * STG_BYTES + a_off_sw, a_row_p + (ks_start + 0u) * BK, m_in_b);
        cp_async_16_zfill(sm_b_base + 0u * STG_BYTES + b_off_sw, b_row_p + (ks_start + 0u) * BK, true);
        cp_async_commit();
        cp_async_16_zfill(sm_a_base + 1u * STG_BYTES + a_off_sw, a_row_p + (ks_start + 1u) * BK, m_in_b);
        cp_async_16_zfill(sm_b_base + 1u * STG_BYTES + b_off_sw, b_row_p + (ks_start + 1u) * BK, true);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        for (uint32_t bc = bc0; bc < bc1; ++bc) {
            const uint32_t asc_buf = (bc & 1u) * BM;
            if (Asc_base != nullptr && tid < BM) {
                uint32_t gm = m0 + tid;
                sm_asc[asc_buf + tid] = (gm < M_e) ? __ldg(&Asc_base[static_cast<uint64_t>(gm) * n_bc + bc]) : 1.0f;
            }
            float b0[2][2][8];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) b0[mi][ni][k] = 0.0f;

            #pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t s_idx = (bc - bc0) * 4u + sub;
                const uint32_t cur_stg = s_idx % 3u;
                if (s_idx + 2u < total_sub) {
                    const uint32_t nxt_stg = (s_idx + 2u) % 3u;
                    const uint32_t k_nxt = (ks_start + s_idx + 2u) * BK;
                    cp_async_16_zfill(sm_a_base + nxt_stg * STG_BYTES + a_off_sw, a_row_p + k_nxt, m_in_b);
                    cp_async_16_zfill(sm_b_base + nxt_stg * STG_BYTES + b_off_sw, b_row_p + k_nxt, true);
                    cp_async_commit();
                }

                const uint32_t a_stg = sm_a_base + cur_stg * STG_BYTES;
                const uint32_t b_stg = sm_b_base + cur_stg * STG_BYTES;

                uint32_t a0[2][4], b0r[2][4], a1[2][4], b1r[2][4];
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    uint32_t row = wm * 32u + mi * 16u + (lane & 15u);
                    uint32_t c_sw = (0u + (lane >> 4)) ^ ((row >> 1) & 3u);
                    ldmatrix_x4(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], a_stg + (row * BK + c_sw * 8u) * 2u);
                }
                #pragma unroll
                for (uint32_t ni = 0u; ni < 2u; ++ni) {
                    uint32_t n_row = wn * 32u + ni * 16u + ((lane >> 4) * 8u + (lane & 7u));
                    uint32_t c_sw = (0u + ((lane >> 3) & 1u)) ^ ((n_row >> 1) & 3u);
                    ldmatrix_x4(b0r[ni][0], b0r[ni][1], b0r[ni][2], b0r[ni][3], b_stg + (n_row * BK + c_sw * 8u) * 2u);
                }
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    uint32_t row = wm * 32u + mi * 16u + (lane & 15u);
                    uint32_t c_sw = (2u + (lane >> 4)) ^ ((row >> 1) & 3u);
                    ldmatrix_x4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], a_stg + (row * BK + c_sw * 8u) * 2u);
                }
                #pragma unroll
                for (uint32_t ni = 0u; ni < 2u; ++ni) {
                    uint32_t n_row = wn * 32u + ni * 16u + ((lane >> 4) * 8u + (lane & 7u));
                    uint32_t c_sw = (2u + ((lane >> 3) & 1u)) ^ ((n_row >> 1) & 3u);
                    ldmatrix_x4(b1r[ni][0], b1r[ni][1], b1r[ni][2], b1r[ni][3], b_stg + (n_row * BK + c_sw * 8u) * 2u);
                }

                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        mma_m16n8k16_f16(b0[mi][ni][0], b0[mi][ni][1], b0[mi][ni][2], b0[mi][ni][3],
                                         a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0r[ni][0], b0r[ni][1]);
                        mma_m16n8k16_f16(b0[mi][ni][4], b0[mi][ni][5], b0[mi][ni][6], b0[mi][ni][7],
                                         a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0r[ni][2], b0r[ni][3]);
                    }
                }
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        mma_m16n8k16_f16(b0[mi][ni][0], b0[mi][ni][1], b0[mi][ni][2], b0[mi][ni][3],
                                         a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1r[ni][0], b1r[ni][1]);
                        mma_m16n8k16_f16(b0[mi][ni][4], b0[mi][ni][5], b0[mi][ni][6], b0[mi][ni][7],
                                         a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1r[ni][2], b1r[ni][3]);
                    }
                }
                if (s_idx + 2u < total_sub) {
                    cp_async_wait<1>();
                    __syncthreads();
                } else if (s_idx + 1u < total_sub) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            const float fsc = __half2float(__ldg(&sc_row[bc]));
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const float s_lo = (Asc_base != nullptr) ? (fsc * sm_asc[asc_buf + wm * 32u + mi * 16u + g]) : fsc;
                const float s_hi = (Asc_base != nullptr) ? (fsc * sm_asc[asc_buf + wm * 32u + mi * 16u + g + 8u]) : fsc;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    acc[mi][ni][0] = fmaf(b0[mi][ni][0], s_lo, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(b0[mi][ni][1], s_lo, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(b0[mi][ni][2], s_hi, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(b0[mi][ni][3], s_hi, acc[mi][ni][3]);
                    acc[mi][ni][4] = fmaf(b0[mi][ni][4], s_lo, acc[mi][ni][4]);
                    acc[mi][ni][5] = fmaf(b0[mi][ni][5], s_lo, acc[mi][ni][5]);
                    acc[mi][ni][6] = fmaf(b0[mi][ni][6], s_hi, acc[mi][ni][6]);
                    acc[mi][ni][7] = fmaf(b0[mi][ni][7], s_hi, acc[mi][ni][7]);
                }
            }
        }

        const uint64_t plane_off = static_cast<uint64_t>(kp) * static_cast<uint64_t>(M_e) * N_full;
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t gm_lo = m0 + wm * 32u + mi * 16u + g;
            const uint32_t gm_hi = gm_lo + 8u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                const uint32_t gn_lo = n0_g + wn * 32u + ni * 16u + (t << 1);
                const uint32_t gn_hi = gn_lo + 8u;
                if (gm_lo < M_e) {
                    float* p = Y_out + plane_off + static_cast<uint64_t>(gm_lo) * N_full;
                    *reinterpret_cast<float2*>(p + gn_lo) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<float2*>(p + gn_hi) = make_float2(acc[mi][ni][4], acc[mi][ni][5]);
                }
                if (gm_hi < M_e) {
                    float* p = Y_out + plane_off + static_cast<uint64_t>(gm_hi) * N_full;
                    *reinterpret_cast<float2*>(p + gn_lo) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                    *reinterpret_cast<float2*>(p + gn_hi) = make_float2(acc[mi][ni][6], acc[mi][ni][7]);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Engine A-v3: Dynamic-SMEM Overlapped-A + 1x2 Pipelined-MMA + BM=256 / BM=320!
//   - Decodes each 128x128 TFQ5 block ONCE and reuses across ALL up to 256 or
//     320 rows (BM=320 fits 100% of T=8192 uniform experts in 32 tasks, saving
//     36% of weight reads/decodes vs BM=256's 50 tasks!).
//   - ALL active row halves (m_half=0, 1, [2]) cp.async'd AT START OF bc
//     100% overlapped with TFQ5 decode -> ONLY 2 __syncthreads() per bc!!
//   - 1x2 pipelined MMA inner loop: loads A ONCE per k32/k16 and issues 4
//     independent MMAs back-to-back across ni=0 & ni=1!
//   - Dynamic SMEM (Ada 100 KiB SMEM):
//       * BM=256 FP8:  58,368 B (57 KiB)
//       * BM=320 FP8:  67,584 B (66 KiB)
//       * BM=256 FP16: 74,752 B (73 KiB — 1-pass per bc, 4x fewer barriers & scales!)
// ============================================================================
template <uint32_t BM, bool IS_DOWN, bool OUT_FP8>
__device__ __forceinline__ void ep8_fused_bm_fp8_v3_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_w,
    const __half* __restrict__ sv_w,
    const __half* __restrict__ su_next,
    const uint8_t* __restrict__ lut_e4m3,
    const uint8_t* __restrict__ A_rot,
    const float* __restrict__ A_sc,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    void* __restrict__ out_void,
    float* __restrict__ out_sc,
    uint32_t N,
    uint32_t K
) {
    static_assert(BM == 256u || BM == 320u, "BM must be 256 or 320");
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = N >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = K >> 7;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 2, wn = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    // Dynamic SMEM layout:
    //   [0 .. 8192):       sm_lut[2048] u32
    //   [8192 .. 9728):    sm_asc[384] f32 (1536 B, aligned to 256 B)
    //   [9728 .. end):     sm_b[16 KiB] + sm_a0[16 KiB] + sm_a1[16 KiB] (+ sm_a2[8 KiB] if BM==320)
    //                      unioned in epilogue with sm_out[64 * 128] f32 (32 KiB) at offset 9728!
    extern __shared__ uint8_t sm_dyn[];
    uint32_t* sm_lut = reinterpret_cast<uint32_t*>(sm_dyn);
    float*    sm_asc = reinterpret_cast<float*>(sm_dyn + 8192u);
    uint8_t*  sm_b   = sm_dyn + 9728u;
    uint8_t*  sm_a0  = sm_b + 16384u;
    uint8_t*  sm_a1  = sm_a0 + 16384u;
    uint8_t*  sm_a2  = sm_a1 + 16384u;
    float*    sm_out = reinterpret_cast<float*>(sm_dyn + 9728u);

    for (uint32_t i = tid; i < 2048u; i += 512u) sm_lut[i] = static_cast<uint32_t>(lut_e4m3[i]);
    __syncthreads();

    const uint64_t mat_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint64_t slab_words = mat_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words))
        + (IS_DOWN ? mat_words : 0ull)
        + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* sc_row = sc_w + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;
    const uint8_t* A_base = A_rot + static_cast<uint64_t>(start) * K;
    const float*   Asc_base = A_sc + static_cast<uint64_t>(start) * n_bc;

    float acc[2][2][2][8]; // rows 0..255 (64 floats)
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[mh][mi][ni][k] = 0.0f;

    float acc2[2][8]; // rows 256..319 when BM == 320 (16 floats; dead-code eliminated when BM == 256!)
    if constexpr (BM == 320u) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc2[ni][k] = 0.0f;
    }

    const uint32_t sm_b_base  = smem_u32addr(sm_b);
    const bool has_h1 = (nb > 128u);
    const bool has_h2 = (BM == 320u) && (nb > 256u);

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if (tid < BM) {
            sm_asc[tid] = (tid < nb) ? __ldg(&Asc_base[static_cast<uint64_t>(tid) * n_bc + bc]) : 1.0f;
        }
        // Issue ALL active row-halves cp.async AT ONCE, 100% overlapped with TFQ5 decode!
        {
            const uint32_t ld_r0 = tid >> 3;
            const uint32_t ld_r1 = ld_r0 + 64u;
            const uint32_t ld_c  = tid & 7u;
            const uint32_t a_off0 = ld_r0 * 128u + (ld_c ^ (ld_r0 & 7u)) * 16u;
            const uint32_t a_off1 = ld_r1 * 128u + (ld_c ^ (ld_r1 & 7u)) * 16u;
            const uint32_t k_off = bc * 128u + ld_c * 16u;
            cp_async_16_zfill(sm_b_base + 16384u + a_off0, A_base + static_cast<uint64_t>(ld_r0) * K + k_off, ld_r0 < nb);
            cp_async_16_zfill(sm_b_base + 16384u + a_off1, A_base + static_cast<uint64_t>(ld_r1) * K + k_off, ld_r1 < nb);
            if (has_h1) {
                cp_async_16_zfill(sm_b_base + 32768u + a_off0, A_base + static_cast<uint64_t>(128u + ld_r0) * K + k_off, 128u + ld_r0 < nb);
                cp_async_16_zfill(sm_b_base + 32768u + a_off1, A_base + static_cast<uint64_t>(128u + ld_r1) * K + k_off, 128u + ld_r1 < nb);
            }
            if constexpr (BM == 320u) {
                if (has_h2) {
                    cp_async_16_zfill(sm_b_base + 49152u + a_off0, A_base + static_cast<uint64_t>(256u + ld_r0) * K + k_off, 256u + ld_r0 < nb);
                }
            }
            cp_async_commit();
        }

        // Decode 64 TFQ5 tiles ONCE into sm_b (overlapped with ALL cp.async above!)
        {
            const uint32_t dec_tr8 = warp & 7u;
            const uint32_t tc0 = (warp >> 3) * 4u;
            const uint32_t* W_blk = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS;
            uint32_t w_cur = (lane < 24u) ? ld_cs_u32(W_blk + static_cast<uint64_t>(tc0 * 8u + dec_tr8) * TW + lane) : 0u;
            #pragma unroll 1
            for (uint32_t dt = 0u; dt < 4u; ++dt) {
                const uint32_t tc8 = tc0 + dt;
                uint32_t w_nxt = (dt + 1u < 4u && lane < 24u)
                    ? ld_cs_u32(W_blk + static_cast<uint64_t>((tc8 + 1u) * 8u + dec_tr8) * TW + lane) : 0u;
                uint32_t b_lo, b_hi;
                tfq5_decode_b_e4m3_contig4(w_cur, sm_lut, lane, b_lo, b_hi);
                const uint32_t r_lo = dec_tr8 * 16u + g;
                const uint32_t r_hi = r_lo + 8u;
                *reinterpret_cast<uint32_t*>(sm_b + r_lo * 128u + (tc8 ^ (r_lo & 7u)) * 16u + t * 4u) = b_lo;
                *reinterpret_cast<uint32_t*>(sm_b + r_hi * 128u + (tc8 ^ (r_hi & 7u)) * 16u + t * 4u) = b_hi;
                w_cur = w_nxt;
            }
        }
        cp_async_wait<0>();
        __syncthreads();

        const float fsc = __half2float(__ldg(&sc_row[bc]));

        // Helper macro: BM==256 uses 1x2 pipelined 4-MMA (0 spills <=124 regs);
        // BM==320 uses 1x1 8-float tmp so all 80 acc regs fit in <=128 regs with 0 spills!
        #define RUN_PAIR_FP8(SM_A_PTR, ROW_BASE, S_LO, S_HI, ACC0, ACC1) do { \
            const uint32_t row_a = (ROW_BASE) + (lane & 15u); \
            const uint32_t nr0 = wn * 32u + ((lane >> 4) * 8u + (lane & 7u)); \
            if constexpr (BM == 256u) { \
                float c0=0.f,c1=0.f,c2=0.f,c3=0.f,c4=0.f,c5=0.f,c6=0.f,c7=0.f; \
                float d0=0.f,d1=0.f,d2=0.f,d3=0.f,d4=0.f,d5=0.f,d6=0.f,d7=0.f; \
                const uint32_t nr1 = nr0 + 16u; \
                _Pragma("unroll 1") \
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) { \
                    uint32_t a0, a1, a2, a3, p0, p1, p2, p3, q0, q1, q2, q3; \
                    ldmatrix_x4(a0, a1, a2, a3, (SM_A_PTR) + row_a * 128u + ((k32 * 2u + (lane >> 4)) ^ (row_a & 7u)) * 16u); \
                    ldmatrix_x4(p0, p1, p2, p3, sm_b_base + nr0 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr0 & 7u)) * 16u); \
                    ldmatrix_x4(q0, q1, q2, q3, sm_b_base + nr1 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr1 & 7u)) * 16u); \
                    mma_m16n8k32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, p0, p1); \
                    mma_m16n8k32_e4m3(c4, c5, c6, c7, a0, a1, a2, a3, p2, p3); \
                    mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, q0, q1); \
                    mma_m16n8k32_e4m3(d4, d5, d6, d7, a0, a1, a2, a3, q2, q3); \
                } \
                ACC0[0] = fmaf(c0, S_LO, ACC0[0]); ACC0[1] = fmaf(c1, S_LO, ACC0[1]); \
                ACC0[2] = fmaf(c2, S_HI, ACC0[2]); ACC0[3] = fmaf(c3, S_HI, ACC0[3]); \
                ACC0[4] = fmaf(c4, S_LO, ACC0[4]); ACC0[5] = fmaf(c5, S_LO, ACC0[5]); \
                ACC0[6] = fmaf(c6, S_HI, ACC0[6]); ACC0[7] = fmaf(c7, S_HI, ACC0[7]); \
                ACC1[0] = fmaf(d0, S_LO, ACC1[0]); ACC1[1] = fmaf(d1, S_LO, ACC1[1]); \
                ACC1[2] = fmaf(d2, S_HI, ACC1[2]); ACC1[3] = fmaf(d3, S_HI, ACC1[3]); \
                ACC1[4] = fmaf(d4, S_LO, ACC1[4]); ACC1[5] = fmaf(d5, S_LO, ACC1[5]); \
                ACC1[6] = fmaf(d6, S_HI, ACC1[6]); ACC1[7] = fmaf(d7, S_HI, ACC1[7]); \
            } else { \
                { \
                    float c0=0.f,c1=0.f,c2=0.f,c3=0.f,c4=0.f,c5=0.f,c6=0.f,c7=0.f; \
                    _Pragma("unroll 1") \
                    for (uint32_t k32 = 0u; k32 < 4u; ++k32) { \
                        uint32_t a0, a1, a2, a3, p0, p1, p2, p3; \
                        ldmatrix_x4(a0, a1, a2, a3, (SM_A_PTR) + row_a * 128u + ((k32 * 2u + (lane >> 4)) ^ (row_a & 7u)) * 16u); \
                        ldmatrix_x4(p0, p1, p2, p3, sm_b_base + nr0 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr0 & 7u)) * 16u); \
                        mma_m16n8k32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, p0, p1); \
                        mma_m16n8k32_e4m3(c4, c5, c6, c7, a0, a1, a2, a3, p2, p3); \
                    } \
                    ACC0[0] = fmaf(c0, S_LO, ACC0[0]); ACC0[1] = fmaf(c1, S_LO, ACC0[1]); \
                    ACC0[2] = fmaf(c2, S_HI, ACC0[2]); ACC0[3] = fmaf(c3, S_HI, ACC0[3]); \
                    ACC0[4] = fmaf(c4, S_LO, ACC0[4]); ACC0[5] = fmaf(c5, S_LO, ACC0[5]); \
                    ACC0[6] = fmaf(c6, S_HI, ACC0[6]); ACC0[7] = fmaf(c7, S_HI, ACC0[7]); \
                } \
                { \
                    float c0=0.f,c1=0.f,c2=0.f,c3=0.f,c4=0.f,c5=0.f,c6=0.f,c7=0.f; \
                    const uint32_t nr1 = nr0 + 16u; \
                    _Pragma("unroll 1") \
                    for (uint32_t k32 = 0u; k32 < 4u; ++k32) { \
                        uint32_t a0, a1, a2, a3, p0, p1, p2, p3; \
                        ldmatrix_x4(a0, a1, a2, a3, (SM_A_PTR) + row_a * 128u + ((k32 * 2u + (lane >> 4)) ^ (row_a & 7u)) * 16u); \
                        ldmatrix_x4(p0, p1, p2, p3, sm_b_base + nr1 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr1 & 7u)) * 16u); \
                        mma_m16n8k32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, p0, p1); \
                        mma_m16n8k32_e4m3(c4, c5, c6, c7, a0, a1, a2, a3, p2, p3); \
                    } \
                    ACC1[0] = fmaf(c0, S_LO, ACC1[0]); ACC1[1] = fmaf(c1, S_LO, ACC1[1]); \
                    ACC1[2] = fmaf(c2, S_HI, ACC1[2]); ACC1[3] = fmaf(c3, S_HI, ACC1[3]); \
                    ACC1[4] = fmaf(c4, S_LO, ACC1[4]); ACC1[5] = fmaf(c5, S_LO, ACC1[5]); \
                    ACC1[6] = fmaf(c6, S_HI, ACC1[6]); ACC1[7] = fmaf(c7, S_HI, ACC1[7]); \
                } \
            } \
        } while (0)

        // m_half = 0 (rows 0..127)
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const float s_lo = fsc * sm_asc[wm * 32u + mi * 16u + g];
            const float s_hi = fsc * sm_asc[wm * 32u + mi * 16u + g + 8u];
            RUN_PAIR_FP8(sm_b_base + 16384u, wm * 32u + mi * 16u, s_lo, s_hi, acc[0][mi][0], acc[0][mi][1]);
        }
        // m_half = 1 (rows 128..255) — ALREADY IN sm_a1, ZERO extra barrier!
        if (has_h1) {
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const float s_lo = fsc * sm_asc[128u + wm * 32u + mi * 16u + g];
                const float s_hi = fsc * sm_asc[128u + wm * 32u + mi * 16u + g + 8u];
                RUN_PAIR_FP8(sm_b_base + 32768u, wm * 32u + mi * 16u, s_lo, s_hi, acc[1][mi][0], acc[1][mi][1]);
            }
        }
        // m_half = 2 (rows 256..319, BM==320 only) — ALREADY IN sm_a2, ZERO extra barrier!
        if constexpr (BM == 320u) {
            if (has_h2) {
                const float s_lo = fsc * sm_asc[256u + wm * 16u + g];
                const float s_hi = fsc * sm_asc[256u + wm * 16u + g + 8u];
                RUN_PAIR_FP8(sm_b_base + 49152u, wm * 16u, s_lo, s_hi, acc2[0], acc2[1]);
            }
        }
        #undef RUN_PAIR_FP8

        __syncthreads();
    }

    // Epilogue: 4 quarters of 64 rows for 0..255 + 1 optional 64-row quarter for 256..319!
    const uint32_t r0 = br * 128u;
    uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_w + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = make_float2(1.0f, 1.0f), dsu23 = make_float2(1.0f, 1.0f);
    if constexpr (!IS_DOWN) {
        uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_next + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
        dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
        dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
    }

    auto emit_epilogue_quarter = [&](uint32_t m_off, uint32_t pass_rows) {
        for (uint32_t r_p = warp; r_p < pass_rows; r_p += 16u) {
            float4 v = *reinterpret_cast<const float4*>(sm_out + r_p * 128u + 4u * lane);
            tfq5_fwht128_contig4(v, lane);
            const uint64_t pos = static_cast<uint64_t>(start + m_off + r_p);
            if constexpr (IS_DOWN) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + pos * N + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            } else {
                float u0 = fmaxf(v.x * sv01.x, 0.0f), u1 = fmaxf(v.y * sv01.y, 0.0f);
                float u2 = fmaxf(v.z * sv23.x, 0.0f), u3 = fmaxf(v.w * sv23.y, 0.0f);
                float4 z = make_float4(
                    bf16_round_f32(u0 * u0) * dsu01.x, bf16_round_f32(u1 * u1) * dsu01.y,
                    bf16_round_f32(u2 * u2) * dsu23.x, bf16_round_f32(u3 * u3) * dsu23.y);
                tfq5_fwht128_contig4(z, lane);
                float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                if constexpr (OUT_FP8) {
                    const float s_bc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_s = 1.0f / s_bc;
                    uint8_t* dst = reinterpret_cast<uint8_t*>(out_void) + pos * N + r0;
                    *reinterpret_cast<uint32_t*>(dst + 4u * lane) = f32x4_to_e4m3x4(
                        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                    if (lane == 0u) out_sc[pos * n_br + br] = s_bc;
                } else {
                    const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
                    const float inv_s = 1.0f / s_bc;
                    __half* dst = reinterpret_cast<__half*>(out_void) + pos * N + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                        make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                    if (lane == 0u) out_sc[pos * n_br + br] = s_bc;
                }
            }
        }
    };

    #pragma unroll
    for (uint32_t mh = 0u; mh < 2u; ++mh) {
        #pragma unroll
        for (uint32_t sub_h = 0u; sub_h < 2u; ++sub_h) {
            const uint32_t m_off = mh * 128u + sub_h * 64u;
            if (m_off < nb) {
                const uint32_t pass_rows = (nb - m_off < 64u) ? (nb - m_off) : 64u;
                if ((wm >> 1) == sub_h) {
                    const uint32_t local_wm = wm & 1u;
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 2u; ++mi) {
                        const uint32_t r_lo = local_wm * 32u + mi * 16u + g;
                        const uint32_t r_hi = r_lo + 8u;
                        #pragma unroll
                        for (uint32_t ni = 0u; ni < 2u; ++ni) {
                            const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                            const uint32_t c_hi = c_lo + 8u;
                            if (r_lo < pass_rows) {
                                float* p = sm_out + r_lo * 128u;
                                p[c_lo + 0u] = acc[mh][mi][ni][0]; p[c_lo + 1u] = acc[mh][mi][ni][1];
                                p[c_hi + 0u] = acc[mh][mi][ni][4]; p[c_hi + 1u] = acc[mh][mi][ni][5];
                            }
                            if (r_hi < pass_rows) {
                                float* p = sm_out + r_hi * 128u;
                                p[c_lo + 0u] = acc[mh][mi][ni][2]; p[c_lo + 1u] = acc[mh][mi][ni][3];
                                p[c_hi + 0u] = acc[mh][mi][ni][6]; p[c_hi + 1u] = acc[mh][mi][ni][7];
                            }
                        }
                    }
                }
                __syncthreads();
                emit_epilogue_quarter(m_off, pass_rows);
                __syncthreads();
            }
        }
    }
    if constexpr (BM == 320u) {
        if (has_h2) {
            const uint32_t pass_rows = nb - 256u;
            const uint32_t r_lo = wm * 16u + g;
            const uint32_t r_hi = r_lo + 8u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                const uint32_t c_hi = c_lo + 8u;
                if (r_lo < pass_rows) {
                    float* p = sm_out + r_lo * 128u;
                    p[c_lo + 0u] = acc2[ni][0]; p[c_lo + 1u] = acc2[ni][1];
                    p[c_hi + 0u] = acc2[ni][4]; p[c_hi + 1u] = acc2[ni][5];
                }
                if (r_hi < pass_rows) {
                    float* p = sm_out + r_hi * 128u;
                    p[c_lo + 0u] = acc2[ni][2]; p[c_lo + 1u] = acc2[ni][3];
                    p[c_hi + 0u] = acc2[ni][6]; p[c_hi + 1u] = acc2[ni][7];
                }
            }
            __syncthreads();
            emit_epilogue_quarter(256u, pass_rows);
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_up_bm256_fp8(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* sv_up, const __half* su_down,
    const uint8_t* lut_e4m3, const uint8_t* A_up_rot, const float* A_up_sc,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    uint8_t* act_rot, float* act_bc_scale, uint32_t I_full, uint32_t H
) {
    ep8_fused_bm_fp8_v3_impl<256u, false, true>(
        vram_W_packed, host_W_packed, sc_up, sv_up, su_down, lut_e4m3,
        A_up_rot, A_up_sc, tasks, num_tasks, act_rot, act_bc_scale, I_full, H);
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_up_bm256_fp8_outf16(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* sv_up, const __half* su_down,
    const uint8_t* lut_e4m3, const uint8_t* A_up_rot, const float* A_up_sc,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    __half* act_rot, float* act_bc_scale, uint32_t I_full, uint32_t H
) {
    ep8_fused_bm_fp8_v3_impl<256u, false, false>(
        vram_W_packed, host_W_packed, sc_up, sv_up, su_down, lut_e4m3,
        A_up_rot, A_up_sc, tasks, num_tasks, act_rot, act_bc_scale, I_full, H);
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_down_bm256_fp8(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_dn, const __half* sv_dn,
    const uint8_t* lut_e4m3, const uint8_t* act_rot, const float* act_bc_scale,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    uint16_t* local_down_out, uint32_t H, uint32_t I_full
) {
    ep8_fused_bm_fp8_v3_impl<256u, true, false>(
        vram_W_packed, host_W_packed, sc_dn, sv_dn, nullptr, lut_e4m3,
        act_rot, act_bc_scale, tasks, num_tasks, local_down_out, nullptr, H, I_full);
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_up_bm320_fp8(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* sv_up, const __half* su_down,
    const uint8_t* lut_e4m3, const uint8_t* A_up_rot, const float* A_up_sc,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    uint8_t* act_rot, float* act_bc_scale, uint32_t I_full, uint32_t H
) {
    ep8_fused_bm_fp8_v3_impl<320u, false, true>(
        vram_W_packed, host_W_packed, sc_up, sv_up, su_down, lut_e4m3,
        A_up_rot, A_up_sc, tasks, num_tasks, act_rot, act_bc_scale, I_full, H);
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_up_bm320_fp8_outf16(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* sv_up, const __half* su_down,
    const uint8_t* lut_e4m3, const uint8_t* A_up_rot, const float* A_up_sc,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    __half* act_rot, float* act_bc_scale, uint32_t I_full, uint32_t H
) {
    ep8_fused_bm_fp8_v3_impl<320u, false, false>(
        vram_W_packed, host_W_packed, sc_up, sv_up, su_down, lut_e4m3,
        A_up_rot, A_up_sc, tasks, num_tasks, act_rot, act_bc_scale, I_full, H);
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_down_bm320_fp8(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_dn, const __half* sv_dn,
    const uint8_t* lut_e4m3, const uint8_t* act_rot, const float* act_bc_scale,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    uint16_t* local_down_out, uint32_t H, uint32_t I_full
) {
    ep8_fused_bm_fp8_v3_impl<320u, true, false>(
        vram_W_packed, host_W_packed, sc_dn, sv_dn, nullptr, lut_e4m3,
        act_rot, act_bc_scale, tasks, num_tasks, local_down_out, nullptr, H, I_full);
}

// Engine A-v3 FP16: 74 KiB Dynamic SMEM, 1-Pass per bc (4x fewer barriers & scale FMAs!)
//   + 1x2 Pipelined m16n8k16 MMA + Bank-Free XOR Swizzle!
//   Dynamic SMEM (75,264 B): sm_lut(8 KiB) + sm_asc(1.5 KiB) + sm_b(32 KiB) + sm_a(32 KiB)
template <bool IS_DOWN>
__device__ __forceinline__ void ep8_fused_bm256_fp16_v3_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_w,
    const __half* __restrict__ sv_w,
    const __half* __restrict__ su_next,
    const uint16_t* __restrict__ lut_fp16,
    const __half* __restrict__ A_rot,
    const float* __restrict__ A_sc,
    const ErgoTask* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    void* __restrict__ out_void,
    float* __restrict__ out_sc,
    uint32_t N,
    uint32_t K
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = N >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = K >> 7;

    const ErgoTask task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 2, wn = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    extern __shared__ uint8_t sm_dyn[];
    uint32_t* sm_lut = reinterpret_cast<uint32_t*>(sm_dyn);
    float*    sm_asc = reinterpret_cast<float*>(sm_dyn + 8192u);
    __half*   sm_b   = reinterpret_cast<__half*>(sm_dyn + 9728u);   // 32 KiB (128x128 half)
    __half*   sm_a   = reinterpret_cast<__half*>(sm_dyn + 42496u);  // 32 KiB (128x128 half)
    float*    sm_out = reinterpret_cast<float*>(sm_dyn + 9728u);    // 32 KiB epilogue

    for (uint32_t i = tid; i < 2048u; i += 512u) sm_lut[i] = static_cast<uint32_t>(lut_fp16[i]);
    __syncthreads();

    const uint64_t mat_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint64_t slab_words = mat_words * 2ull;
    const uint64_t alt_idx = (slot <= -2) ? static_cast<uint64_t>(-slot - 2) : static_cast<uint64_t>(eid);
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : (host_W_packed + alt_idx * slab_words))
        + (IS_DOWN ? mat_words : 0ull)
        + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* sc_row = sc_w + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;
    const __half* A_base = A_rot + static_cast<uint64_t>(start) * K;
    const float*  Asc_base = (A_sc != nullptr) ? (A_sc + static_cast<uint64_t>(start) * n_bc) : nullptr;

    float acc[2][2][2][8];
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[mh][mi][ni][k] = 0.0f;

    const uint32_t sm_a_base = smem_u32addr(sm_a);
    const uint32_t sm_b_base = smem_u32addr(sm_b);
    const bool has_h1 = (nb > 128u);

    // 128 rows x 16 chunks of 8 halfs = 2048 chunks -> 4 cp.async per thread across 512 threads!
    const uint32_t ld_r0 = tid >> 4; // 0..31
    const uint32_t ld_c  = tid & 15u; // 0..15

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if (Asc_base != nullptr && tid < 256u) {
            sm_asc[tid] = (tid < nb) ? __ldg(&Asc_base[static_cast<uint64_t>(tid) * n_bc + bc]) : 1.0f;
        }
        // Issue cp.async for m_half=0 (ALL 128x128 halfs = 32 KiB) overlapped with TFQ5 decode of sm_b!
        #pragma unroll
        for (uint32_t rs = 0u; rs < 128u; rs += 32u) {
            const uint32_t r = rs + ld_r0;
            const uint32_t c_sw = ld_c ^ (r & 7u);
            cp_async_16_zfill(
                sm_a_base + (r * 128u + c_sw * 8u) * 2u,
                A_base + static_cast<uint64_t>(r) * K + bc * 128u + ld_c * 8u, r < nb);
        }
        cp_async_commit();

        // Decode ALL 64 TFQ5 tiles ONCE into sm_b[128x128] (4 tiles/warp, bank-free XOR swizzle!)
        {
            const uint32_t dec_tr8 = warp & 7u;
            const uint32_t tc0 = (warp >> 3) * 4u;
            const uint32_t* W_blk = W_rb + static_cast<uint64_t>(bc) * BLK_WORDS;
            uint32_t w_cur = (lane < 24u) ? ld_cs_u32(W_blk + static_cast<uint64_t>(tc0 * 8u + dec_tr8) * TW + lane) : 0u;
            #pragma unroll 1
            for (uint32_t dt = 0u; dt < 4u; ++dt) {
                const uint32_t tc8 = tc0 + dt;
                uint32_t w_nxt = (dt + 1u < 4u && lane < 24u)
                    ? ld_cs_u32(W_blk + static_cast<uint64_t>((tc8 + 1u) * 8u + dec_tr8) * TW + lane) : 0u;
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                tfq5_decode_b_fp16_reg6(w_cur, sm_lut, lane, b0_lo, b1_lo, b0_hi, b1_hi);
                const uint32_t r_lo = dec_tr8 * 16u + g;
                const uint32_t r_hi = r_lo + 8u;
                const uint32_t c0_lo = (tc8 * 2u + 0u) ^ (r_lo & 7u);
                const uint32_t c1_lo = (tc8 * 2u + 1u) ^ (r_lo & 7u);
                const uint32_t c0_hi = (tc8 * 2u + 0u) ^ (r_hi & 7u);
                const uint32_t c1_hi = (tc8 * 2u + 1u) ^ (r_hi & 7u);
                *reinterpret_cast<uint32_t*>(sm_b + r_lo * 128u + c0_lo * 8u + t * 2u) = b0_lo;
                *reinterpret_cast<uint32_t*>(sm_b + r_lo * 128u + c1_lo * 8u + t * 2u) = b1_lo;
                *reinterpret_cast<uint32_t*>(sm_b + r_hi * 128u + c0_hi * 8u + t * 2u) = b0_hi;
                *reinterpret_cast<uint32_t*>(sm_b + r_hi * 128u + c1_hi * 8u + t * 2u) = b1_hi;
                w_cur = w_nxt;
            }
        }
        cp_async_wait<0>();
        __syncthreads();

        const float fsc = __half2float(__ldg(&sc_row[bc]));

        #define RUN_1X2_FP16(ROW_BASE, S_LO, S_HI, ACC0, ACC1) do { \
            float c0=0.f,c1=0.f,c2=0.f,c3=0.f,c4=0.f,c5=0.f,c6=0.f,c7=0.f; \
            float d0=0.f,d1=0.f,d2=0.f,d3=0.f,d4=0.f,d5=0.f,d6=0.f,d7=0.f; \
            const uint32_t row_a = (ROW_BASE) + (lane & 15u); \
            const uint32_t nr0 = wn * 32u + ((lane >> 4) * 8u + (lane & 7u)); \
            const uint32_t nr1 = nr0 + 16u; \
            _Pragma("unroll 1") \
            for (uint32_t k16 = 0u; k16 < 8u; ++k16) { \
                uint32_t a0, a1, a2, a3, p0, p1, p2, p3, q0, q1, q2, q3; \
                ldmatrix_x4(a0, a1, a2, a3, sm_a_base + (row_a * 128u + ((k16 * 2u + (lane >> 4)) ^ (row_a & 7u)) * 8u) * 2u); \
                ldmatrix_x4(p0, p1, p2, p3, sm_b_base + (nr0 * 128u + ((k16 * 2u + ((lane >> 3) & 1u)) ^ (nr0 & 7u)) * 8u) * 2u); \
                ldmatrix_x4(q0, q1, q2, q3, sm_b_base + (nr1 * 128u + ((k16 * 2u + ((lane >> 3) & 1u)) ^ (nr1 & 7u)) * 8u) * 2u); \
                mma_m16n8k16_f16(c0, c1, c2, c3, a0, a1, a2, a3, p0, p1); \
                mma_m16n8k16_f16(c4, c5, c6, c7, a0, a1, a2, a3, p2, p3); \
                mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, q0, q1); \
                mma_m16n8k16_f16(d4, d5, d6, d7, a0, a1, a2, a3, q2, q3); \
            } \
            ACC0[0] = fmaf(c0, S_LO, ACC0[0]); ACC0[1] = fmaf(c1, S_LO, ACC0[1]); \
            ACC0[2] = fmaf(c2, S_HI, ACC0[2]); ACC0[3] = fmaf(c3, S_HI, ACC0[3]); \
            ACC0[4] = fmaf(c4, S_LO, ACC0[4]); ACC0[5] = fmaf(c5, S_LO, ACC0[5]); \
            ACC0[6] = fmaf(c6, S_HI, ACC0[6]); ACC0[7] = fmaf(c7, S_HI, ACC0[7]); \
            ACC1[0] = fmaf(d0, S_LO, ACC1[0]); ACC1[1] = fmaf(d1, S_LO, ACC1[1]); \
            ACC1[2] = fmaf(d2, S_HI, ACC1[2]); ACC1[3] = fmaf(d3, S_HI, ACC1[3]); \
            ACC1[4] = fmaf(d4, S_LO, ACC1[4]); ACC1[5] = fmaf(d5, S_LO, ACC1[5]); \
            ACC1[6] = fmaf(d6, S_HI, ACC1[6]); ACC1[7] = fmaf(d7, S_HI, ACC1[7]); \
        } while (0)

        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const float s_lo = (Asc_base != nullptr) ? (fsc * sm_asc[wm * 32u + mi * 16u + g]) : fsc;
            const float s_hi = (Asc_base != nullptr) ? (fsc * sm_asc[wm * 32u + mi * 16u + g + 8u]) : fsc;
            RUN_1X2_FP16(wm * 32u + mi * 16u, s_lo, s_hi, acc[0][mi][0], acc[0][mi][1]);
        }
        __syncthreads();

        if (has_h1) {
            #pragma unroll
            for (uint32_t rs = 0u; rs < 128u; rs += 32u) {
                const uint32_t r = rs + ld_r0;
                const uint32_t c_sw = ld_c ^ (r & 7u);
                cp_async_16_zfill(
                    sm_a_base + (r * 128u + c_sw * 8u) * 2u,
                    A_base + static_cast<uint64_t>(128u + r) * K + bc * 128u + ld_c * 8u, 128u + r < nb);
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const float s_lo = (Asc_base != nullptr) ? (fsc * sm_asc[128u + wm * 32u + mi * 16u + g]) : fsc;
                const float s_hi = (Asc_base != nullptr) ? (fsc * sm_asc[128u + wm * 32u + mi * 16u + g + 8u]) : fsc;
                RUN_1X2_FP16(wm * 32u + mi * 16u, s_lo, s_hi, acc[1][mi][0], acc[1][mi][1]);
            }
            __syncthreads();
        }
        #undef RUN_1X2_FP16
    }

    const uint32_t r0 = br * 128u;
    uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_w + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = make_float2(1.0f, 1.0f), dsu23 = make_float2(1.0f, 1.0f);
    if constexpr (!IS_DOWN) {
        uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_next + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
        dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
        dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
    }

    #pragma unroll
    for (uint32_t mh = 0u; mh < 2u; ++mh) {
        #pragma unroll
        for (uint32_t sub_h = 0u; sub_h < 2u; ++sub_h) {
            const uint32_t m_off = mh * 128u + sub_h * 64u;
            if (m_off < nb) {
                const uint32_t pass_rows = (nb - m_off < 64u) ? (nb - m_off) : 64u;
                if ((wm >> 1) == sub_h) {
                    const uint32_t local_wm = wm & 1u;
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 2u; ++mi) {
                        const uint32_t r_lo = local_wm * 32u + mi * 16u + g;
                        const uint32_t r_hi = r_lo + 8u;
                        #pragma unroll
                        for (uint32_t ni = 0u; ni < 2u; ++ni) {
                            const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                            const uint32_t c_hi = c_lo + 8u;
                            if (r_lo < pass_rows) {
                                float* p = sm_out + r_lo * 128u;
                                p[c_lo + 0u] = acc[mh][mi][ni][0]; p[c_lo + 1u] = acc[mh][mi][ni][1];
                                p[c_hi + 0u] = acc[mh][mi][ni][4]; p[c_hi + 1u] = acc[mh][mi][ni][5];
                            }
                            if (r_hi < pass_rows) {
                                float* p = sm_out + r_hi * 128u;
                                p[c_lo + 0u] = acc[mh][mi][ni][2]; p[c_lo + 1u] = acc[mh][mi][ni][3];
                                p[c_hi + 0u] = acc[mh][mi][ni][6]; p[c_hi + 1u] = acc[mh][mi][ni][7];
                            }
                        }
                    }
                }
                __syncthreads();
                for (uint32_t r_p = warp; r_p < pass_rows; r_p += 16u) {
                    float4 v = *reinterpret_cast<const float4*>(sm_out + r_p * 128u + 4u * lane);
                    tfq5_fwht128_contig4(v, lane);
                    const uint64_t pos = static_cast<uint64_t>(start + m_off + r_p);
                    if constexpr (IS_DOWN) {
                        uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + pos * N + r0;
                        *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                            make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
                    } else {
                        float u0 = fmaxf(v.x * sv01.x, 0.0f), u1 = fmaxf(v.y * sv01.y, 0.0f);
                        float u2 = fmaxf(v.z * sv23.x, 0.0f), u3 = fmaxf(v.w * sv23.y, 0.0f);
                        float4 z = make_float4(
                            bf16_round_f32(u0 * u0) * dsu01.x, bf16_round_f32(u1 * u1) * dsu01.y,
                            bf16_round_f32(u2 * u2) * dsu23.x, bf16_round_f32(u3 * u3) * dsu23.y);
                        tfq5_fwht128_contig4(z, lane);
                        float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                        #pragma unroll
                        for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                        const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
                        const float inv_s = 1.0f / s_bc;
                        __half* dst = reinterpret_cast<__half*>(out_void) + pos * N + r0;
                        *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                            make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                        if (lane == 0u) out_sc[pos * n_br + br] = s_bc;
                    }
                }
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_up_bm256_fp16(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_up, const __half* sv_up, const __half* su_down,
    const uint16_t* lut_fp16, const __half* A_up_rot,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    __half* act_rot, float* act_bc_scale, uint32_t I_full, uint32_t H
) {
    ep8_fused_bm256_fp16_v3_impl<false>(
        vram_W_packed, host_W_packed, sc_up, sv_up, su_down, lut_fp16,
        A_up_rot, nullptr, tasks, num_tasks, act_rot, act_bc_scale, I_full, H);
}

extern "C" __global__ __launch_bounds__(512, 1) void ep8_fused_down_bm256_fp16(
    const uint32_t* vram_W_packed, const uint32_t* host_W_packed,
    const __half* sc_dn, const __half* sv_dn,
    const uint16_t* lut_fp16, const __half* act_rot, const float* act_bc_scale,
    const ErgoTask* tasks, const uint32_t* num_tasks,
    uint16_t* local_down_out, uint32_t H, uint32_t I_full
) {
    ep8_fused_bm256_fp16_v3_impl<true>(
        vram_W_packed, host_W_packed, sc_dn, sv_dn, nullptr, lut_fp16,
        act_rot, act_bc_scale, tasks, num_tasks, local_down_out, nullptr, H, I_full);
}

// Deterministic Split-K reducer + Up Epilogue -> Down Prep (B_exp=1, wave-exact ks in {1,2,3,4}!)
template <bool OUT_FP8>
__device__ __forceinline__ void ep8_up_dsk_epilogue_impl(
    const float* __restrict__ Y_up_sk,
    const __half* __restrict__ sv_up,
    const __half* __restrict__ su_down,
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_offsets,
    void* __restrict__ act_rot_void,
    float* __restrict__ act_bc_scale,
    uint32_t eid,
    uint32_t I_full,
    uint32_t n_br_slice,
    uint32_t max_split_k
) {
    const uint32_t M_e = d_counts[eid];
    if (M_e == 0u) return;
    const uint32_t off_e = d_offsets[eid];
    const uint32_t n_br = I_full >> 7;
    const uint32_t base_tiles = ((M_e + 127u) >> 7) * n_br_slice;
    const uint32_t ks = ep8_choose_dsk_ks(base_tiles, max_split_k);

    const uint64_t plane_elems = static_cast<uint64_t>(M_e) * I_full;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t br_groups = n_br >> 3;
    const uint32_t total_work = M_e * br_groups;

    for (uint32_t wid = blockIdx.x; wid < total_work; wid += gridDim.x) {
        const uint32_t lm = wid / br_groups;
        const uint32_t bg = wid - lm * br_groups;
        const uint32_t br = bg * 8u + warp;
        const uint32_t pos = off_e + lm;
        const uint32_t r0 = br * 128u;

        float4 v = *reinterpret_cast<const float4*>(Y_up_sk + static_cast<uint64_t>(lm) * I_full + r0 + 4u * lane);
        for (uint32_t kp = 1u; kp < ks; ++kp) {
            float4 pv = *reinterpret_cast<const float4*>(
                Y_up_sk + static_cast<uint64_t>(kp) * plane_elems + static_cast<uint64_t>(lm) * I_full + r0 + 4u * lane);
            v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
        }
        tfq5_fwht128_contig4(v, lane);
        uint2 sv_u2  = __ldg(reinterpret_cast<const uint2*>(sv_up   + static_cast<uint64_t>(eid) * I_full + r0 + 4u * lane));
        uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_down + static_cast<uint64_t>(eid) * I_full + r0 + 4u * lane));
        float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));
        float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x)), dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
        float u0 = fmaxf(v.x * sv01.x, 0.0f), u1 = fmaxf(v.y * sv01.y, 0.0f);
        float u2 = fmaxf(v.z * sv23.x, 0.0f), u3 = fmaxf(v.w * sv23.y, 0.0f);
        float4 z = make_float4(
            bf16_round_f32(u0 * u0) * dsu01.x, bf16_round_f32(u1 * u1) * dsu01.y,
            bf16_round_f32(u2 * u2) * dsu23.x, bf16_round_f32(u3 * u3) * dsu23.y);
        tfq5_fwht128_contig4(z, lane);
        float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
        if constexpr (OUT_FP8) {
            const float s_bc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_s = 1.0f / s_bc;
            uint8_t* dst = reinterpret_cast<uint8_t*>(act_rot_void) + static_cast<uint64_t>(pos) * I_full + r0;
            *reinterpret_cast<uint32_t*>(dst + 4u * lane) = f32x4_to_e4m3x4(
                make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
            if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
        } else {
            const float s_bc = (amax > 32768.0f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
            const float inv_s = 1.0f / s_bc;
            __half* dst = reinterpret_cast<__half*>(act_rot_void) + static_cast<uint64_t>(pos) * I_full + r0;
            *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
            if (lane == 0u) act_bc_scale[static_cast<uint64_t>(pos) * n_br + br] = s_bc;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void ep8_up_dsk_epilogue_fp16(
    const float* Y_up_sk, const __half* sv_up, const __half* su_down,
    const uint32_t* d_counts, const uint32_t* d_offsets,
    __half* act_rot, float* act_bc_scale, uint32_t eid, uint32_t I_full, uint32_t n_br_slice, uint32_t max_split_k
) {
    ep8_up_dsk_epilogue_impl<false>(Y_up_sk, sv_up, su_down, d_counts, d_offsets, act_rot, act_bc_scale, eid, I_full, n_br_slice, max_split_k);
}

extern "C" __global__ __launch_bounds__(256, 4) void ep8_up_dsk_epilogue_fp8(
    const float* Y_up_sk, const __half* sv_up, const __half* su_down,
    const uint32_t* d_counts, const uint32_t* d_offsets,
    uint8_t* act_rot, float* act_bc_scale, uint32_t eid, uint32_t I_full, uint32_t n_br_slice, uint32_t max_split_k
) {
    ep8_up_dsk_epilogue_impl<true>(Y_up_sk, sv_up, su_down, d_counts, d_offsets, act_rot, act_bc_scale, eid, I_full, n_br_slice, max_split_k);
}

extern "C" __global__ __launch_bounds__(256, 2) void ep8_dn_dsk_fwht_rmsnorm_accum(
    const float* __restrict__ Y_dn_sk,
    const __half* __restrict__ sv_dn,
    const float* __restrict__ expert_out_norm,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_tok_ids,
    const int32_t* __restrict__ sorted_route_idx,
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_offsets,
    float* __restrict__ out_acc,
    uint32_t eid,
    uint32_t H,
    uint32_t n_br_slice,
    uint32_t max_split_k,
    float eps,
    float extra_scale
) {
    const uint32_t M_e = d_counts[eid];
    if (M_e == 0u) return;
    const uint32_t off_e = d_offsets[eid];
    const uint32_t base_tiles = ((M_e + 127u) >> 7) * n_br_slice;
    const uint32_t ks = ep8_choose_dsk_ks(base_tiles, max_split_k);

    const uint64_t plane_elems = static_cast<uint64_t>(M_e) * H;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ float s_warp_sq[8];

    const __half* sv_row = sv_dn + static_cast<uint64_t>(eid) * H;
    const float* norm_row = expert_out_norm + static_cast<uint64_t>(eid) * H;

    for (uint32_t lm = blockIdx.x; lm < M_e; lm += gridDim.x) {
        const uint32_t pos = off_e + lm;
        const uint32_t tok = static_cast<uint32_t>(sorted_tok_ids[pos]);
        const uint32_t ridx = static_cast<uint32_t>(sorted_route_idx[pos]);
        const float w = topk_weights[ridx] * extra_scale;

        float4 x_reg[8];
        float local_sq = 0.0f;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            const uint32_t col = (bi * 8u + warp) * 128u + 4u * lane;
            float4 v = *reinterpret_cast<const float4*>(Y_dn_sk + static_cast<uint64_t>(lm) * H + col);
            for (uint32_t kp = 1u; kp < ks; ++kp) {
                float4 pv = *reinterpret_cast<const float4*>(
                    Y_dn_sk + static_cast<uint64_t>(kp) * plane_elems + static_cast<uint64_t>(lm) * H + col);
                v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
            }
            tfq5_fwht128_contig4(v, lane);
            uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_row + col));
            float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));
            float4 x = make_float4(
                bf16_round_f32(v.x * sv01.x), bf16_round_f32(v.y * sv01.y),
                bf16_round_f32(v.z * sv23.x), bf16_round_f32(v.w * sv23.y));
            x_reg[bi] = x;
            local_sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, local_sq))));
        }
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, d);
        if (lane == 0u) s_warp_sq[warp] = local_sq;
        __syncthreads();
        float total_sq = (lane < 8u) ? s_warp_sq[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, d);
        total_sq = __shfl_sync(0xFFFFFFFFu, total_sq, 0);
        const float rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + eps);

        float* dst_row = out_acc + static_cast<uint64_t>(tok) * H;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            const uint32_t col = (bi * 8u + warp) * 128u + 4u * lane;
            float4 sc = __ldg(reinterpret_cast<const float4*>(norm_row + col));
            float4 x = x_reg[bi];
            float4 cur = *reinterpret_cast<const float4*>(dst_row + col);
            cur.x = fmaf(bf16_round_f32(x.x * rstd * sc.x), w, cur.x);
            cur.y = fmaf(bf16_round_f32(x.y * rstd * sc.y), w, cur.y);
            cur.z = fmaf(bf16_round_f32(x.z * rstd * sc.z), w, cur.z);
            cur.w = fmaf(bf16_round_f32(x.w * rstd * sc.w), w, cur.w);
            *reinterpret_cast<float4*>(dst_row + col) = cur;
        }
        __syncthreads();
    }
}

// ============================================================================
// Section 4: Wave-5 EP8 Dynamic Decode LRU (for cold local experts [R..E_local-1])
//   - Static hot local experts [0..R-1] are permanently pinned in VRAM slots [0..R-1].
//   - Cold local experts [R..E_local-1] live contiguously in host_W_packed[0..C-1]
//     with uncached expert_to_slot[e] = -(e - R) - 2 (natively read by Section 3!).
//   - Dynamic decode LRU slots [R..max_slots-1] cache active cold experts across
//     decode steps without ever evicting [0..R-1] or same-step hits.
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 2) void ep8_decode_lru_plan(
    const int32_t* __restrict__ topk_ids,          // [max_tokens * top_k]
    const int32_t* __restrict__ valid_tokens_ptr,  // [1] or nullptr
    const int32_t* __restrict__ global_to_local,   // [E_global] or nullptr
    const int32_t* __restrict__ active_slots_ptr,  // [1] or nullptr (Elastic VMM v2!)
    int32_t* __restrict__ expert_to_slot,          // [E_local] in-out
    int32_t* __restrict__ slot_to_expert,          // [max_slots] in-out
    int64_t* __restrict__ slot_stamp,              // [max_slots] in-out
    int64_t* __restrict__ lru_clock,               // [1] in-out
    int32_t* __restrict__ miss_cold_idx,           // [E_local] out
    int32_t* __restrict__ miss_dst_slot,           // [E_local] out
    uint32_t* __restrict__ num_misses_out,         // [1] out
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t static_hot,
    uint32_t max_slots,
    int32_t allow_evict,
    const uint64_t* __restrict__ pinned_slot_mask_ptr
) {
    __shared__ uint32_t sm_hit[MAX_LOCAL_EXPERTS];
    const uint32_t tid = threadIdx.x;
    if (tid < MAX_LOCAL_EXPERTS) sm_hit[tid] = 0u;
    __syncthreads();

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;
    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t ge = topk_ids[r];
        if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
            int32_t le = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (le >= static_cast<int32_t>(static_hot) && static_cast<uint32_t>(le) < num_local_experts) {
                sm_hit[le] = 1u;
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t eff_slots = max_slots;
        if (active_slots_ptr != nullptr) {
            int32_t as = active_slots_ptr[0];
            if (as < 1) as = 1;
            if (static_cast<uint32_t>(as) < eff_slots) eff_slots = static_cast<uint32_t>(as);
        }
        // Elastic VMM shrink cleanup: invalidate any slots >= eff_slots
        for (uint32_t s = eff_slots; s < max_slots; ++s) {
            int32_t oe = slot_to_expert[s];
            if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
                if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
            }
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
        }
        for (uint32_t le = static_hot; le < num_local_experts; ++le) {
            int32_t sl = expert_to_slot[le];
            if (sl >= static_cast<int32_t>(eff_slots)) expert_to_slot[le] = -1;
        }

        int64_t clk = lru_clock[0] + 1;
        lru_clock[0] = clk;
        uint32_t n_miss = 0u;

        // First touch all hit cold experts already in dynamic LRU slots so none can be evicted this step.
        for (uint32_t le = static_hot; le < num_local_experts; ++le) {
            if (!sm_hit[le]) continue;
            int32_t slot = expert_to_slot[le];
            if (slot >= static_cast<int32_t>(static_hot) && static_cast<uint32_t>(slot) < eff_slots) {
                slot_stamp[slot] = clk;
            }
        }

        const uint64_t pinned_slot_mask = (pinned_slot_mask_ptr != nullptr) ? pinned_slot_mask_ptr[0] : 0ull;
        // Fill misses into dynamic LRU slots [static_hot .. eff_slots - 1]
        uint32_t n_cold_fill = 0u;
        if (allow_evict > 0 && eff_slots > static_hot) {
            for (uint32_t le = static_hot; le < num_local_experts; ++le) {
                if (!sm_hit[le]) continue;
                int32_t slot = expert_to_slot[le];
                if (slot >= 0) continue;

                int32_t best_s = -1;
                int64_t best_ts = 0x7fffffffffffffffLL;
                int32_t best_old_e = -1;
                for (uint32_t s = static_hot; s < eff_slots; ++s) {
                    if (s < 64u && ((pinned_slot_mask >> s) & 1ull) != 0ull) continue;
                    int64_t ts = slot_stamp[s];
                    if (ts >= clk) continue;  // never evict a same-step hit or same-step fill
                    if (allow_evict == 2 && ts > 0) continue;  // fill-free-only
                    if (ts == 0) {
                        best_s = static_cast<int32_t>(s);
                        best_ts = 0;
                        break;
                    }
                    int32_t oe = slot_to_expert[s];
                    // Strictly oldest timestamp first; break ties by evicting COLDEST census expert (highest oe), NEVER slot 0!
                    if (ts < best_ts || (ts == best_ts && oe > best_old_e)) {
                        best_ts = ts;
                        best_old_e = oe;
                        best_s = static_cast<int32_t>(s);
                    }
                }
                if (best_s < 0) break;

                int32_t old_e = slot_to_expert[best_s];
                if (old_e >= static_cast<int32_t>(static_hot) && static_cast<uint32_t>(old_e) < num_local_experts) {
                    expert_to_slot[old_e] = -static_cast<int32_t>(old_e - static_hot) - 2;
                }
                expert_to_slot[le] = best_s;
                slot_to_expert[best_s] = static_cast<int32_t>(le);
                if (best_ts == 0) {
                    // Census-ranked initial stamp so hotter census experts (lower le) are never evicted first!
                    slot_stamp[best_s] = clk + static_cast<int64_t>(num_local_experts - le);
                    n_cold_fill++;
                } else {
                    slot_stamp[best_s] = clk;
                }
                miss_cold_idx[n_miss] = static_cast<int32_t>(le - static_hot);
                miss_dst_slot[n_miss] = best_s;
                n_miss++;
            }
        }
        if (n_cold_fill > 0u) {
            lru_clock[0] = clk + static_cast<int64_t>(num_local_experts);
        }
        num_misses_out[0] = n_miss;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void ep8_decode_lru_gather(
    const uint4* __restrict__ host_W_packed,       // [C, u4_per_expert]
    uint4* __restrict__ vram_W_packed,             // [max_slots, u4_per_expert]
    const int32_t* __restrict__ miss_cold_idx,
    const int32_t* __restrict__ miss_dst_slot,
    const uint32_t* __restrict__ num_misses_ptr,
    uint64_t u4_per_expert
) {
    const uint32_t n_miss = num_misses_ptr[0];
    if (n_miss == 0u) return;

    constexpr uint64_t CHUNK_U4 = 1024ull;
    const uint32_t chunks_per_e = static_cast<uint32_t>((u4_per_expert + CHUNK_U4 - 1ull) / CHUNK_U4);
    const uint32_t total_chunks = n_miss * chunks_per_e;
    const uint32_t tid = threadIdx.x;

    for (uint32_t cid = blockIdx.x; cid < total_chunks; cid += gridDim.x) {
        const uint32_t m = cid / chunks_per_e;
        const uint32_t c = cid - m * chunks_per_e;
        const uint64_t base = static_cast<uint64_t>(c) * CHUNK_U4;
        const uint4* src = host_W_packed + static_cast<uint64_t>(miss_cold_idx[m]) * u4_per_expert + base;
        uint4* dst = vram_W_packed + static_cast<uint64_t>(miss_dst_slot[m]) * u4_per_expert + base;

        if (base + CHUNK_U4 <= u4_per_expert) {
            uint4 v0 = __ldcs(src + tid +   0u);
            uint4 v1 = __ldcs(src + tid + 256u);
            uint4 v2 = __ldcs(src + tid + 512u);
            uint4 v3 = __ldcs(src + tid + 768u);
            dst[tid +   0u] = v0;
            dst[tid + 256u] = v1;
            dst[tid + 512u] = v2;
            dst[tid + 768u] = v3;
        } else {
            const uint64_t rem = u4_per_expert - base;
            for (uint64_t off = tid; off < rem; off += 256ull) {
                dst[off] = __ldcs(src + off);
            }
        }
    }
}

// Dynamic Full-LRU Prefill Staging Planner (v5b-EP8 / EP4-safe MAX_LOCAL_EXPERTS=64):
// Packs all 13 planning slices into a single 1536-int32 scratch tensor plan_buf:
//   [   0.. 255]: pass1_g2l   (resident VRAM local expert id or -1)
//   [ 256.. 511]: pass2_g2l   (staged cold local expert id or -1)
//   [ 512.. 575]: pass1_e2s   (VRAM slot 0..max_slots-1 or -1; up to 64 local experts)
//   [ 576.. 639]: pass2_e2s   (stage_buf slot 0..stage_cap-1 or -1)
//   [ 640.. 703]: fill_src    (cold-boot fill host index)
//   [ 704.. 767]: fill_dst    (cold-boot fill vram slot)
//   [ 768.. 831]: stage_a_src
//   [ 832.. 895]: stage_a_dst
//   [ 896.. 959]: stage_b_src
//   [ 960..1023]: stage_b_dst
//   [1024..1087]: all_e2s     (combined VRAM >=0 / stage <=-2 / host -1 map)
//   [1088]:       num_fill
//   [1089]:       num_a
//   [1090]:       num_b
extern "C" __global__ __launch_bounds__(256, 2) void ep8_prefill_stage_plan(
    const int32_t* __restrict__ global_to_local,   // [num_global_experts]
    const int32_t* __restrict__ active_slots_ptr,  // [1] or nullptr (Elastic VMM)
    int32_t* __restrict__ expert_to_slot,          // [num_local_experts] in-out
    int32_t* __restrict__ slot_to_expert,          // [max_slots] in-out
    int64_t* __restrict__ slot_stamp,              // [max_slots] in-out
    int64_t* __restrict__ lru_clock,               // [1] in-out
    int32_t* __restrict__ plan_buf,                // [1536] out
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t stage_cap,
    uint32_t half_a_cap,
    uint32_t k_spare
) {
    const uint32_t tid = threadIdx.x;
    int32_t* pass1_g2l   = plan_buf + 0;
    int32_t* pass2_g2l   = plan_buf + 256;
    int32_t* pass1_e2s   = plan_buf + 512;
    int32_t* pass2_e2s   = plan_buf + 576;
    int32_t* fill_src    = plan_buf + 640;
    int32_t* fill_dst    = plan_buf + 704;
    int32_t* stage_a_src = plan_buf + 768;
    int32_t* stage_a_dst = plan_buf + 832;
    int32_t* stage_b_src = plan_buf + 896;
    int32_t* stage_b_dst = plan_buf + 960;
    int32_t* all_e2s     = plan_buf + 1024;

    if (tid == 0u) {
        uint32_t eff_slots = max_slots;
        if (active_slots_ptr != nullptr) {
            int32_t as = active_slots_ptr[0];
            if (as < 1) as = 1;
            if (static_cast<uint32_t>(as) < eff_slots) eff_slots = static_cast<uint32_t>(as);
        }
        const uint32_t eff_k_spare = (k_spare < eff_slots) ? k_spare : 0u;
        const uint32_t live_cap = eff_slots - eff_k_spare;

        int64_t clk = lru_clock[0] + 1;
        lru_clock[0] = clk;

        // 0. Elastic VMM shrink cleanup: invalidate any slots >= eff_slots
        for (uint32_t s = eff_slots; s < max_slots; ++s) {
            int32_t oe = slot_to_expert[s];
            if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
                if (expert_to_slot[oe] == static_cast<int32_t>(s)) {
                    expert_to_slot[oe] = -1;
                }
            }
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
        }
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            int32_t sl = expert_to_slot[le];
            if (sl >= static_cast<int32_t>(eff_slots)) {
                expert_to_slot[le] = -1;
            }
        }

        // 1. Cold-boot / Elastic-grow fill: populate empty VRAM slots up to live_cap (preserving eff_k_spare spares!)
        uint32_t n_res = 0u;
        for (uint32_t s = 0u; s < eff_slots; ++s) {
            if (slot_to_expert[s] >= 0) n_res++;
        }
        uint32_t n_fill = 0u;
        for (uint32_t s = 0u; s < eff_slots && n_res < live_cap; ++s) {
            if (slot_to_expert[s] >= 0) continue;
            int32_t pick = -1;
            for (uint32_t le = 0u; le < num_local_experts; ++le) {
                if (expert_to_slot[le] < 0) {
                    pick = static_cast<int32_t>(le);
                    break;
                }
            }
            if (pick < 0) break;
            expert_to_slot[pick] = static_cast<int32_t>(s);
            slot_to_expert[s] = pick;
            // Census-ranked initial timestamps: hottest expert (pick=0) gets highest stamp, coldest gets lowest!
            slot_stamp[s] = clk + static_cast<int64_t>(num_local_experts - static_cast<uint32_t>(pick));
            fill_src[n_fill] = pick;
            fill_dst[n_fill] = static_cast<int32_t>(s);
            n_fill++;
            n_res++;
        }
        if (n_fill > 0u) {
            lru_clock[0] = clk + static_cast<int64_t>(num_local_experts);
        }

        // 2. Partition all num_local_experts into Pass 1 (resident VRAM) and Pass 2 (stage_buf <= -2 | host -1).
        uint32_t n_miss = 0u;
        uint32_t n_a = 0u;
        uint32_t n_b = 0u;
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            int32_t sl = expert_to_slot[le];
            if (sl >= 0 && static_cast<uint32_t>(sl) < eff_slots) {
                pass1_e2s[le] = sl;
                pass2_e2s[le] = -1;
                all_e2s[le]   = sl;
            } else if (n_miss < stage_cap) {
                int32_t st_code = -static_cast<int32_t>(n_miss) - 2;
                pass1_e2s[le] = -1;
                pass2_e2s[le] = st_code;
                all_e2s[le]   = st_code;
                if (n_a < half_a_cap) {
                    stage_a_src[n_a] = static_cast<int32_t>(le);
                    stage_a_dst[n_a] = static_cast<int32_t>(n_miss);
                    n_a++;
                } else {
                    stage_b_src[n_b] = static_cast<int32_t>(le);
                    stage_b_dst[n_b] = static_cast<int32_t>(n_miss);
                    n_b++;
                }
                n_miss++;
            } else {
                // Elastic overflow beyond stage_cap: 3-pointer p5k kernel reads host_W_packed[le] directly!
                pass1_e2s[le] = -1;
                pass2_e2s[le] = -1;
                all_e2s[le]   = -1;
            }
        }
        plan_buf[1088] = static_cast<int32_t>(n_fill);
        plan_buf[1089] = static_cast<int32_t>(n_a);
        plan_buf[1090] = static_cast<int32_t>(n_b);
    }
    __syncthreads();

    // 3. Parallel 256-thread build of pass1_g2l and pass2_g2l (pass2 covers BOTH staged <=-2 and host -1!).
    for (uint32_t g = tid; g < num_global_experts; g += 256u) {
        int32_t le = global_to_local[g];
        if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) {
            pass1_g2l[g] = (pass1_e2s[le] >= 0) ? le : -1;
            pass2_g2l[g] = (pass1_e2s[le] < 0) ? le : -1;
        } else {
            pass1_g2l[g] = -1;
            pass2_g2l[g] = -1;
        }
    }
}


// === EngA-v4 F16Acc + p5k3_up_prep_fast_a64 + ep8_sm_copy_coalesced ===
using TaskDesc = ErgoTask;
__device__ __forceinline__ void st_cs_u4(uint4* p, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"
    );
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Unpack 4 u32 (two m16n8k32 f16 results = 16x16 tile) and FMA into FP32 acc[8]
__device__ __forceinline__ void accum_f16_16x16_scaled(
    float (&acc)[8],
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    float s_lo, float s_hi
) {
    float2 f0 = __half22float2(u32_to_h2(c0));
    float2 f1 = __half22float2(u32_to_h2(c1));
    float2 f2 = __half22float2(u32_to_h2(c2));
    float2 f3 = __half22float2(u32_to_h2(c3));
    acc[0] = fmaf(f0.x, s_lo, acc[0]);
    acc[1] = fmaf(f0.y, s_lo, acc[1]);
    acc[2] = fmaf(f1.x, s_hi, acc[2]);
    acc[3] = fmaf(f1.y, s_hi, acc[3]);
    acc[4] = fmaf(f2.x, s_lo, acc[4]);
    acc[5] = fmaf(f2.y, s_lo, acc[5]);
    acc[6] = fmaf(f3.x, s_hi, acc[6]);
    acc[7] = fmaf(f3.y, s_hi, acc[7]);
}

// Separable contiguous 128-point orthonormal FWHT: H_128 = H_32 (x) H_4.
template <uint32_t BM, bool IS_DOWN, bool DIRECT_SCATTER>
__device__ __forceinline__ void p5k_fused_bm_f16acc_impl(
    const uint32_t* __restrict__ vram_W_packed,
    const uint32_t* __restrict__ stage_W_packed,
    const uint32_t* __restrict__ host_W_packed,
    const __half* __restrict__ sc_w,
    const __half* __restrict__ sv_w,
    const __half* __restrict__ su_next,
    const uint8_t* __restrict__ lut_e4m3,
    const uint8_t* __restrict__ A_rot,
    const float* __restrict__ A_sc,
    const int32_t* __restrict__ sorted_ridx,
    const TaskDesc* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    void* __restrict__ out_void,
    float* __restrict__ out_sc,
    uint32_t N,
    uint32_t K
) {
    static_assert(BM == 256u || BM == 320u, "BM must be 256 or 320");
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = N >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = K >> 7;

    const TaskDesc task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const int32_t slot = task.slot;
    const uint32_t start = task.start, nb = task.count;

    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t wm = warp >> 2, wn = warp & 3u;
    const uint32_t g = lane >> 2, t = lane & 3u;

    extern __shared__ uint8_t sm_dyn[];
    uint32_t* sm_lut   = reinterpret_cast<uint32_t*>(sm_dyn);
    float*    sm_asc   = reinterpret_cast<float*>(sm_dyn + 8192u);
    uint32_t* sm_wraw  = reinterpret_cast<uint32_t*>(sm_dyn + 9728u);
    uint8_t*  sm_b     = sm_dyn + 15872u;
    float*    sm_out   = reinterpret_cast<float*>(sm_dyn + 15872u);

    for (uint32_t i = tid; i < 2048u; i += 512u) sm_lut[i] = static_cast<uint32_t>(lut_e4m3[i]);

    const uint64_t mat_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint64_t slab_words = mat_words * 2ull;
    const uint32_t* W_rb = ((slot >= 0)
        ? (vram_W_packed + static_cast<uint64_t>(slot) * slab_words)
        : ((slot <= -2 && stage_W_packed != nullptr)
            ? (stage_W_packed + static_cast<uint64_t>(-slot - 2) * slab_words)
            : (host_W_packed + static_cast<uint64_t>(eid) * slab_words)))
        + (IS_DOWN ? mat_words : 0ull)
        + static_cast<uint64_t>(br) * n_bc * BLK_WORDS;
    const __half* sc_row = sc_w + (static_cast<uint64_t>(eid) * n_br + br) * n_bc;
    const uint8_t* A_base = A_rot + static_cast<uint64_t>(start) * K;
    const float*   Asc_base = A_sc + static_cast<uint64_t>(start) * n_bc;

    const uint32_t sm_w_base = smem_u32addr(sm_wraw);
    const uint32_t sm_b_base = smem_u32addr(sm_b);
    const bool has_h1 = (nb > 128u);
    const bool has_h2 = (BM == 320u) && (nb > 256u);

    // Prefetch bc=0 packed TFQ5 block (6144 B = 384 x 16B) right away!
    if (tid < 384u) {
        cp_async_16_zfill(sm_w_base + tid * 16u, W_rb + tid * 4u, true);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float acc[2][2][2][8];
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[mh][mi][ni][k] = 0.0f;

    float acc2[2][8];
    if constexpr (BM == 320u) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc2[ni][k] = 0.0f;
    }

    const uint32_t ld_r0 = tid >> 3;
    const uint32_t ld_r1 = ld_r0 + 64u;
    const uint32_t ld_c  = tid & 7u;
    const uint32_t a_off0 = ld_r0 * 128u + (ld_c ^ (ld_r0 & 7u)) * 16u;
    const uint32_t a_off1 = ld_r1 * 128u + (ld_c ^ (ld_r1 & 7u)) * 16u;
    const uint32_t dec_tr8 = warp & 7u;
    const uint32_t tc0 = (warp >> 3) * 4u;
    const uint32_t r_lo_dec = dec_tr8 * 16u + g;
    const uint32_t r_hi_dec = r_lo_dec + 8u;

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if (tid < BM) {
            sm_asc[tid] = (tid < nb) ? __ldg(&Asc_base[static_cast<uint64_t>(tid) * n_bc + bc]) : 1.0f;
        }
        {
            const uint32_t k_off = bc * 128u + ld_c * 16u;
            cp_async_16_zfill(sm_b_base + 16384u + a_off0, A_base + static_cast<uint64_t>(ld_r0) * K + k_off, ld_r0 < nb);
            cp_async_16_zfill(sm_b_base + 16384u + a_off1, A_base + static_cast<uint64_t>(ld_r1) * K + k_off, ld_r1 < nb);
            if (has_h1) {
                cp_async_16_zfill(sm_b_base + 32768u + a_off0, A_base + static_cast<uint64_t>(128u + ld_r0) * K + k_off, 128u + ld_r0 < nb);
                cp_async_16_zfill(sm_b_base + 32768u + a_off1, A_base + static_cast<uint64_t>(128u + ld_r1) * K + k_off, 128u + ld_r1 < nb);
            }
            if constexpr (BM == 320u) {
                if (has_h2) {
                    cp_async_16_zfill(sm_b_base + 49152u + a_off0, A_base + static_cast<uint64_t>(256u + ld_r0) * K + k_off, 256u + ld_r0 < nb);
                }
            }
            cp_async_commit();
        }

        // Decode 64 TFQ5 tiles from SMEM sm_wraw -> sm_b (0 DRAM latency!)
        {
            #pragma unroll 1
            for (uint32_t dt = 0u; dt < 4u; ++dt) {
                const uint32_t tc8 = tc0 + dt;
                uint32_t w_cur = (lane < 24u) ? sm_wraw[(tc8 * 8u + dec_tr8) * TW + lane] : 0u;
                uint32_t b_lo, b_hi;
                tfq5_decode_b_e4m3_contig4(w_cur, sm_lut, lane, b_lo, b_hi);
                *reinterpret_cast<uint32_t*>(sm_b + r_lo_dec * 128u + (tc8 ^ (r_lo_dec & 7u)) * 16u + t * 4u) = b_lo;
                *reinterpret_cast<uint32_t*>(sm_b + r_hi_dec * 128u + (tc8 ^ (r_hi_dec & 7u)) * 16u + t * 4u) = b_hi;
            }
        }
        cp_async_wait<0>();
        __syncthreads();

        // Prefetch NEXT bc's 6 KiB TFQ5 packed weights OVERLAPPED WITH FULL-RATE MMA!
        if (bc + 1u < n_bc) {
            if (tid < 384u) {
                cp_async_16_zfill(sm_w_base + tid * 16u, W_rb + static_cast<uint64_t>(bc + 1u) * BLK_WORDS + tid * 4u, true);
            }
            cp_async_commit();
        }

        const float fsc = __half2float(__ldg(&sc_row[bc]));

        #define RUN_PAIR_F16ACC(SM_A_PTR, ROW_BASE, S_LO, S_HI, ACC0, ACC1) do { \
            const uint32_t row_a = (ROW_BASE) + (lane & 15u); \
            const uint32_t nr0 = wn * 32u + ((lane >> 4) * 8u + (lane & 7u)); \
            const uint32_t nr1 = nr0 + 16u; \
            uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u; \
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u; \
            _Pragma("unroll 1") \
            for (uint32_t k32 = 0u; k32 < 4u; ++k32) { \
                uint32_t a0, a1, a2, a3, p0, p1, p2, p3, q0, q1, q2, q3; \
                ldmatrix_x4(a0, a1, a2, a3, (SM_A_PTR) + row_a * 128u + ((k32 * 2u + (lane >> 4)) ^ (row_a & 7u)) * 16u); \
                ldmatrix_x4(p0, p1, p2, p3, sm_b_base + nr0 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr0 & 7u)) * 16u); \
                ldmatrix_x4(q0, q1, q2, q3, sm_b_base + nr1 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr1 & 7u)) * 16u); \
                mma_m16n8k32_e4m3_f16(c0, c1, a0, a1, a2, a3, p0, p1); \
                mma_m16n8k32_e4m3_f16(c2, c3, a0, a1, a2, a3, p2, p3); \
                mma_m16n8k32_e4m3_f16(d0, d1, a0, a1, a2, a3, q0, q1); \
                mma_m16n8k32_e4m3_f16(d2, d3, a0, a1, a2, a3, q2, q3); \
            } \
            accum_f16_16x16_scaled((ACC0), c0, c1, c2, c3, (S_LO), (S_HI)); \
            accum_f16_16x16_scaled((ACC1), d0, d1, d2, d3, (S_LO), (S_HI)); \
        } while (0)

        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const float s_lo = fsc * sm_asc[wm * 32u + mi * 16u + g];
            const float s_hi = fsc * sm_asc[wm * 32u + mi * 16u + g + 8u];
            RUN_PAIR_F16ACC(sm_b_base + 16384u, wm * 32u + mi * 16u, s_lo, s_hi, acc[0][mi][0], acc[0][mi][1]);
        }
        if (has_h1) {
            #pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const float s_lo = fsc * sm_asc[128u + wm * 32u + mi * 16u + g];
                const float s_hi = fsc * sm_asc[128u + wm * 32u + mi * 16u + g + 8u];
                RUN_PAIR_F16ACC(sm_b_base + 32768u, wm * 32u + mi * 16u, s_lo, s_hi, acc[1][mi][0], acc[1][mi][1]);
            }
        }
        if constexpr (BM == 320u) {
            if (has_h2) {
                const float s_lo = fsc * sm_asc[256u + wm * 16u + g];
                const float s_hi = fsc * sm_asc[256u + wm * 16u + g + 8u];
                RUN_PAIR_F16ACC(sm_b_base + 49152u, wm * 16u, s_lo, s_hi, acc2[0], acc2[1]);
            }
        }
        #undef RUN_PAIR_F16ACC

        if (bc + 1u < n_bc) cp_async_wait<0>();
        __syncthreads();
    }

    const uint32_t r0 = br * 128u;
    uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_w + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
    float2 sv01 = __half22float2(u32_to_h2(sv_u2.x)), sv23 = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = make_float2(1.0f, 1.0f), dsu23 = make_float2(1.0f, 1.0f);
    if constexpr (!IS_DOWN) {
        uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_next + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
        dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
        dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
    }

    auto emit_epilogue_quarter = [&](uint32_t m_off, uint32_t pass_rows) {
        for (uint32_t r_p = warp; r_p < pass_rows; r_p += 16u) {
            float4 v = *reinterpret_cast<const float4*>(sm_out + r_p * 128u + 4u * lane);
            tfq5_fwht128_contig4(v, lane);
            const uint64_t pos = static_cast<uint64_t>(start + m_off + r_p);
            if constexpr (IS_DOWN) {
                const uint64_t dst_row = DIRECT_SCATTER ? static_cast<uint64_t>(sorted_ridx[pos]) : pos;
                uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + dst_row * N + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            } else {
                float u0 = fmaxf(v.x * sv01.x, 0.0f), u1 = fmaxf(v.y * sv01.y, 0.0f);
                float u2 = fmaxf(v.z * sv23.x, 0.0f), u3 = fmaxf(v.w * sv23.y, 0.0f);
                float4 z = make_float4(
                    bf16_round_f32(u0 * u0) * dsu01.x, bf16_round_f32(u1 * u1) * dsu01.y,
                    bf16_round_f32(u2 * u2) * dsu23.x, bf16_round_f32(u3 * u3) * dsu23.y);
                tfq5_fwht128_contig4(z, lane);
                float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                const float s_bc = (amax > 0.0f) ? (amax * (1.0f / 64.0f)) : 1.0f;
                const float inv_s = 1.0f / s_bc;
                uint8_t* dst = reinterpret_cast<uint8_t*>(out_void) + pos * N + r0;
                *reinterpret_cast<uint32_t*>(dst + 4u * lane) = f32x4_to_e4m3x4(
                    make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                if (lane == 0u) out_sc[pos * n_br + br] = s_bc;
            }
        }
    };

    #pragma unroll
    for (uint32_t mh = 0u; mh < 2u; ++mh) {
        #pragma unroll
        for (uint32_t sub_h = 0u; sub_h < 2u; ++sub_h) {
            const uint32_t m_off = mh * 128u + sub_h * 64u;
            if (m_off < nb) {
                const uint32_t pass_rows = (nb - m_off < 64u) ? (nb - m_off) : 64u;
                if ((wm >> 1) == sub_h) {
                    const uint32_t local_wm = wm & 1u;
                    #pragma unroll
                    for (uint32_t mi = 0u; mi < 2u; ++mi) {
                        const uint32_t r_lo = local_wm * 32u + mi * 16u + g;
                        const uint32_t r_hi = r_lo + 8u;
                        #pragma unroll
                        for (uint32_t ni = 0u; ni < 2u; ++ni) {
                            const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                            const uint32_t c_hi = c_lo + 8u;
                            if (r_lo < pass_rows) {
                                float* p = sm_out + r_lo * 128u;
                                p[c_lo + 0u] = acc[mh][mi][ni][0]; p[c_lo + 1u] = acc[mh][mi][ni][1];
                                p[c_hi + 0u] = acc[mh][mi][ni][4]; p[c_hi + 1u] = acc[mh][mi][ni][5];
                            }
                            if (r_hi < pass_rows) {
                                float* p = sm_out + r_hi * 128u;
                                p[c_lo + 0u] = acc[mh][mi][ni][2]; p[c_lo + 1u] = acc[mh][mi][ni][3];
                                p[c_hi + 0u] = acc[mh][mi][ni][6]; p[c_hi + 1u] = acc[mh][mi][ni][7];
                            }
                        }
                    }
                }
                __syncthreads();
                emit_epilogue_quarter(m_off, pass_rows);
                __syncthreads();
            }
        }
    }
    if constexpr (BM == 320u) {
        if (has_h2) {
            const uint32_t pass_rows = nb - 256u;
            const uint32_t r_lo = wm * 16u + g;
            const uint32_t r_hi = r_lo + 8u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                const uint32_t c_hi = c_lo + 8u;
                if (r_lo < pass_rows) {
                    float* p = sm_out + r_lo * 128u;
                    p[c_lo + 0u] = acc2[ni][0]; p[c_lo + 1u] = acc2[ni][1];
                    p[c_hi + 0u] = acc2[ni][4]; p[c_hi + 1u] = acc2[ni][5];
                }
                if (r_hi < pass_rows) {
                    float* p = sm_out + r_hi * 128u;
                    p[c_lo + 0u] = acc2[ni][2]; p[c_lo + 1u] = acc2[ni][3];
                    p[c_hi + 0u] = acc2[ni][6]; p[c_hi + 1u] = acc2[ni][7];
                }
            }
            __syncthreads();
            emit_epilogue_quarter(256u, pass_rows);
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void p5k_fused_up_bm256_f16acc(
    const uint32_t* vram_W, const uint32_t* stage_W, const uint32_t* host_W,
    const __half* sc_up, const __half* sv_up, const __half* su_dn,
    const uint8_t* lut_e4m3, const uint8_t* A_rot, const float* A_sc,
    const TaskDesc* tasks, const uint32_t* num_tasks,
    uint8_t* act_rot, float* act_sc, uint32_t N, uint32_t K
) {
    p5k_fused_bm_f16acc_impl<256u, false, false>(
        vram_W, stage_W, host_W, sc_up, sv_up, su_dn, lut_e4m3, A_rot, A_sc, nullptr,
        tasks, num_tasks, act_rot, act_sc, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void p5k_fused_up_bm320_f16acc(
    const uint32_t* vram_W, const uint32_t* stage_W, const uint32_t* host_W,
    const __half* sc_up, const __half* sv_up, const __half* su_dn,
    const uint8_t* lut_e4m3, const uint8_t* A_rot, const float* A_sc,
    const TaskDesc* tasks, const uint32_t* num_tasks,
    uint8_t* act_rot, float* act_sc, uint32_t N, uint32_t K
) {
    p5k_fused_bm_f16acc_impl<320u, false, false>(
        vram_W, stage_W, host_W, sc_up, sv_up, su_dn, lut_e4m3, A_rot, A_sc, nullptr,
        tasks, num_tasks, act_rot, act_sc, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void p5k_fused_down_bm256_f16acc(
    const uint32_t* vram_W, const uint32_t* stage_W, const uint32_t* host_W,
    const __half* sc_dn, const __half* sv_dn,
    const uint8_t* lut_e4m3, const uint8_t* act_rot, const float* act_sc,
    const TaskDesc* tasks, const uint32_t* num_tasks,
    uint16_t* out_bf16, uint32_t N, uint32_t K
) {
    p5k_fused_bm_f16acc_impl<256u, true, false>(
        vram_W, stage_W, host_W, sc_dn, sv_dn, nullptr, lut_e4m3, act_rot, act_sc, nullptr,
        tasks, num_tasks, out_bf16, nullptr, N, K);
}

extern "C" __global__ __launch_bounds__(512, 1) void p5k_fused_down_bm320_f16acc(
    const uint32_t* vram_W, const uint32_t* stage_W, const uint32_t* host_W,
    const __half* sc_dn, const __half* sv_dn,
    const uint8_t* lut_e4m3, const uint8_t* act_rot, const float* act_sc,
    const TaskDesc* tasks, const uint32_t* num_tasks,
    uint16_t* out_bf16, uint32_t N, uint32_t K
) {
    p5k_fused_bm_f16acc_impl<320u, true, false>(
        vram_W, stage_W, host_W, sc_dn, sv_dn, nullptr, lut_e4m3, act_rot, act_sc, nullptr,
        tasks, num_tasks, out_bf16, nullptr, N, K);
}


// ============================================================================
// Prefill-5k+: Fast Up-Prep a64 (general H) + Coalesced SM-Copy
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void p5k3_up_prep_fast_a64(
    const uint16_t* __restrict__ X_bf16,
    const __half* __restrict__ su_up,
    const int32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ d_counts,
    const uint32_t* __restrict__ d_offsets,
    uint8_t* __restrict__ A_rot,
    float* __restrict__ A_sc,
    uint32_t e0,
    uint32_t B_exp,
    uint32_t H
) {
    const uint32_t n_bc = H >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    __shared__ uint32_t s_end[MAX_LOCAL_EXPERTS];
    __shared__ uint32_t s_base, s_total, s_eid, s_tok;
    if (threadIdx.x < B_exp) s_end[threadIdx.x] = d_offsets[e0 + threadIdx.x] + d_counts[e0 + threadIdx.x];
    if (threadIdx.x == 0u) {
        uint32_t base = d_offsets[e0];
        uint32_t last = d_offsets[e0 + B_exp - 1u] + d_counts[e0 + B_exp - 1u];
        s_base = base;
        s_total = (last > base) ? (last - base) : 0u;
    }
    __syncthreads();

    const uint32_t base_pos = s_base;
    const uint32_t total_routes = s_total;
    if (total_routes == 0u) return;

    for (uint32_t rel_pos = blockIdx.x; rel_pos < total_routes; rel_pos += gridDim.x) {
        const uint32_t pos = base_pos + rel_pos;
        if (threadIdx.x == 0u) {
            uint32_t lo = 0u, hi = B_exp - 1u;
            while (lo < hi) {
                uint32_t mid = (lo + hi) >> 1;
                if (pos < s_end[mid]) hi = mid; else lo = mid + 1u;
            }
            s_eid = e0 + lo;
            s_tok = static_cast<uint32_t>(sorted_tok[pos]);
        }
        __syncthreads();
        const uint32_t eid = s_eid;
        const uint32_t tok = s_tok;
        const uint16_t* x_row = X_bf16 + static_cast<uint64_t>(tok) * H;
        const __half* su_row  = su_up  + static_cast<uint64_t>(eid) * H;
        uint8_t* dst_row = A_rot + static_cast<uint64_t>(pos) * H;
        float* asc_row = A_sc + static_cast<uint64_t>(pos) * n_bc;

        for (uint32_t bc = warp; bc < n_bc; bc += 8u) {
            const uint32_t c0 = bc * 128u;
            uint2 x_u2  = __ldg(reinterpret_cast<const uint2*>(x_row + c0 + 4u * lane));
            uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(su_row + c0 + 4u * lane));
            float2 su01 = __half22float2(u32_to_h2(su_u2.x));
            float2 su23 = __half22float2(u32_to_h2(su_u2.y));
            float4 v = make_float4(
                bf16_lo_to_f32(x_u2.x) * su01.x, bf16_hi_to_f32(x_u2.x) * su01.y,
                bf16_lo_to_f32(x_u2.y) * su23.x, bf16_hi_to_f32(x_u2.y) * su23.y
            );
            tfq5_fwht128_contig4(v, lane);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            const float sa = (amax > 0.0f) ? (amax * (1.0f / 64.0f)) : 1.0f;
            const float inv_sa = 1.0f / sa;
            *reinterpret_cast<uint32_t*>(dst_row + c0 + 4u * lane) = f32x4_to_e4m3x4(
                make_float4(v.x * inv_sa, v.y * inv_sa, v.z * inv_sa, v.w * inv_sa));
            if (lane == 0u) asc_row[bc] = sa;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void ep8_sm_copy_coalesced(
    const uint4* __restrict__ host_src,
    uint4* __restrict__ vram_dst,
    const int32_t* __restrict__ src_ids,
    const int32_t* __restrict__ dst_ids,
    const int32_t* __restrict__ d_num_experts,
    uint64_t u4_per_expert
) {
    const int32_t num_experts = d_num_experts[0];
    if (num_experts <= 0) return;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (int32_t e = 0; e < num_experts; ++e) {
        const uint4* src = host_src + static_cast<uint64_t>(src_ids[e]) * u4_per_expert;
        uint4* dst       = vram_dst + static_cast<uint64_t>(dst_ids[e]) * u4_per_expert;
        uint64_t i = tid;
        for (; i + 3ull * stride < u4_per_expert; i += 4ull * stride) {
            uint4 v0 = ld_cs_u4(src + i);
            uint4 v1 = ld_cs_u4(src + i + stride);
            uint4 v2 = ld_cs_u4(src + i + 2ull * stride);
            uint4 v3 = ld_cs_u4(src + i + 3ull * stride);
            st_cs_u4(dst + i, v0);
            st_cs_u4(dst + i + stride, v1);
            st_cs_u4(dst + i + 2ull * stride, v2);
            st_cs_u4(dst + i + 3ull * stride, v3);
        }
        for (; i < u4_per_expert; i += stride) {
            st_cs_u4(dst + i, ld_cs_u4(src + i));
        }
    }
}



// ============================================================================
// Wave 7C / v7-EP8: Async Exact-32 TinyLFU + Dekker Epoch-RCU + Zero-PCIe
// End-of-Prefill D2D Working-Set Install (Elastic VMM v2 active_slots_ptr aware)
// ============================================================================
__device__ __forceinline__ uint32_t ep8_ld_acq_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ep8_ld_rlx_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void ep8_st_rel_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void ep8_st_rel_s32(int32_t* p, int32_t v) {
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ep8_atom_inc_acq_rel_u32(uint32_t* p) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t ep8_clamp_eff_slots(const int32_t* active_slots_ptr, uint32_t max_slots) {
    uint32_t eff = max_slots;
    if (active_slots_ptr != nullptr) {
        int32_t as = active_slots_ptr[0];
        if (as < 1) as = 1;
        if (static_cast<uint32_t>(as) < eff) eff = static_cast<uint32_t>(as);
    }
    return eff;
}

// Kernel A: Prefill Per-Local-Expert Frequency Accumulator (1 CTA, 256 th)
extern "C" __global__ __launch_bounds__(256, 2) void ep8_prefill_accum_freq(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ valid_tokens_ptr,
    const int32_t* __restrict__ global_to_local,
    uint32_t* __restrict__ prefill_freq,
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t reset_before_accum
) {
    __shared__ uint32_t s_cnt[MAX_LOCAL_EXPERTS];
    const uint32_t tid = threadIdx.x;
    if (tid < MAX_LOCAL_EXPERTS) s_cnt[tid] = 0u;
    __syncthreads();

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;
    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t ge = topk_ids[r];
        if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
            int32_t le = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) {
                atomicAdd(&s_cnt[static_cast<uint32_t>(le)], 1u);
            }
        }
    }
    __syncthreads();

    if (tid < num_local_experts) {
        if (reset_before_accum) prefill_freq[tid] = s_cnt[tid];
        else                    prefill_freq[tid] += s_cnt[tid];
    }
}

// Kernel B: Zero-PCIe End-of-Prefill D2D Working-Set Install Planner (1 CTA, 64 th)
//   - Selects top (eff_slots - k_spare) local experts available in VRAM U stage_buf.
//   - Emits (d2d_src_stage[m], d2d_dst_vram[m], d2d_count[0]) for 900 GB/s D2D copy.
//   - Primes TinyLFU freq_table, zeroes prefill_freq for next prompt, updates slot_stamp.
extern "C" __global__ __launch_bounds__(64, 2) void ep8_prefill_d2d_install_plan(
    const int32_t* __restrict__ active_slots_ptr,
    const int32_t* __restrict__ stage_all_e2s,      // [E_l] from plan_buf+1024: >=0 VRAM, <=-2 stage, -1 host
    uint32_t* __restrict__ prefill_freq,            // [E_l] in-out (zeroed after seeding)
    int32_t* __restrict__ expert_to_slot,           // [E_l] in-out
    int32_t* __restrict__ slot_to_expert,           // [max_slots] in-out
    int64_t* __restrict__ slot_stamp,               // [max_slots] in-out
    uint16_t* __restrict__ freq_table,              // [E_l] in-out
    uint32_t* __restrict__ last_seen,               // [E_l] in-out
    uint32_t* __restrict__ slot_born,               // [max_slots] in-out
    uint32_t* __restrict__ lfu_meta,                // [8] in-out
    int32_t* __restrict__ d2d_src_stage_out,        // [E_l] out
    int32_t* __restrict__ d2d_dst_vram_out,         // [E_l] out
    int32_t* __restrict__ d2d_count_out,            // [1] out
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t k_spare,
    uint32_t d2d_seed_cap,
    const uint64_t* __restrict__ pinned_slot_mask_ptr
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    const uint64_t pinned_slot_mask = (pinned_slot_mask_ptr != nullptr) ? pinned_slot_mask_ptr[0] : 0ull;
    const uint32_t eff_slots = ep8_clamp_eff_slots(active_slots_ptr, max_slots);
    const uint32_t eff_k_spare = (k_spare < eff_slots) ? k_spare : 0u;
    const uint32_t live_cap = eff_slots - eff_k_spare;
    uint32_t step_now = lfu_meta[0] + 1u;
    lfu_meta[0] = step_now;
    lfu_meta[2] = eff_slots;

    // Elastic cleanup >= eff_slots
    for (uint32_t s = eff_slots; s < max_slots; ++s) {
        int32_t oe = slot_to_expert[s];
        if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
        }
        slot_to_expert[s] = -1;
        slot_stamp[s] = 0;
        slot_born[s] = 0u;
    }

    uint64_t keys[MAX_LOCAL_EXPERTS];
    uint32_t pf_local[MAX_LOCAL_EXPERTS];
    uint8_t  in_hot[MAX_LOCAL_EXPERTS];
    uint32_t max_pf = 0u;

    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        in_hot[le] = 0u;
        uint32_t pf = prefill_freq[le];
        pf_local[le] = pf;
        if (pf > max_pf) max_pf = pf;
        int32_t cur_s = expert_to_slot[le];
        bool is_res = (cur_s >= 0 && static_cast<uint32_t>(cur_s) < eff_slots);
        int32_t se = stage_all_e2s[le];
        bool in_stage = (se <= -2);
        if (is_res || in_stage) {
            uint32_t pf_clip = (pf < 0xFFFFFFu) ? pf : 0xFFFFFFu;
            uint32_t hist = static_cast<uint32_t>(freq_table[le]);
            // Rank descending: [63:40]=pf_clip, [39:24]=hist, [23]=is_res, [15:0]=65535-le (census tie-break)
            keys[le] = (static_cast<uint64_t>(pf_clip) << 40) |
                       (static_cast<uint64_t>(hist) << 24) |
                       (static_cast<uint64_t>(is_res ? 1u : 0u) << 23) |
                       static_cast<uint64_t>(65535u - le);
        } else {
            keys[le] = 0ull;
        }
    }

    // Select top live_cap experts (num_local_experts <= 64, O(E_l * live_cap) in registers!)
    // Always retain experts resident in pinned slots (Improvement 3 work-domain core).
    uint32_t picked = 0u;
    for (uint32_t s = 0u; s < eff_slots && s < 64u; ++s) {
        if (((pinned_slot_mask >> s) & 1ull) == 0ull) continue;
        int32_t oe = slot_to_expert[s];
        if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts && !in_hot[oe]) {
            in_hot[oe] = 1u;
            picked++;
        }
    }
    for (uint32_t k = picked; k < live_cap && k < num_local_experts; ++k) {
        uint64_t best_k = 0ull;
        int32_t best_e = -1;
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            if (in_hot[le]) continue;
            if (keys[le] > best_k) {
                best_k = keys[le];
                best_e = static_cast<int32_t>(le);
            }
        }
        if (best_e < 0) break;
        in_hot[best_e] = 1u;
        picked++;
    }

    // Collect free/evictable VRAM slots [0..eff_slots-1] (never evicting pinned slots)
    int32_t free_slots[MAX_LOCAL_EXPERTS];
    uint32_t n_free = 0u;
    for (uint32_t s = 0u; s < eff_slots; ++s) {
        if (s < 64u && ((pinned_slot_mask >> s) & 1ull) != 0ull) continue;
        int32_t oe = slot_to_expert[s];
        if (oe < 0 || static_cast<uint32_t>(oe) >= num_local_experts) {
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
            slot_born[s] = 0u;
            free_slots[n_free++] = static_cast<int32_t>(s);
        } else if (!in_hot[oe]) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
            slot_to_expert[s] = -1;
            slot_stamp[s] = 0;
            slot_born[s] = 0u;
            free_slots[n_free++] = static_cast<int32_t>(s);
        }
    }

    // Install incoming top experts from stage_buf -> free VRAM slots (leaving eff_k_spare clean spares!)
    uint32_t n_d2d = 0u;
    uint32_t usable_free = (n_free > eff_k_spare) ? (n_free - eff_k_spare) : 0u;
    for (uint32_t le = 0u; le < num_local_experts && n_d2d < usable_free; ++le) {
        if (!in_hot[le]) continue;
        int32_t cur_s = expert_to_slot[le];
        if (cur_s >= 0 && static_cast<uint32_t>(cur_s) < eff_slots) continue; // already resident!
        int32_t se = stage_all_e2s[le];
        if (se > -2) continue; // not in stage_buf
        int32_t src_stage = -se - 2;
        int32_t dst_vram = free_slots[n_d2d];
        expert_to_slot[le] = dst_vram;
        slot_to_expert[dst_vram] = static_cast<int32_t>(le);
        slot_stamp[dst_vram] = static_cast<int64_t>(step_now);
        slot_born[dst_vram] = step_now;
        last_seen[le] = step_now;
        d2d_src_stage_out[n_d2d] = src_stage;
        d2d_dst_vram_out[n_d2d] = dst_vram;
        n_d2d++;
    }
    d2d_count_out[0] = static_cast<int32_t>(n_d2d);

    // Seed TinyLFU freq_table from prefill_freq (capped at d2d_seed_cap) & reset prefill_freq for next prompt
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        uint32_t pf = pf_local[le];
        if (max_pf > 0u && pf > 0u) {
            uint32_t seed = 1u + (pf * (d2d_seed_cap > 1u ? (d2d_seed_cap - 1u) : 1u)) / max_pf;
            uint32_t old_f = static_cast<uint32_t>(freq_table[le]);
            uint32_t blended = (old_f >> 1) + seed;
            if (blended > 65535u) blended = 65535u;
            freq_table[le] = static_cast<uint16_t>(blended);
            last_seen[le] = step_now;
        }
        prefill_freq[le] = 0u;
    }
}

// Kernel C: Zero-PCIe GDDR6X D2D Working-Set Copy (64 CTAs x 256 th, ~900 GB/s)
extern "C" __global__ __launch_bounds__(256, 4) void ep8_prefill_d2d_copy(
    const uint4* __restrict__ stage_W_packed,
    uint4* __restrict__ vram_W_packed,
    const int32_t* __restrict__ d2d_src_stage,
    const int32_t* __restrict__ d2d_dst_vram,
    const int32_t* __restrict__ d2d_count_ptr,
    uint64_t u4_per_expert
) {
    const int32_t count = d2d_count_ptr[0];
    if (count <= 0) return;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (int32_t m = 0; m < count; ++m) {
        const uint4* src = stage_W_packed + static_cast<uint64_t>(d2d_src_stage[m]) * u4_per_expert;
        uint4* dst       = vram_W_packed  + static_cast<uint64_t>(d2d_dst_vram[m])  * u4_per_expert;
        uint64_t i = tid;
        for (; i + 3ull * stride < u4_per_expert; i += 4ull * stride) {
            uint4 v0 = ld_cs_u4(src + i);
            uint4 v1 = ld_cs_u4(src + i + stride);
            uint4 v2 = ld_cs_u4(src + i + 2ull * stride);
            uint4 v3 = ld_cs_u4(src + i + 3ull * stride);
            st_cs_u4(dst + i, v0);
            st_cs_u4(dst + i + stride, v1);
            st_cs_u4(dst + i + 2ull * stride, v2);
            st_cs_u4(dst + i + 3ull * stride, v3);
        }
        for (; i < u4_per_expert; i += stride) {
            st_cs_u4(dst + i, ld_cs_u4(src + i));
        }
    }
}

// Kernel D: Async Exact-32 TinyLFU Decode Planner (1 CTA, 256 th on main_stream)
//   - Dekker Half 1 (layer_epoch even->odd)
//   - Exact-32 uncapped uint16_t TinyLFU with periodic halving (recipes#125)
//   - ADMIT_THRESHOLD=2 (recipes#150) + Elastic VMM shrink repair (guarantees k_spare free slots!)
//   - Emits up to max_promote=1 async H2D promotion into rotating spare slot (disjoint from compute!)
extern "C" __global__ __launch_bounds__(256, 2) void ep8_parallax_lfu_plan(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ valid_tokens_ptr,
    const int32_t* __restrict__ global_to_local,
    const int32_t* __restrict__ active_slots_ptr,
    int32_t* __restrict__ expert_to_slot,
    int32_t* __restrict__ slot_to_expert,
    int64_t* __restrict__ slot_stamp,
    uint16_t* __restrict__ freq_table,
    uint32_t* __restrict__ last_seen,
    uint32_t* __restrict__ slot_born,
    uint32_t* __restrict__ cooldown,
    uint32_t* __restrict__ lfu_meta,
    uint32_t* __restrict__ layer_epoch,
    int32_t* __restrict__ promote_src,
    int32_t* __restrict__ promote_dst,
    int32_t* __restrict__ promote_vic_e,
    int32_t* __restrict__ promote_vic_s,
    uint32_t* __restrict__ num_promote_out,
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t k_spare,
    uint32_t max_promote,
    uint32_t reset_window,
    uint32_t cooldown_steps,
    uint32_t min_tenure,
    uint32_t admit_threshold,
    const uint64_t* __restrict__ pinned_slot_mask_ptr
) {
    __shared__ uint32_t s_counts[MAX_LOCAL_EXPERTS];
    const uint32_t tid = threadIdx.x;
    if (tid < MAX_LOCAL_EXPERTS) s_counts[tid] = 0u;
    __syncthreads();

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;
    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t ge = topk_ids[r];
        if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
            int32_t le = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) {
                atomicAdd(&s_counts[static_cast<uint32_t>(le)], 1u);
            }
        }
    }
    __syncthreads();

    if (tid != 0u) return;

    const uint64_t pinned_slot_mask = (pinned_slot_mask_ptr != nullptr) ? pinned_slot_mask_ptr[0] : 0ull;

    // 1. Dekker Half 1: mark layer ACTIVE (even -> odd)
    if (layer_epoch != nullptr) {
        ep8_atom_inc_acq_rel_u32(layer_epoch);
        asm volatile("fence.sc.gpu;" ::: "memory");
    }

    const uint32_t eff_slots = ep8_clamp_eff_slots(active_slots_ptr, max_slots);
    const uint32_t eff_k_spare = (k_spare < eff_slots) ? k_spare : 0u;
    uint32_t step_now = lfu_meta[0] + 1u;
    lfu_meta[0] = step_now;
    lfu_meta[2] = eff_slots;

    // 2. Elastic shrink cleanup >= eff_slots
    for (uint32_t s = eff_slots; s < max_slots; ++s) {
        int32_t oe = slot_to_expert[s];
        if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
        }
        slot_to_expert[s] = -1;
        slot_stamp[s] = 0;
        slot_born[s] = 0u;
    }

    // 3. Exact-32 TinyLFU update + periodic halving (recipes#125 uncapped relative frequency)
    uint32_t local_routes = 0u;
    bool do_halve = false;
    uint32_t f_arr[MAX_LOCAL_EXPERTS];
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        int32_t sl = expert_to_slot[le];
        if (sl >= static_cast<int32_t>(eff_slots)) {
            sl = -1;
            expert_to_slot[le] = -1;
        }
        uint32_t c = s_counts[le];
        local_routes += c;
        uint32_t f = static_cast<uint32_t>(freq_table[le]) + c;
        if (f >= 60000u) do_halve = true;
        f_arr[le] = f;
        if (c > 0u) {
            last_seen[le] = step_now;
            if (sl >= 0) slot_stamp[sl] = static_cast<int64_t>(step_now);
        }
    }
    uint32_t we = lfu_meta[1] + local_routes;
    if (reset_window > 0u && we >= reset_window) do_halve = true;
    if (do_halve) {
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            f_arr[le] >>= 1;
        }
        we >>= 1;
    }
    lfu_meta[1] = we;
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        uint32_t f = (f_arr[le] > 65535u) ? 65535u : f_arr[le];
        f_arr[le] = f;
        freq_table[le] = static_cast<uint16_t>(f);
    }

    // 4. Boot / Elastic Shrink Repair: guarantee >= eff_k_spare clean spare slots in [0..eff_slots-1]
    //    ONLY frees UNHIT resident slots BEFORE MoE runs -> zero disruption to current-step hits!
    int32_t spares[MAX_LOCAL_EXPERTS];
    uint32_t n_spares = 0u;
    for (uint32_t s = 0u; s < eff_slots; ++s) {
        if (slot_to_expert[s] < 0) spares[n_spares++] = static_cast<int32_t>(s);
    }
    while (n_spares < eff_k_spare) {
        uint64_t best_vk = ~0ull;
        int32_t best_s = -1;
        for (uint32_t s = 0u; s < eff_slots; ++s) {
            if (s < 64u && ((pinned_slot_mask >> s) & 1ull) != 0ull) continue;
            int32_t ve = slot_to_expert[s];
            if (ve < 0 || static_cast<uint32_t>(ve) >= num_local_experts) continue;
            if (s_counts[ve] > 0u) continue;
            uint32_t census_inv = 63u - static_cast<uint32_t>(ve);
            uint64_t vk = (static_cast<uint64_t>(f_arr[ve]) << 44) |
                          (static_cast<uint64_t>(last_seen[ve] & 0x7FFFFFFFu) << 13) |
                          static_cast<uint64_t>(census_inv);
            if (vk < best_vk) {
                best_vk = vk;
                best_s = static_cast<int32_t>(s);
            }
        }
        if (best_s < 0) break;
        int32_t ve = slot_to_expert[best_s];
        expert_to_slot[ve] = -1;
        slot_to_expert[best_s] = -1;
        slot_stamp[best_s] = 0;
        slot_born[best_s] = 0u;
        spares[n_spares++] = best_s;
    }

    // 5. Select up to max_promote missed candidates (ADMIT_THRESHOLD + TinyLFU admission!)
    uint32_t n_prom = 0u;
    const uint32_t cap = (max_promote < n_spares) ? max_promote : n_spares;
    uint8_t vic_taken[MAX_LOCAL_EXPERTS];
    for (uint32_t s = 0u; s < eff_slots; ++s) vic_taken[s] = 0u;
    uint8_t cand_taken[MAX_LOCAL_EXPERTS];
    for (uint32_t le = 0u; le < num_local_experts; ++le) cand_taken[le] = 0u;

    // Count extra empty slots beyond eff_k_spare (e.g. after Elastic grow S=8->24): fill directly without eviction!
    uint32_t extra_empty = (n_spares > eff_k_spare) ? (n_spares - eff_k_spare) : 0u;

    for (uint32_t m = 0u; m < cap; ++m) {
        // Pick hottest missed local expert passing cooldown + ADMIT_THRESHOLD
        uint64_t best_ck = 0ull;
        int32_t best_e = -1;
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            if (cand_taken[le] || s_counts[le] == 0u) continue;
            if (expert_to_slot[le] >= 0) continue; // already resident
            // When growing into extra empty slots, admit immediately even at freq==1!
            uint32_t req_f = (extra_empty > 0u) ? 1u : admit_threshold;
            if (f_arr[le] < req_f) continue;
            if (extra_empty == 0u && cooldown_steps > 0u && (step_now - cooldown[le]) < cooldown_steps) continue;
            uint32_t census_inv = 63u - le;
            uint64_t ck = (static_cast<uint64_t>(f_arr[le]) << 40) |
                          (static_cast<uint64_t>(s_counts[le] & 0xFFFFu) << 24) |
                          (static_cast<uint64_t>(census_inv) << 8) |
                          static_cast<uint64_t>(le + 1u);
            if (ck > best_ck) {
                best_ck = ck;
                best_e = static_cast<int32_t>(le);
            }
        }
        if (best_e < 0) break;
        cand_taken[best_e] = 1u;

        int32_t dst_slot = spares[m];
        if (extra_empty > 0u) {
            // Pure fill into grown/empty slot — no victim needed!
            extra_empty--;
            promote_src[n_prom] = best_e;
            promote_dst[n_prom] = dst_slot;
            promote_vic_e[n_prom] = -1;
            promote_vic_s[n_prom] = -1;
            n_prom++;
            continue;
        }

        // Find coldest eligible victim among UNHIT resident slots (respecting min_tenure & pinned_slot_mask)
        uint64_t best_vk = ~0ull;
        int32_t best_vs = -1;
        for (uint32_t s = 0u; s < eff_slots; ++s) {
            if (vic_taken[s]) continue;
            if (s < 64u && ((pinned_slot_mask >> s) & 1ull) != 0ull) continue;
            int32_t ve = slot_to_expert[s];
            if (ve < 0 || static_cast<uint32_t>(ve) >= num_local_experts) continue;
            if (s_counts[ve] > 0u) continue; // never evict a current-step hit
            if (min_tenure > 0u && (step_now - slot_born[s]) < min_tenure) continue;
            uint32_t census_inv = 63u - static_cast<uint32_t>(ve);
            uint64_t vk = (static_cast<uint64_t>(f_arr[ve]) << 44) |
                          (static_cast<uint64_t>(last_seen[ve] & 0x7FFFFFFFu) << 13) |
                          static_cast<uint64_t>(census_inv);
            if (vk < best_vk) {
                best_vk = vk;
                best_vs = static_cast<int32_t>(s);
            }
        }
        if (best_vs < 0) break;
        int32_t ve = slot_to_expert[best_vs];
        // TinyLFU admission gate (recipes#125: admit iff cand_freq > vic_freq, or tie & older/colder victim)
        uint32_t cf = f_arr[best_e];
        uint32_t vf = f_arr[ve];
        if (cf < vf) break;
        if (cf == vf && last_seen[ve] + 2u >= step_now) continue;

        vic_taken[best_vs] = 1u;
        promote_src[n_prom] = best_e;
        promote_dst[n_prom] = dst_slot;
        promote_vic_e[n_prom] = ve;
        promote_vic_s[n_prom] = best_vs;
        n_prom++;
    }
    ep8_st_rel_u32(num_promote_out, n_prom);
}

// Kernel E: Dekker Layer Exit (1 CTA, 32 th on main_stream after MoE finalize)
extern "C" __global__ __launch_bounds__(32, 1) void ep8_parallax_layer_exit(
    uint32_t* __restrict__ layer_epoch
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u && layer_epoch != nullptr) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        ep8_atom_inc_acq_rel_u32(layer_epoch);
    }
}

// Kernel F: Async Streaming SM-Copy into Spare Slot (1..4 CTAs x 256 th on copy_stream)
//   - Instant exit (<0.5 us) when num_promote == 0!
extern "C" __global__ __launch_bounds__(256, 2) void ep8_parallax_async_sm_copy_cs(
    const uint4* __restrict__ host_W_packed,
    uint4* __restrict__ vram_W_packed,
    const int32_t* __restrict__ promote_src,
    const int32_t* __restrict__ promote_dst,
    const uint32_t* __restrict__ num_promote_ptr,
    uint64_t u4_per_expert
) {
    const uint32_t n_prom = ep8_ld_acq_u32(num_promote_ptr);
    if (n_prom == 0u) return;
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint32_t m = 0u; m < n_prom; ++m) {
        const int32_t src_e = promote_src[m];
        const int32_t dst_s = promote_dst[m];
        if (src_e < 0 || dst_s < 0) continue;
        const uint4* src = host_W_packed + static_cast<uint64_t>(src_e) * u4_per_expert;
        uint4* dst       = vram_W_packed + static_cast<uint64_t>(dst_s) * u4_per_expert;
        uint64_t i = tid;
        for (; i + 3ull * stride < u4_per_expert; i += 4ull * stride) {
            uint4 v0 = ld_cs_u4(src + i);
            uint4 v1 = ld_cs_u4(src + i + stride);
            uint4 v2 = ld_cs_u4(src + i + 2ull * stride);
            uint4 v3 = ld_cs_u4(src + i + 3ull * stride);
            st_cs_u4(dst + i, v0);
            st_cs_u4(dst + i + stride, v1);
            st_cs_u4(dst + i + 2ull * stride, v2);
            st_cs_u4(dst + i + 3ull * stride, v3);
        }
        for (; i < u4_per_expert; i += stride) {
            st_cs_u4(dst + i, ld_cs_u4(src + i));
        }
    }
}

// Kernel G: Dekker / Epoch-RCU Atomic Swap Commit (1 CTA, 32 th on copy_stream AFTER ev_moe_done)
extern "C" __global__ __launch_bounds__(32, 1) void ep8_parallax_dekker_commit(
    const int32_t* __restrict__ active_slots_ptr,
    int32_t* __restrict__ expert_to_slot,
    int32_t* __restrict__ slot_to_expert,
    int64_t* __restrict__ slot_stamp,
    uint32_t* __restrict__ last_seen,
    uint32_t* __restrict__ slot_born,
    uint32_t* __restrict__ cooldown,
    const uint32_t* __restrict__ lfu_meta,
    const uint32_t* __restrict__ layer_epoch,
    const int32_t* __restrict__ promote_src,
    const int32_t* __restrict__ promote_dst,
    const int32_t* __restrict__ promote_vic_e,
    const int32_t* __restrict__ promote_vic_s,
    uint32_t* __restrict__ num_promote_ptr,
    uint32_t num_local_experts,
    uint32_t max_slots
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    const uint32_t n_prom = ep8_ld_acq_u32(num_promote_ptr);
    if (n_prom == 0u) return;

    const uint32_t eff_slots = ep8_clamp_eff_slots(active_slots_ptr, max_slots);
    const uint32_t step_now = lfu_meta[0];

    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    for (uint32_t m = 0u; m < n_prom; ++m) {
        const int32_t e_in = promote_src[m];
        const int32_t dst_s = promote_dst[m];
        const int32_t vic_e = promote_vic_e[m];
        if (dst_s < 0 || static_cast<uint32_t>(dst_s) >= eff_slots) continue;
        if (e_in < 0 || static_cast<uint32_t>(e_in) >= num_local_experts) continue;
        if (vic_e >= 0 && static_cast<uint32_t>(vic_e) < num_local_experts) {
            ep8_st_rel_s32(expert_to_slot + vic_e, -1);
            cooldown[vic_e] = step_now;
        }
        ep8_st_rel_s32(expert_to_slot + e_in, dst_s);
    }

    // Dekker Half 2: verify even layer_epoch (always even under event-chained CUDA Graph!)
    asm volatile("fence.sc.gpu;" ::: "memory");
    if (layer_epoch != nullptr) {
        uint32_t ep = ep8_ld_acq_u32(layer_epoch);
        if (ep & 1u) {
            uint32_t cur = ep;
            while (cur == ep) {
                asm volatile("nanosleep.u32 32;");
                cur = ep8_ld_rlx_u32(layer_epoch);
            }
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
        }
    }

    for (uint32_t m = 0u; m < n_prom; ++m) {
        const int32_t e_in = promote_src[m];
        const int32_t dst_s = promote_dst[m];
        const int32_t vic_s = promote_vic_s[m];
        if (dst_s < 0 || static_cast<uint32_t>(dst_s) >= eff_slots) continue;
        if (e_in < 0 || static_cast<uint32_t>(e_in) >= num_local_experts) continue;
        slot_to_expert[dst_s] = e_in;
        slot_stamp[dst_s] = static_cast<int64_t>(step_now);
        slot_born[dst_s] = step_now;
        last_seen[e_in] = step_now;
        if (vic_s >= 0 && static_cast<uint32_t>(vic_s) < eff_slots && vic_s != dst_s) {
            slot_to_expert[vic_s] = -1;
            slot_stamp[vic_s] = 0;
            slot_born[vic_s] = 0u;
        }
    }
    ep8_st_rel_u32(num_promote_ptr, 0u);
}


// Kernel H (M-05): Single-Copy Synchronous Exact-32 TinyLFU Decode Planner (k_spare == 0)
//   - Zero rotating spare slot, zero copy_stream, zero Dekker epoch!
//   - Immediately commits eviction (expert_to_slot[ve] = -1) AND promotion
//     (expert_to_slot[best_e] = dst_slot, slot_to_expert[dst_slot] = best_e)
//     BEFORE sequential ep8_sm_copy_coalesced (20 MiB ONCE) and run_exlr8_ep8_moe!
//   - Strict invariant: victim ve MUST have s_counts[ve] == 0u (never evicts current-step hit).
//   - Elastic VMM v2 shrink/grow safe: cleans slots >= eff_slots and refills empty slots < eff_slots.
extern "C" __global__ __launch_bounds__(256, 2) void ep8_singlecopy_lfu_plan(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ valid_tokens_ptr,
    const int32_t* __restrict__ global_to_local,
    const int32_t* __restrict__ active_slots_ptr,
    int32_t* __restrict__ expert_to_slot,
    int32_t* __restrict__ slot_to_expert,
    int64_t* __restrict__ slot_stamp,
    uint16_t* __restrict__ freq_table,
    uint32_t* __restrict__ last_seen,
    uint32_t* __restrict__ slot_born,
    uint32_t* __restrict__ cooldown,
    uint32_t* __restrict__ lfu_meta,
    int32_t* __restrict__ promote_src,
    int32_t* __restrict__ promote_dst,
    int32_t* __restrict__ num_promote_out,
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t num_global_experts,
    uint32_t num_local_experts,
    uint32_t max_slots,
    uint32_t max_promote,
    uint32_t reset_window,
    uint32_t cooldown_steps,
    uint32_t min_tenure,
    uint32_t admit_threshold,
    const uint64_t* __restrict__ pinned_slot_mask_ptr
) {
    __shared__ uint32_t s_counts[MAX_LOCAL_EXPERTS];
    const uint32_t tid = threadIdx.x;
    if (tid < MAX_LOCAL_EXPERTS) s_counts[tid] = 0u;
    __syncthreads();

    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    const uint32_t n_routes = n_tok * top_k;
    for (uint32_t r = tid; r < n_routes; r += 256u) {
        int32_t ge = topk_ids[r];
        if (ge >= 0 && static_cast<uint32_t>(ge) < num_global_experts) {
            int32_t le = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (le >= 0 && static_cast<uint32_t>(le) < num_local_experts) {
                atomicAdd(&s_counts[static_cast<uint32_t>(le)], 1u);
            }
        }
    }
    __syncthreads();

    if (tid != 0u) return;

    const uint64_t pinned_slot_mask = (pinned_slot_mask_ptr != nullptr) ? pinned_slot_mask_ptr[0] : 0ull;
    const uint32_t eff_slots = ep8_clamp_eff_slots(active_slots_ptr, max_slots);
    uint32_t step_now = lfu_meta[0] + 1u;
    lfu_meta[0] = step_now;
    lfu_meta[2] = eff_slots;

    // 1. Elastic shrink cleanup >= eff_slots
    for (uint32_t s = eff_slots; s < max_slots; ++s) {
        int32_t oe = slot_to_expert[s];
        if (oe >= 0 && static_cast<uint32_t>(oe) < num_local_experts) {
            if (expert_to_slot[oe] == static_cast<int32_t>(s)) expert_to_slot[oe] = -1;
        }
        slot_to_expert[s] = -1;
        slot_stamp[s] = 0;
        slot_born[s] = 0u;
    }

    // 2. Exact-32 TinyLFU update + periodic halving (recipes#125 uncapped relative frequency)
    uint32_t local_routes = 0u;
    bool do_halve = false;
    uint32_t f_arr[MAX_LOCAL_EXPERTS];
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        int32_t sl = expert_to_slot[le];
        if (sl >= static_cast<int32_t>(eff_slots)) {
            sl = -1;
            expert_to_slot[le] = -1;
        }
        uint32_t c = s_counts[le];
        local_routes += c;
        uint32_t f = static_cast<uint32_t>(freq_table[le]) + c;
        if (f >= 60000u) do_halve = true;
        f_arr[le] = f;
        if (c > 0u) {
            last_seen[le] = step_now;
            if (sl >= 0) slot_stamp[sl] = static_cast<int64_t>(step_now);
        }
    }
    uint32_t we = lfu_meta[1] + local_routes;
    if (reset_window > 0u && we >= reset_window) do_halve = true;
    if (do_halve) {
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            f_arr[le] >>= 1;
        }
        we >>= 1;
    }
    lfu_meta[1] = we;
    for (uint32_t le = 0u; le < num_local_experts; ++le) {
        uint32_t f = (f_arr[le] > 65535u) ? 65535u : f_arr[le];
        f_arr[le] = f;
        freq_table[le] = static_cast<uint16_t>(f);
    }

    // 3. Collect empty slots in [0..eff_slots-1] (e.g. after Elastic grow S=24->30)
    int32_t empty_slots[MAX_LOCAL_EXPERTS];
    uint32_t n_empty = 0u;
    for (uint32_t s = 0u; s < eff_slots; ++s) {
        if (slot_to_expert[s] < 0) empty_slots[n_empty++] = static_cast<int32_t>(s);
    }

    // 4. M-03 + M-05: Uncapped single-copy refill while n_empty > 0 (post-Elastic-grow),
    //    then up to max_promote TinyLFU eviction+promotions! Commits mapping BEFORE H2D & MoE.
    uint32_t n_prom = 0u;
    uint32_t n_evict = 0u;
    uint8_t vic_taken[MAX_LOCAL_EXPERTS];
    for (uint32_t s = 0u; s < eff_slots; ++s) vic_taken[s] = 0u;
    uint8_t cand_taken[MAX_LOCAL_EXPERTS];
    for (uint32_t le = 0u; le < num_local_experts; ++le) cand_taken[le] = 0u;

    const uint32_t loop_cap = (max_promote > 0u) ? (n_empty + max_promote) : 0u;
    for (uint32_t m = 0u; m < loop_cap && n_prom < num_local_experts; ++m) {
        if (n_empty == 0u && n_evict >= max_promote) break;
        uint64_t best_ck = 0ull;
        int32_t best_e = -1;
        for (uint32_t le = 0u; le < num_local_experts; ++le) {
            if (cand_taken[le] || s_counts[le] == 0u) continue;
            if (expert_to_slot[le] >= 0) continue; // already resident
            uint32_t req_f = (n_empty > 0u) ? 1u : admit_threshold;
            if (f_arr[le] < req_f) continue;
            if (n_empty == 0u && cooldown_steps > 0u && (step_now - cooldown[le]) < cooldown_steps) continue;
            uint32_t census_inv = 63u - le;
            uint64_t ck = (static_cast<uint64_t>(f_arr[le]) << 40) |
                          (static_cast<uint64_t>(s_counts[le] & 0xFFFFu) << 24) |
                          (static_cast<uint64_t>(census_inv) << 8) |
                          static_cast<uint64_t>(le + 1u);
            if (ck > best_ck) {
                best_ck = ck;
                best_e = static_cast<int32_t>(le);
            }
        }
        if (best_e < 0) break;
        cand_taken[best_e] = 1u;

        int32_t dst_slot = -1;
        if (n_empty > 0u) {
            dst_slot = empty_slots[--n_empty];
        } else {
            // Find coldest eligible victim among UNHIT resident slots (s_counts[ve] == 0 & unpinned invariant!)
            uint64_t best_vk = ~0ull;
            int32_t best_vs = -1;
            for (uint32_t s = 0u; s < eff_slots; ++s) {
                if (vic_taken[s]) continue;
                if (s < 64u && ((pinned_slot_mask >> s) & 1ull) != 0ull) continue;
                int32_t ve = slot_to_expert[s];
                if (ve < 0 || static_cast<uint32_t>(ve) >= num_local_experts) continue;
                if (s_counts[ve] > 0u) continue; // NEVER evict a current-step hit
                if (min_tenure > 0u && (step_now - slot_born[s]) < min_tenure) continue;
                uint32_t census_inv = 63u - static_cast<uint32_t>(ve);
                uint64_t vk = (static_cast<uint64_t>(f_arr[ve]) << 44) |
                              (static_cast<uint64_t>(last_seen[ve] & 0x7FFFFFFFu) << 13) |
                              static_cast<uint64_t>(census_inv);
                if (vk < best_vk) {
                    best_vk = vk;
                    best_vs = static_cast<int32_t>(s);
                }
            }
            if (best_vs < 0) break;
            int32_t ve = slot_to_expert[best_vs];
            uint32_t cf = f_arr[best_e];
            uint32_t vf = f_arr[ve];
            if (cf < vf) break;
            if (cf == vf && last_seen[ve] + 2u >= step_now) continue;

            vic_taken[best_vs] = 1u;
            if (expert_to_slot[ve] == best_vs) expert_to_slot[ve] = -1;
            cooldown[ve] = step_now;
            dst_slot = best_vs;
            n_evict++;
        }

        expert_to_slot[best_e] = dst_slot;
        slot_to_expert[dst_slot] = best_e;
        slot_stamp[dst_slot] = static_cast<int64_t>(step_now);
        slot_born[dst_slot] = step_now;
        last_seen[best_e] = step_now;
        promote_src[n_prom] = best_e;
        promote_dst[n_prom] = dst_slot;
        n_prom++;
    }
    num_promote_out[0] = static_cast<int32_t>(n_prom);
}
