#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Re-quantize Ergo Layer 5 up_proj (all 256 experts) from official Amazon-FMR/Ergo-bf16
into 4-bit ExLlamaV3 v1.2.0 `mcg` (0xCBAC1FED) format using exact tail-biting Viterbi
on CuPy/CUDA while preserving Mia-AiLab's bit-identical shared `up_proj.suh` and all
untouched `down_proj` tensors into a new standalone `model-experts-05.safetensors`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
import numpy as np
import cupy as cp

sys.path.insert(0, r"D:\AI-projects\Work Software and Update Tracking\tools")
from build_ergo_sensitivity_table import (
    _HAD128,
    _PureSafeTensorReader,
    decode_mxfp4_matrix,
    decode_exl3_mcg_matrix,
    _MCG_LUT,
)

# Exact ExLlamaV3 v1.2.0 mcg (cb=1, 0xCBAC1FED) K=4 tail-biting Viterbi + trellis packer (CuPy NVRTC)
CUDA_QUANT_K4_SRC = r"""
#include <cuda_fp16.h>

typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef unsigned long long uint64_t;

#define H_INF __ushort_as_half(0x7c00)

__device__ __forceinline__ uint32_t swap16_u32(uint32_t x) {
    return (x << 16) | (x >> 16);
}

__device__ __forceinline__ uint32_t qt_warp_min(uint32_t value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffffu, value);
#else
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value = min(value, __shfl_xor_sync(0xffffffffu, value, offset));
    return value;
#endif
}

__device__ __forceinline__ half2 decode_mcg_product_2(uint32_t x0, uint32_t x1) {
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
    union { uint32_t u; half2 h; } u0{x0}, u1{x1};
    half2 d0 = __lows2half2(u0.h, u1.h);
    half2 d1 = __highs2half2(u0.h, u1.h);
    return __hadd2(d0, d1);
}

__device__ __forceinline__ half decode_mcg_1(uint32_t x) {
    x *= 0xCBAC1FEDu;
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x));
    union { uint32_t u; half2 h; } u{x};
    return __hadd(__low2half(u.h), __high2half(u.h));
}

// Exact ExLlamaV3 quantize_tiles_kernel<K=4, cb=1 (mcg), LT=256>
extern "C" __global__ __launch_bounds__(512, 2)
void quantize_tiles_mcg_k4(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    uint16_t* __restrict__ temp_edges_ptr
) {
    constexpr int L = 256;
    constexpr int K = 4;
    constexpr int NT = 512;
    constexpr int NW = NT / 32;
    constexpr int Kr = 16 - K;         // 12
    constexpr int max_q = 1 << K;      // 16
    constexpr int edges = 65536 >> K;  // 4096

    __shared__ half     sh_input_tile[L];
    __shared__ uint32_t sh_idx[32];
    __shared__ half     sh_costs[2 * edges]; // 16384 bytes

    const int tile_idx = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = input_tiles_ptr + (size_t)L * tile_idx;
    float* output_tile = output_tiles_ptr + (size_t)L * tile_idx;
    uint16_t* output_indices = output_indices_ptr + (size_t)L * tile_idx;
    uint16_t* temp_edges = temp_edges_ptr + (size_t)L * edges * tile_idx;

    half* temp_costs = sh_costs;
    half* temp_costs_inc = sh_costs + edges;

    if (thread < L) sh_input_tile[thread] = __float2half_rn(input_tile[thread]);
    __syncthreads();

    auto ring = [](int i, int roll) -> int {
        int ri = i + roll;
        if (ri >= L) ri -= L;
        return ri;
    };

    auto forward = [&](int roll, int pre_state) {
        int ri = ring(0, roll);
        half* t = temp_costs; temp_costs = temp_costs_inc; temp_costs_inc = t;

        for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT) {
            const half2 w2 = __half2half2(sh_input_tile[ri]);
            int in_edge_idx = out_edge_idx >> K;
            uint32_t product0 = (uint32_t)out_edge_idx * 0xCBAC1FEDu;
            uint32_t product1 = product0 + 0xCBAC1FEDu;
            half2 decoded2 = decode_mcg_product_2(product0, product1);
            half2 dh2 = __hsub2(decoded2, w2);
            half2 min_err2 = __hmul2(dh2, dh2);
            if (pre_state >= 0 && in_edge_idx != pre_state) min_err2 = __half2half2(H_INF);
            int min_in_edge0 = in_edge_idx;
            int min_in_edge1 = in_edge_idx;

            #pragma unroll
            for (int k = 1; k < max_q; ++k) {
                const int state0 = (k << Kr) | out_edge_idx;
                in_edge_idx = state0 >> K;
                constexpr uint32_t product_step = 0xCBAC1FEDu << Kr;
                product0 += product_step;
                product1 += product_step;
                decoded2 = decode_mcg_product_2(product0, product1);
                dh2 = __hsub2(decoded2, w2);
                half2 err2 = __hmul2(dh2, dh2);
                if (pre_state >= 0 && in_edge_idx != pre_state) err2 = __half2half2(H_INF);
                if (__hlt(__low2half(err2), __low2half(min_err2))) {
                    min_err2 = __halves2half2(__low2half(err2), __high2half(min_err2));
                    min_in_edge0 = in_edge_idx;
                }
                if (__hlt(__high2half(err2), __high2half(min_err2))) {
                    min_err2 = __halves2half2(__low2half(min_err2), __high2half(err2));
                    min_in_edge1 = in_edge_idx;
                }
            }
            reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
            if (pre_state >= 0 || ri < L / 2) {
                temp_edges[edges * ri + out_edge_idx] = (uint16_t)min_in_edge0;
                temp_edges[edges * ri + out_edge_idx + 1] = (uint16_t)min_in_edge1;
            }
        }
        __syncthreads();

        for (int i = 1; i < L; ++i) {
            ri = ring(i, roll);
            t = temp_costs; temp_costs = temp_costs_inc; temp_costs_inc = t;

            for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT) {
                const half2 w2 = __half2half2(sh_input_tile[ri]);
                int in_edge_idx = out_edge_idx >> K;
                uint32_t product0 = (uint32_t)out_edge_idx * 0xCBAC1FEDu;
                uint32_t product1 = product0 + 0xCBAC1FEDu;
                half2 decoded2 = decode_mcg_product_2(product0, product1);
                half2 dh2 = __hsub2(decoded2, w2);
                half2 min_err2 = __hfma2(dh2, dh2, __half2half2(temp_costs_inc[in_edge_idx]));
                int min_in_edge0 = in_edge_idx;
                int min_in_edge1 = in_edge_idx;

                #pragma unroll
                for (int k = 1; k < max_q; ++k) {
                    const int state0 = (k << Kr) | out_edge_idx;
                    in_edge_idx = state0 >> K;
                    constexpr uint32_t product_step = 0xCBAC1FEDu << Kr;
                    product0 += product_step;
                    product1 += product_step;
                    decoded2 = decode_mcg_product_2(product0, product1);
                    dh2 = __hsub2(decoded2, w2);
                    half2 err2 = __hfma2(dh2, dh2, __half2half2(temp_costs_inc[in_edge_idx]));
                    if (__hlt(__low2half(err2), __low2half(min_err2))) {
                        min_err2 = __halves2half2(__low2half(err2), __high2half(min_err2));
                        min_in_edge0 = in_edge_idx;
                    }
                    if (__hlt(__high2half(err2), __high2half(min_err2))) {
                        min_err2 = __halves2half2(__low2half(min_err2), __high2half(err2));
                        min_in_edge1 = in_edge_idx;
                    }
                }
                reinterpret_cast<half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
                if (pre_state >= 0 || ri < L / 2) {
                    temp_edges[edges * ri + out_edge_idx] = (uint16_t)min_in_edge0;
                    temp_edges[edges * ri + out_edge_idx + 1] = (uint16_t)min_in_edge1;
                }
            }
            __syncthreads();
        }
    };

    auto argmin_cost = [&]() -> int {
        uint32_t best = 0x7c00ffffu;
        for (int e = thread; e < edges; e += NT) {
            unsigned v = e & 1023;
            unsigned rank = ((__brev(v >> 5) >> 27) << 10) | ((__brev(v & 31) >> 27) << 5) | (e >> 10);
            unsigned key = ((uint32_t)__half_as_ushort(temp_costs[e]) << 16) | rank;
            best = min(best, key);
        }
        best = qt_warp_min(best);
        if ((thread & 31) == 0) sh_idx[thread >> 5] = best;
        __syncthreads();
        if (thread < 32) {
            best = (thread < NW) ? sh_idx[thread] : 0x7c00ffffu;
            best = qt_warp_min(best);
        }
        unsigned rank = best & 65535;
        unsigned v = ((__brev(rank >> 10) >> 27) << 5) | (__brev((rank >> 5) & 31) >> 27);
        return best >= 0x7c000000u ? 0 : (int)(((rank & 31) << 10) | v);
    };

    auto backward = [&](int roll, bool write, int edge) -> int {
        if (thread == 0) {
            for (int i = L - 1; i >= 0; --i) {
                const int ri = ring(i, roll);
                const int prev_edge = (int)temp_edges[edges * ri + edge];
                const int encoded = (prev_edge << K) | edge;
                edge = prev_edge;
                if (write) {
                    output_indices[ri] = (uint16_t)encoded;
                    output_tile[ri] = __half2float(decode_mcg_1((uint32_t)encoded));
                } else if (ri == 0) {
                    break;
                }
            }
            sh_idx[0] = (uint32_t)edge;
        }
        __syncthreads();
        return (int)sh_idx[0];
    };

    forward(L / 2, -1);
    int end_state = backward(L / 2, false, argmin_cost());
    forward(0, end_state);
    backward(0, true, end_state);
}

// Exact ExLlamaV3 pack_trellis_kernel<K=4>
extern "C" __global__ __launch_bounds__(128)
void pack_trellis_k4(
    uint16_t* __restrict__ g_packed,
    const uint16_t* __restrict__ g_unpacked,
    int n_tiles
) {
    constexpr int K = 4;
    constexpr int packed_size = 256 * K / 16; // 64 uint16s per tile
    const int tile_idx = blockIdx.x;
    if (tile_idx >= n_tiles) return;

    __shared__ uint16_t s_unpacked[256];
    __shared__ uint16_t s_packed[packed_size];

    const int t = threadIdx.x;
    g_packed += (size_t)tile_idx * packed_size;
    g_unpacked += (size_t)tile_idx * 256;

    reinterpret_cast<uint32_t*>(s_unpacked)[t] = reinterpret_cast<const uint32_t*>(g_unpacked)[t];
    __syncthreads();

    if (t < 16) {
        int i = 16 * t;
        int j = K * t;
        int k = 32;
        uint32_t buf = 0;
        for (int n = 0; n < 16; ++n) {
            uint32_t v = (uint32_t)s_unpacked[i] & 0xFu;
            k -= K;
            buf |= (v << k);
            if (k <= 16) {
                s_packed[j] = (uint16_t)(buf >> 16);
                buf <<= 16;
                k += 16;
                j++;
            }
            i++;
        }
    }
    __syncthreads();

    if (t < packed_size / 2) {
        reinterpret_cast<uint32_t*>(g_packed)[t] = swap16_u32(reinterpret_cast<uint32_t*>(s_packed)[t]);
    }
}
"""

CODEBOOK_SCALE = 1.24371088
K_DIM = 8192
N_DIM = 4096
TILES_K = K_DIM // 16   # 512
TILES_N = N_DIM // 16   # 256
TOTAL_TILES = TILES_K * TILES_N  # 131,072


def make_tensor_core_perm():
    perm_a = np.zeros(256, dtype=np.int32)
    for t in range(32):
        r0 = (t % 4) * 2
        r1 = r0 + 1
        r2 = r0 + 8
        r3 = r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        perm_a[t * 8 + 0] = r0 * 16 + c0
        perm_a[t * 8 + 1] = r1 * 16 + c0
        perm_a[t * 8 + 2] = r2 * 16 + c0
        perm_a[t * 8 + 3] = r3 * 16 + c0
        perm_a[t * 8 + 4] = r0 * 16 + c1
        perm_a[t * 8 + 5] = r1 * 16 + c1
        perm_a[t * 8 + 6] = r2 * 16 + c1
        perm_a[t * 8 + 7] = r3 * 16 + c1
    perm_i = np.argsort(perm_a).astype(np.int32)
    return perm_a, perm_i


def decode_exl3_mcg_k4_gpu(trellis_i16_cp, suh_f16_cp, svh_f16_cp, had128_cp, mcg_lut_cp):
    """Verify exact GPU decode of K=4 mcg trellis [512, 256, 64] -> [4096, 8192] float32 (up_proj layout)."""
    k16, n16, words = trellis_i16_cp.shape
    assert words == 64
    tiles_u32 = trellis_i16_cp.view(cp.uint32).reshape(k16 * n16, 32)
    lanes = cp.arange(32, dtype=cp.int32)
    ia = (lanes + 31) & 31
    ib = lanes
    a = tiles_u32[:, ia].astype(cp.uint64)
    b = tiles_u32[:, ib].astype(cp.uint64)
    merged = (a << cp.uint64(32)) | b
    win_a = (merged & cp.uint64(0xFFFFFFFF)).astype(cp.uint32)
    win_b = ((merged >> cp.uint64(16)) & cp.uint64(0xFFFFFFFF)).astype(cp.uint32)

    v_0l_x = mcg_lut_cp[(win_b >> 12) & 0xFFFF]
    v_0l_y = mcg_lut_cp[(win_b >> 8) & 0xFFFF]
    v_1l_x = mcg_lut_cp[(win_b >> 4) & 0xFFFF]
    v_1l_y = mcg_lut_cp[win_b & 0xFFFF]
    v_0h_x = mcg_lut_cp[(win_a >> 12) & 0xFFFF]
    v_0h_y = mcg_lut_cp[(win_a >> 8) & 0xFFFF]
    v_1h_x = mcg_lut_cp[(win_a >> 4) & 0xFFFF]
    v_1h_y = mcg_lut_cp[win_a & 0xFFFF]

    g = lanes >> 2
    t = lanes & 3
    out_tiles = cp.empty((k16 * n16, 16, 16), dtype=cp.float32)
    out_tiles[:, g, 2 * t + 0] = v_0l_x
    out_tiles[:, g, 2 * t + 1] = v_0l_y
    out_tiles[:, g, 2 * t + 8] = v_1l_x
    out_tiles[:, g, 2 * t + 9] = v_1l_y
    out_tiles[:, g + 8, 2 * t + 0] = v_0h_x
    out_tiles[:, g + 8, 2 * t + 1] = v_0h_y
    out_tiles[:, g + 8, 2 * t + 8] = v_1h_x
    out_tiles[:, g + 8, 2 * t + 9] = v_1h_y

    n_dim = n16 * 16
    k_dim = k16 * 16
    w_rot = out_tiles.reshape(k16, n16, 16, 16).transpose(1, 2, 0, 3).reshape(n_dim, k_dim)
    w_tmp = w_rot.reshape(n_dim, k_dim // 128, 128) @ had128_cp
    w_tmp = w_tmp.reshape(n_dim // 128, 128, k_dim)
    w_full = cp.einsum("ab,nbc->nac", had128_cp, w_tmp).reshape(n_dim, k_dim)
    w_full *= svh_f16_cp.astype(cp.float32)[:, None]
    w_full *= suh_f16_cp.astype(cp.float32)[None, :]
    return w_full


class Exl3McgK4Quantizer:
    def __init__(self, batch_tiles: int = 4096):
        self.batch_tiles = batch_tiles
        mod = cp.RawModule(code=CUDA_QUANT_K4_SRC, options=("--std=c++17",))
        self.quant_fn = mod.get_function("quantize_tiles_mcg_k4")
        self.pack_fn = mod.get_function("pack_trellis_k4")
        self.had128 = cp.asarray(_HAD128, dtype=cp.float32)
        self.mcg_lut = cp.asarray(_MCG_LUT, dtype=cp.float32)
        perm_a, perm_i = make_tensor_core_perm()
        self.perm_a = cp.asarray(perm_a)
        self.perm_i = cp.asarray(perm_i)
        # Allocate reusable scratch on GPU (batch_tiles * 256 * 4096 * 2 B = 8 GiB for 4096 tiles)
        self.temp_edges = cp.empty((batch_tiles, 256, 4096), dtype=cp.uint16)
        self.out_w_buf = cp.empty((batch_tiles, 256), dtype=cp.float32)
        self.out_i_buf = cp.empty((batch_tiles, 256), dtype=cp.uint16)

    def quantize_tile_batch(self, tiles_f32: cp.ndarray):
        """Quantize [M, 256] float32 tiles (already permuted into tensor-core order)."""
        M = tiles_f32.shape[0]
        out_w = cp.empty((M, 256), dtype=cp.float32)
        out_i = cp.empty((M, 256), dtype=cp.uint16)
        for off in range(0, M, self.batch_tiles):
            cnt = min(self.batch_tiles, M - off)
            sub_in = cp.ascontiguousarray(tiles_f32[off : off + cnt])
            sub_w = self.out_w_buf[:cnt]
            sub_i = self.out_i_buf[:cnt]
            self.quant_fn((cnt,), (512,), (sub_in, sub_w, sub_i, self.temp_edges))
            out_w[off : off + cnt] = sub_w
            out_i[off : off + cnt] = sub_i
        return out_w, out_i

    def quantize_expert_up_proj(
        self,
        w_bf16_kn: np.ndarray,      # [8192, 4096] uint16 BF16 from Amazon-FMR/Ergo-bf16
        suh_f16: np.ndarray,        # [8192] float16 shared layer suh (FIXED, bit-identical to Mia)
        svh_sign_f16: np.ndarray,   # [4096] float16 (only signs used for Hadamard incoherence)
    ):
        # 1. Convert BF16 -> FP32 [K=8192, N=4096] on GPU
        w_u16 = cp.asarray(w_bf16_kn, dtype=cp.uint16)
        w_kn = (w_u16.astype(cp.uint32) << cp.uint32(16)).view(cp.float32)  # [8192, 4096]
        suh_cp = cp.asarray(suh_f16, dtype=cp.float16)
        suh_f32 = suh_cp.astype(cp.float32)  # [8192]
        sv_signs = cp.where(cp.asarray(svh_sign_f16, dtype=cp.float32) >= 0.0, 1.0, -1.0).astype(cp.float32)

        # 2. Factor out FIXED shared suh[:, None], then compute exact per-output-channel RMS scales for svh!
        #    Recall decode: W_kn = (Had128_L(Had128_R(W_q))) * suh[:, None] * svh[None, :]
        w_norm = w_kn / suh_f32[:, None]  # [8192, 4096]
        col_rms = cp.sqrt(cp.mean(w_norm * w_norm, axis=0))  # [4096]
        zero_cols = col_rms < 1e-30
        svh_init = cp.where(zero_cols, 0.0, sv_signs * col_rms / cp.float32(CODEBOOK_SCALE))
        svh_safe = cp.where(zero_cols, 1.0, svh_init)
        w_scaled = cp.where(zero_cols[None, :], 0.0, w_norm / svh_safe[None, :])

        # 3. Apply symmetric orthogonal blockwise 128-Hadamard transform on K (left) and N (right)
        #    Had128 is symmetric & orthogonal (Had128 @ Had128 = I)
        #    Right (N=4096): [8192, 32, 128] @ [128, 128]
        w_rot = (w_scaled.reshape(K_DIM, N_DIM // 128, 128) @ self.had128).reshape(K_DIM, N_DIM)
        #    Left (K=8192): [64, 128, 4096]
        w_rot = cp.einsum("ab,kbc->kac", self.had128, w_rot.reshape(K_DIM // 128, 128, N_DIM)).reshape(K_DIM, N_DIM)

        # 4. Reshape to tiles [512, 256, 16, 16] -> [131072, 256] in tensor_core_perm order
        tiles = w_rot.reshape(TILES_K, 16, TILES_N, 16).transpose(0, 2, 1, 3).reshape(TOTAL_TILES, 256)
        tiles_tc = cp.ascontiguousarray(tiles[:, self.perm_a])

        # 5. Fast coarse + fine g_scale search on 2048 strided sample tiles (matches ExLlamaV3 g_scale_search_batch!)
        sample = cp.ascontiguousarray(tiles_tc[::64])  # 2048 tiles
        coarse_scales = [0.6 + 0.15 * i for i in range(9)]  # 0.60 .. 1.80
        best_c_s, best_c_mse = 1.0, 1e30
        for s in coarse_scales:
            qw, _ = self.quantize_tile_batch(sample * cp.float32(s))
            mse = float(cp.mean((qw / cp.float32(s) - sample) ** 2))
            if mse < best_c_mse:
                best_c_mse, best_c_s = mse, s

        fine_step = 0.05
        fine_scales = [best_c_s + fine_step * (i - 2) for i in range(5)]
        fine_mses = []
        for s in fine_scales:
            qw, _ = self.quantize_tile_batch(sample * cp.float32(s))
            fine_mses.append(float(cp.mean((qw / cp.float32(s) - sample) ** 2)))
        bi = min(range(5), key=lambda i: fine_mses[i])
        if 0 < bi < 4:
            y0, y1, y2 = fine_mses[bi - 1], fine_mses[bi], fine_mses[bi + 1]
            denom = y0 - 2.0 * y1 + y2
            off = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if denom > 0 else 0.0
        else:
            off = 0.0
        g_scale = max(fine_scales[bi] + off * fine_step, 0.05)

        # Fold g_scale into svh (NOT suh!) and quantize ALL 131,072 tiles via exact K=4 MCG Viterbi!
        svh_f32 = svh_init / cp.float32(g_scale)
        # Round svh to exact FP16 that inference will actually use, then re-scale input tiles accordingly if needed
        svh_f16_cp = svh_f32.astype(cp.float16)
        qw_tc, qi_tc = self.quantize_tile_batch(tiles_tc * cp.float32(g_scale))

        # Pack [131072, 256] uint16 -> [512, 256, 64] int16 exact EXL3 trellis format
        packed_u16 = cp.empty((TOTAL_TILES, 64), dtype=cp.uint16)
        self.pack_fn((TOTAL_TILES,), (128,), (packed_u16, qi_tc, np.int32(TOTAL_TILES)))
        trellis_i16 = packed_u16.view(cp.int16).reshape(TILES_K, TILES_N, 64)

        # Exact round-trip decode check & optional 1-pass exact FP16 svh least-squares refinement!
        # Since W_decoded_nk = (Had128_L(Had128_R(W_q_nk))) * svh[:, None] * suh[None, :],
        # optimizing per-row svh in closed form against exact BF16 W_nk is free and further lowers error!
        w_dec_nk = decode_exl3_mcg_k4_gpu(trellis_i16, suh_cp, svh_f16_cp, self.had128, self.mcg_lut)
        # Closed-form optimal scalar per output channel n: alpha[n] = (W_orig[n] . W_dec[n]) / ||W_dec[n]||^2
        w_orig_nk = w_kn.T  # [4096, 8192]
        num = cp.sum(w_orig_nk * w_dec_nk, axis=1)
        den = cp.sum(w_dec_nk * w_dec_nk, axis=1)
        alpha = cp.where(den > 1e-20, num / den, 1.0)
        # Clamp alpha to sane [0.5, 2.0] range to guard near-zero rows
        alpha = cp.clip(alpha, 0.5, 2.0)
        svh_opt_f16 = (svh_f16_cp.astype(cp.float32) * alpha).astype(cp.float16)

        w_dec_opt_nk = decode_exl3_mcg_k4_gpu(trellis_i16, suh_cp, svh_opt_f16, self.had128, self.mcg_lut)
        err_bf16 = float(cp.linalg.norm(w_orig_nk - w_dec_opt_nk) / (cp.linalg.norm(w_orig_nk) + 1e-12))

        return (
            cp.asnumpy(trellis_i16),
            cp.asnumpy(svh_opt_f16),
            err_bf16,
            g_scale,
            cp.asnumpy(w_dec_opt_nk),
        )


def write_safetensors(out_path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Zero-dependency safetensors writer (exact 8-byte aligned header + raw data)."""
    dt_map = {
        np.dtype(np.int16): "I16",
        np.dtype(np.int32): "I32",
        np.dtype(np.float16): "F16",
        np.dtype(np.uint8): "U8",
        np.dtype(np.float32): "F32",
    }
    header: dict[str, dict] = {}
    offset = 0
    ordered_keys = sorted(tensors.keys())
    for k in ordered_keys:
        arr = np.ascontiguousarray(tensors[k])
        tensors[k] = arr
        nbytes = arr.nbytes
        header[k] = {
            "dtype": dt_map[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    with open(tmp_path, "wb", buffering=16 * 1024 * 1024) as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        for k in ordered_keys:
            fp.write(tensors[k].tobytes(order="C"))
    os.replace(tmp_path, out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-bin", required=True)
    ap.add_argument("--mia-l5", required=True)
    ap.add_argument("--mxfp4-dir", default=r"G:\ergo_stage\Ergo")
    ap.add_argument("--out", default="")
    ap.add_argument("--test-experts", default="", help="Comma-separated expert IDs for quick verification")
    args = ap.parse_args()

    q = Exl3McgK4Quantizer(batch_tiles=4096)
    bf16_mm = np.memmap(args.bf16_bin, dtype=np.uint16, mode="r", shape=(256, K_DIM, N_DIM))

    mia_path = Path(args.mia_l5)
    mxfp4_dir = Path(args.mxfp4_dir)
    wm = json.load(open(mxfp4_dir / "model.safetensors.index.json"))["weight_map"]

    with _PureSafeTensorReader(mia_path) as sfe:
        shared_suh = sfe.get_tensor("model.layers.5.mlp.experts.0.up_proj.suh").astype(np.float16)

        if args.test_experts:
            eids = [int(x) for x in args.test_experts.split(",") if x.strip()]
            rng = np.random.default_rng(123)
            x = rng.normal(0.0, 0.5, size=(4, K_DIM)).astype(np.float32)
            with _PureSafeTensorReader(mxfp4_dir / wm["layers.5.feed_forward.up_proj"]) as sfm:
                for eid in eids:
                    t0 = time.perf_counter()
                    epfx = f"model.layers.5.mlp.experts.{eid}"
                    mia_svh = sfe.get_tensor(f"{epfx}.up_proj.svh").astype(np.float16)
                    trellis_k4, svh_k4, err_bf16, g_sc, w_dec_nk = q.quantize_expert_up_proj(
                        bf16_mm[eid], shared_suh, mia_svh
                    )
                    dt = time.perf_counter() - t0

                    # Verify against MXFP4 and BF16 ground truth + full up->ReLU^2->down y cosine!
                    w_bf16_nk = ((bf16_mm[eid].astype(np.uint32) << np.uint32(16)).view(np.float32)).T
                    w_mx_up = decode_mxfp4_matrix(
                        sfm.get_slice0("layers.5.feed_forward.up_proj", eid),
                        sfm.get_slice0("layers.5.feed_forward.up_proj_scale", eid),
                    )
                    w_mx_dn = decode_mxfp4_matrix(
                        sfm.get_slice0("layers.5.feed_forward.down_proj", eid),
                        sfm.get_slice0("layers.5.feed_forward.down_proj_scale", eid),
                    )
                    w_exl3_dn = decode_exl3_mcg_matrix(
                        sfe.get_tensor(f"{epfx}.down_proj.trellis"),
                        sfe.get_tensor(f"{epfx}.down_proj.suh"),
                        sfe.get_tensor(f"{epfx}.down_proj.svh"),
                        k_bits=3,
                    )
                    err_vs_mx = float(np.linalg.norm(w_mx_up - w_dec_nk) / np.linalg.norm(w_mx_up))
                    cos_w_bf16 = float(
                        np.dot(w_bf16_nk.ravel(), w_dec_nk.ravel())
                        / (np.linalg.norm(w_bf16_nk) * np.linalg.norm(w_dec_nk) + 1e-12)
                    )
                    y_bf16_ref = (np.maximum(x @ w_bf16_nk.T, 0.0) ** 2) @ w_mx_dn.T
                    y_mx = (np.maximum(x @ w_mx_up.T, 0.0) ** 2) @ w_mx_dn.T
                    y_k4 = (np.maximum(x @ w_dec_nk.T, 0.0) ** 2) @ w_exl3_dn.T
                    cos_y_mx = [float(np.dot(y_mx[t], y_k4[t]) / (np.linalg.norm(y_mx[t]) * np.linalg.norm(y_k4[t]) + 1e-12)) for t in range(4)]
                    cos_y_bf = [float(np.dot(y_bf16_ref[t], y_k4[t]) / (np.linalg.norm(y_bf16_ref[t]) * np.linalg.norm(y_k4[t]) + 1e-12)) for t in range(4)]

                    print(
                        f"[K4-test] L05/E{eid:03d} ({dt:.2f}s, g={g_sc:.3f}): "
                        f"err_vs_BF16={err_bf16:.5f} (cos_W={cos_w_bf16:.5f}) | err_vs_MXFP4={err_vs_mx:.5f} | "
                        f"y_cos vs BF16={np.mean(cos_y_bf):.5f} (min={np.min(cos_y_bf):.5f}) | "
                        f"y_cos vs MXFP4={np.mean(cos_y_mx):.5f} (min={np.min(cos_y_mx):.5f}) | "
                        f"||y_mx||={np.mean(np.linalg.norm(y_mx, axis=1)):.1f} ||y_k4||={np.mean(np.linalg.norm(y_k4, axis=1)):.1f}"
                    )
            print("K4_QUANTIZER_TEST_OK")
            return

        # Full 256-expert Layer 5 re-quantization!
        assert args.out, "--out required for full 256-expert mode"
        out_tensors: dict[str, np.ndarray] = {}
        t_all0 = time.perf_counter()
        errs = []
        mcg_marker = np.array(-877912083, dtype=np.int32)  # 0xCBAC1FED

        for eid in range(256):
            epfx = f"model.layers.5.mlp.experts.{eid}"
            # Copy down_proj untouched from Mia's shard
            for suffix in ("trellis", "suh", "svh", "mcg"):
                out_tensors[f"{epfx}.down_proj.{suffix}"] = sfe.get_tensor(f"{epfx}.down_proj.{suffix}")
            # Re-quantize up_proj from official BF16 to K=4 MCG keeping bit-identical shared_suh
            mia_svh = sfe.get_tensor(f"{epfx}.up_proj.svh").astype(np.float16)
            trellis_k4, svh_k4, err_bf16, g_sc, _ = q.quantize_expert_up_proj(bf16_mm[eid], shared_suh, mia_svh)
            out_tensors[f"{epfx}.up_proj.trellis"] = trellis_k4
            out_tensors[f"{epfx}.up_proj.suh"] = shared_suh.copy()
            out_tensors[f"{epfx}.up_proj.svh"] = svh_k4
            out_tensors[f"{epfx}.up_proj.mcg"] = mcg_marker.copy()
            errs.append(err_bf16)

            if (eid + 1) % 16 == 0 or eid == 206 or eid == 255:
                dt = time.perf_counter() - t_all0
                eta = dt / (eid + 1) * (255 - eid)
                print(
                    f"[L05-K4] {eid+1:3d}/256 | E{eid:03d} err_vs_BF16={err_bf16:.5f} (g={g_sc:.3f}) | "
                    f"mean={np.mean(errs):.5f} max={np.max(errs):.5f} | elapsed={dt:.1f}s eta={eta:.1f}s",
                    flush=True,
                )

    out_path = Path(args.out)
    print(f"[L05-K4] Writing {len(out_tensors)} tensors to {out_path}...", flush=True)
    write_safetensors(out_path, out_tensors)
    h = hashlib.sha256()
    with open(out_path, "rb") as fp:
        while True:
            chunk = fp.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    sz = out_path.stat().st_size
    print(
        f"[L05-K4] DONE! {out_path} ({sz/1e9:.3f} GB, sha256={h.hexdigest()}) | "
        f"256-expert err_vs_BF16: mean={np.mean(errs):.5f}, max={np.max(errs):.5f}, L05/E206={errs[206]:.5f}"
    )
    print("L05_EXL3_K4_REQUANT_OK")


if __name__ == "__main__":
    main()
