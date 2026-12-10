#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Re-quantize Ergo Layer 5 up_proj (all 256 experts) from official Amazon-FMR/Ergo-bf16
into 3-bit (K=3) ExLlamaV3 v1.2.0 `mcg` (0xCBAC1FED) format using the exact tail-biting
Viterbi kernel on CuPy/CUDA, keeping the shared `up_proj.suh` bit-identical and copying
all `down_proj` tensors (Mia's untouched 3-bit originals) byte-for-byte from the existing
patched 4-bit shard.  Output: a standalone `model-experts-05.safetensors`.

Derived from requant_ergo_layer5_exl3_k4.py (unchanged).  K=3 changes, all following
ExLlamaV3 (flare_stage_tmp/exllamav3/exllamav3/exllamav3_ext/quant):
  * quantize_tiles_kernel.cuh  - kernel is fully templated on K: Kr = 16-K = 13,
        max_q = 1<<K = 8 branches, edges = 65536>>K = 8192 states per trellis step,
        shared cost arrays 2*8192 halves = 32 KiB (K=4 used 16 KiB).  Scratch for the
        backtrace history is L*edges*2 B = 4 MiB per tile (2 MiB at K=4).
  * pack.cu pack_trellis_kernel<K> - mask (1<<K)-1 = 7, packed_size = 256*K/16 = 48 u16
        per tile (64 at K=4), 16 spans of 16 weights, then SWAP16 of every u32.
  * exl3_dq.cuh dq8 generic path (b1=(t_offset+257)*K, b0=b1-16, b2=b1+7K, i0=b0>>5,
        i2=(b2-1)>>5, s2=(-b2)&31, wrap modulo 8*K u32 words) - K=4 has a special-cased
        fast path (ring of 32 words), K=3 uses the generic wrap, so the decoder here is
        parametrised by K from the same geometry formulas.
  * trellis tensor shape [K_DIM/16, N_DIM/16, 16*K] = [512, 256, 48] I16.
Extras versus the K=4 script: streaming safetensors writer (sorted-key layout, written by
offset, resumable), pack/unpack round-trip self-check, CPU cross-decode in test mode,
quant_report.json.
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
from build_ergo_sensitivity_table import (  # noqa: E402
    _HAD128,
    _PureSafeTensorReader,
    decode_mxfp4_matrix,
    decode_exl3_mcg_matrix,
    _MCG_LUT,
)

K_BITS = 3

CUDA_QUANT_K3_SRC = r"""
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

// Exact ExLlamaV3 quantize_tiles_kernel<K=3, cb=1 (mcg), LT=256>
extern "C" __global__ __launch_bounds__(512, 2)
void quantize_tiles_mcg_k3(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    uint16_t* __restrict__ output_indices_ptr,
    uint16_t* __restrict__ temp_edges_ptr
) {
    constexpr int L = 256;
    constexpr int K = 3;
    constexpr int NT = 512;
    constexpr int NW = NT / 32;
    constexpr int Kr = 16 - K;         // 13
    constexpr int max_q = 1 << K;      // 8
    constexpr int edges = 65536 >> K;  // 8192

    __shared__ half     sh_input_tile[L];
    __shared__ uint32_t sh_idx[32];
    __shared__ half     sh_costs[2 * edges]; // 32768 bytes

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

// Exact ExLlamaV3 pack_trellis_kernel<K=3> (pack.cu), 1-D grid over tiles
extern "C" __global__ __launch_bounds__(128)
void pack_trellis_k3(
    uint16_t* __restrict__ g_packed,
    const uint16_t* __restrict__ g_unpacked,
    int n_tiles
) {
    constexpr int K = 3;
    constexpr int packed_size = 256 * K / 16; // 48 uint16s per tile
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
            uint32_t v = (uint32_t)s_unpacked[i] & ((1u << K) - 1u);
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
WORDS = 16 * K_BITS     # 48 int16 per tile
MCG_VALUE = -877912083  # 0xCBAC1FED as int32
LAYER = 5
BATCH_TILES = 2048      # temp_edges scratch = 2048 * 4 MiB = 8 GiB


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


def _dq8_geometry(k: int):
    """Per-lane (ia, ib, s2) for the generic 8-weight decode path (exl3_dq.cuh dq8)."""
    ring = 8 * k
    lanes = np.arange(32, dtype=np.int64)
    t_offset = 8 * lanes
    b1 = (t_offset + 257) * k
    b0 = b1 - 16
    b2 = b1 + k * 7
    i0 = b0 >> 5
    i2 = (b2 - 1) >> 5
    s2 = (-b2) & 31
    ia = i0 % ring
    ib = i2 % ring
    return ia, ib, s2


def decode_exl3_mcg_gpu(trellis_i16_cp, suh_f16_cp, svh_f16_cp, had128_cp, mcg_lut_cp, k: int = K_BITS):
    """GPU decode of a K-bit mcg trellis [K/16, N/16, 16k] -> [N, K] float32 (up_proj layout)."""
    k16, n16, words = trellis_i16_cp.shape
    assert words == 16 * k
    tw = 8 * k
    tiles_u32 = trellis_i16_cp.view(cp.uint32).reshape(k16 * n16, tw)
    ia, ib, s2 = _dq8_geometry(k)
    ia_c = cp.asarray(ia.astype(np.int32))
    ib_c = cp.asarray(ib.astype(np.int32))
    s2_c = cp.asarray(s2.astype(np.uint64))[None, :]
    a = tiles_u32[:, ia_c].astype(cp.uint64)
    b = tiles_u32[:, ib_c].astype(cp.uint64)
    merged = (a << cp.uint64(32)) | b
    win_a = ((merged >> s2_c) & cp.uint64(0xFFFFFFFF)).astype(cp.uint32)
    win_b = ((merged >> (s2_c + cp.uint64(4 * k))) & cp.uint64(0xFFFFFFFF)).astype(cp.uint32)
    del a, b, merged

    sh0, sh1, sh2 = 3 * k, 2 * k, 1 * k
    v_0l_x = mcg_lut_cp[(win_b >> sh0) & 0xFFFF]
    v_0l_y = mcg_lut_cp[(win_b >> sh1) & 0xFFFF]
    v_1l_x = mcg_lut_cp[(win_b >> sh2) & 0xFFFF]
    v_1l_y = mcg_lut_cp[win_b & 0xFFFF]
    v_0h_x = mcg_lut_cp[(win_a >> sh0) & 0xFFFF]
    v_0h_y = mcg_lut_cp[(win_a >> sh1) & 0xFFFF]
    v_1h_x = mcg_lut_cp[(win_a >> sh2) & 0xFFFF]
    v_1h_y = mcg_lut_cp[win_a & 0xFFFF]

    lanes = cp.arange(32, dtype=cp.int32)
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


def unpack_trellis_np(packed_i16: np.ndarray, k: int = K_BITS) -> np.ndarray:
    """CPU port of exllamav3 unpack_trellis_kernel<K>: [tiles, 16k] int16 -> [tiles, 256] uint16."""
    tiles = packed_i16.shape[0]
    P = np.ascontiguousarray(packed_i16).view(np.uint32).reshape(tiles, 8 * k).astype(np.uint64)
    t = np.arange(128, dtype=np.int64)
    b0 = t * 2 * k + k - 16 + 256 * k
    b2 = b0 + k + 16
    i0 = b0 // 32
    i1 = (b2 - 1) // 32
    s1 = (i1 + 1) * 32 - b2
    a = P[:, i0 % (k * 256 // 32)]
    b = P[:, i1 % (k * 256 // 32)]
    w1 = (((a << np.uint64(32)) | b) >> s1.astype(np.uint64)) & np.uint64(0xFFFFFFFF)
    w0 = (w1 >> np.uint64(k)) & np.uint64(0xFFFF)
    w1 = w1 & np.uint64(0xFFFF)
    out = np.empty((tiles, 256), dtype=np.uint16)
    out[:, 0::2] = w0.astype(np.uint16)
    out[:, 1::2] = w1.astype(np.uint16)
    return out


class Exl3McgK3Quantizer:
    def __init__(self, batch_tiles: int = BATCH_TILES):
        self.batch_tiles = batch_tiles
        mod = cp.RawModule(code=CUDA_QUANT_K3_SRC, options=("--std=c++17",))
        self.quant_fn = mod.get_function("quantize_tiles_mcg_k3")
        self.pack_fn = mod.get_function("pack_trellis_k3")
        self.had128 = cp.asarray(_HAD128, dtype=cp.float32)
        self.mcg_lut = cp.asarray(_MCG_LUT, dtype=cp.float32)
        perm_a, perm_i = make_tensor_core_perm()
        self.perm_a = cp.asarray(perm_a)
        self.perm_i = cp.asarray(perm_i)
        self.temp_edges = cp.empty((batch_tiles, 256, 8192), dtype=cp.uint16)
        self.out_w_buf = cp.empty((batch_tiles, 256), dtype=cp.float32)
        self.out_i_buf = cp.empty((batch_tiles, 256), dtype=cp.uint16)

    def quantize_tile_batch(self, tiles_f32: cp.ndarray, want_idx: bool = True):
        """Quantize [M, 256] float32 tiles (already permuted into tensor-core order)."""
        M = tiles_f32.shape[0]
        out_w = cp.empty((M, 256), dtype=cp.float32)
        out_i = cp.empty((M, 256), dtype=cp.uint16) if want_idx else None
        for off in range(0, M, self.batch_tiles):
            cnt = min(self.batch_tiles, M - off)
            sub_in = cp.ascontiguousarray(tiles_f32[off: off + cnt])
            sub_w = self.out_w_buf[:cnt]
            sub_i = self.out_i_buf[:cnt]
            self.quant_fn((cnt,), (512,), (sub_in, sub_w, sub_i, self.temp_edges))
            out_w[off: off + cnt] = sub_w
            if want_idx:
                out_i[off: off + cnt] = sub_i
        return out_w, out_i

    def quantize_expert_up_proj(
        self,
        w_bf16_kn: np.ndarray,      # [8192, 4096] uint16 BF16 from Amazon-FMR/Ergo-bf16
        suh_f16: np.ndarray,        # [8192] float16 shared layer suh (FIXED, bit-identical to Mia)
        svh_sign_f16: np.ndarray,   # [4096] float16 (only signs used)
        return_decoded: bool = False,
        selfcheck: bool = False,
    ):
        w_u16 = cp.asarray(w_bf16_kn, dtype=cp.uint16)
        w_kn = (w_u16.astype(cp.uint32) << cp.uint32(16)).view(cp.float32)  # [8192, 4096]
        del w_u16
        suh_cp = cp.asarray(suh_f16, dtype=cp.float16)
        suh_f32 = suh_cp.astype(cp.float32)
        sv_signs = cp.where(cp.asarray(svh_sign_f16, dtype=cp.float32) >= 0.0, 1.0, -1.0).astype(cp.float32)

        # Factor out the FIXED shared suh, per-output-channel RMS scale for svh.
        # Decode: W_kn = (Had128_L(Had128_R(W_q))) * suh[:, None] * svh[None, :]
        w_norm = w_kn / suh_f32[:, None]
        col_rms = cp.sqrt(cp.mean(w_norm * w_norm, axis=0))
        zero_cols = col_rms < 1e-30
        svh_init = cp.where(zero_cols, 0.0, sv_signs * col_rms / cp.float32(CODEBOOK_SCALE))
        svh_safe = cp.where(zero_cols, 1.0, svh_init)
        w_scaled = cp.where(zero_cols[None, :], 0.0, w_norm / svh_safe[None, :])
        del w_norm

        # Blockwise 128-Hadamard on N (right) and K (left)
        w_rot = (w_scaled.reshape(K_DIM, N_DIM // 128, 128) @ self.had128).reshape(K_DIM, N_DIM)
        del w_scaled
        w_rot = cp.einsum("ab,kbc->kac", self.had128, w_rot.reshape(K_DIM // 128, 128, N_DIM)).reshape(K_DIM, N_DIM)

        tiles = w_rot.reshape(TILES_K, 16, TILES_N, 16).transpose(0, 2, 1, 3).reshape(TOTAL_TILES, 256)
        tiles_tc = cp.ascontiguousarray(tiles[:, self.perm_a])
        del w_rot, tiles

        # coarse + fine g_scale search on 2048 strided sample tiles
        sample = cp.ascontiguousarray(tiles_tc[::64])
        coarse_scales = [0.6 + 0.15 * i for i in range(9)]
        best_c_s, best_c_mse = 1.0, 1e30
        for s in coarse_scales:
            qw, _ = self.quantize_tile_batch(sample * cp.float32(s), want_idx=False)
            mse = float(cp.mean((qw / cp.float32(s) - sample) ** 2))
            if mse < best_c_mse:
                best_c_mse, best_c_s = mse, s
        fine_step = 0.05
        fine_scales = [best_c_s + fine_step * (i - 2) for i in range(5)]
        fine_mses = []
        for s in fine_scales:
            qw, _ = self.quantize_tile_batch(sample * cp.float32(s), want_idx=False)
            fine_mses.append(float(cp.mean((qw / cp.float32(s) - sample) ** 2)))
        bi = min(range(5), key=lambda i: fine_mses[i])
        if 0 < bi < 4:
            y0, y1, y2 = fine_mses[bi - 1], fine_mses[bi], fine_mses[bi + 1]
            denom = y0 - 2.0 * y1 + y2
            off = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if denom > 0 else 0.0
        else:
            off = 0.0
        g_scale = max(fine_scales[bi] + off * fine_step, 0.05)

        svh_f32 = svh_init / cp.float32(g_scale)
        svh_f16_cp = svh_f32.astype(cp.float16)
        qw_tc, qi_tc = self.quantize_tile_batch(tiles_tc * cp.float32(g_scale))
        del tiles_tc, sample, qw_tc

        # Pack [131072, 256] uint16 -> [512, 256, 48] int16
        packed_u16 = cp.empty((TOTAL_TILES, WORDS), dtype=cp.uint16)
        self.pack_fn((TOTAL_TILES,), (128,), (packed_u16, qi_tc, np.int32(TOTAL_TILES)))
        trellis_i16 = packed_u16.view(cp.int16).reshape(TILES_K, TILES_N, WORDS)

        if selfcheck:
            rt = unpack_trellis_np(cp.asnumpy(packed_u16[:4096]))
            assert np.array_equal(rt, cp.asnumpy(qi_tc[:4096])), "pack/unpack round-trip mismatch"
            print("  [selfcheck] pack->unpack round trip OK on 4096 tiles", flush=True)
        del qi_tc

        # Closed-form per-output-channel svh refinement against BF16.
        w_dec_nk = decode_exl3_mcg_gpu(trellis_i16, suh_cp, svh_f16_cp, self.had128, self.mcg_lut)
        w_orig_nk = w_kn.T
        num = cp.sum(w_orig_nk * w_dec_nk, axis=1)
        den = cp.sum(w_dec_nk * w_dec_nk, axis=1)
        alpha = cp.where(den > 1e-20, num / den, 1.0)
        alpha = cp.clip(alpha, 0.5, 2.0)
        del w_dec_nk
        svh_opt_f16 = (svh_f16_cp.astype(cp.float32) * alpha).astype(cp.float16)

        w_dec_opt_nk = decode_exl3_mcg_gpu(trellis_i16, suh_cp, svh_opt_f16, self.had128, self.mcg_lut)
        err_bf16 = float(cp.linalg.norm(w_orig_nk - w_dec_opt_nk) / (cp.linalg.norm(w_orig_nk) + 1e-12))
        cos_w = float(cp.sum(w_orig_nk * w_dec_opt_nk) / (cp.linalg.norm(w_orig_nk) * cp.linalg.norm(w_dec_opt_nk) + 1e-12))
        dec_np = cp.asnumpy(w_dec_opt_nk) if return_decoded else None
        res = (cp.asnumpy(trellis_i16), cp.asnumpy(svh_opt_f16), err_bf16, g_scale, dec_np, cos_w)
        del w_kn, w_orig_nk, w_dec_opt_nk, packed_u16, trellis_i16
        return res


# ----------------------------------------------------------------------------------------
# Streaming safetensors writer (sorted-key layout identical to the K=4 writer; resumable)
# ----------------------------------------------------------------------------------------
DT_NP = {"I16": np.int16, "I32": np.int32, "F16": np.float16}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class RawShard:
    """Read raw tensor bytes + metadata of an existing safetensors file."""

    def __init__(self, path: Path):
        self.fp = open(path, "rb")
        n = struct.unpack("<Q", self.fp.read(8))[0]
        self.header = json.loads(self.fp.read(n).decode("utf-8"))
        self.base = 8 + n

    def raw(self, key: str) -> bytes:
        lo, hi = self.header[key]["data_offsets"]
        self.fp.seek(self.base + lo)
        return self.fp.read(hi - lo)

    def arr(self, key: str) -> np.ndarray:
        m = self.header[key]
        return np.frombuffer(self.raw(key), dtype=DT_NP[m["dtype"]]).reshape(m["shape"]).copy()


def build_layout(src: RawShard):
    """Sorted-key header for the new shard: dict key -> (dtype, shape, lo, hi)."""
    meta: dict[str, tuple[str, list[int], int]] = {}
    for e in range(256):
        p = f"model.layers.{LAYER}.mlp.experts.{e}"
        for suf in ("mcg", "suh", "svh", "trellis"):
            m = src.header[f"{p}.down_proj.{suf}"]
            meta[f"{p}.down_proj.{suf}"] = (m["dtype"], list(m["shape"]), 0)
        m = src.header[f"{p}.up_proj.mcg"]
        meta[f"{p}.up_proj.mcg"] = (m["dtype"], list(m["shape"]), 0)
        meta[f"{p}.up_proj.suh"] = ("F16", [K_DIM], 0)
        meta[f"{p}.up_proj.svh"] = ("F16", [N_DIM], 0)
        meta[f"{p}.up_proj.trellis"] = ("I16", [TILES_K, TILES_N, WORDS], 0)
    header: dict[str, dict] = {}
    off = 0
    for k in sorted(meta):
        dt, shape, _ = meta[k]
        nb = int(np.prod(shape)) * np.dtype(DT_NP[dt]).itemsize
        header[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hdr += b" " * ((8 - len(hdr) % 8) % 8)
    return header, hdr, 8 + len(hdr), off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-bin", default=r"D:\AI-projects\flare_stage_tmp\ergo_l5_bf16\ergo_l5_up_bf16.bin")
    ap.add_argument("--patched-k4", default=r"D:\AI-projects\flare_stage_tmp\pandora-ep4-cpu-moe\patched_exl3\model-experts-05.safetensors",
                    help="existing 4-bit patched shard: source of shared up suh, svh signs and the down_proj/mcg tensors")
    ap.add_argument("--mxfp4-dir", default="", help="optional Amazon MXFP4 dir (e.g. G:\\ergo_stage\\Ergo) for test-mode comparison")
    ap.add_argument("--out", default="")
    ap.add_argument("--report", default="", help="quant_report.json path (default: next to --out)")
    ap.add_argument("--bf16-repo", default="Amazon-FMR/Ergo-bf16")
    ap.add_argument("--bf16-sha", default="")
    ap.add_argument("--test-experts", default="", help="Comma-separated expert IDs for quick verification (no output written)")
    args = ap.parse_args()

    t_start = time.perf_counter()
    q = Exl3McgK3Quantizer()
    bf16_mm = np.memmap(args.bf16_bin, dtype=np.uint16, mode="r", shape=(256, K_DIM, N_DIM))
    src = RawShard(Path(args.patched_k4))

    # Shared up suh: must be identical for all 256 experts in the source shard.
    suh_raw = src.raw(f"model.layers.{LAYER}.mlp.experts.0.up_proj.suh")
    for e in range(1, 256):
        assert src.raw(f"model.layers.{LAYER}.mlp.experts.{e}.up_proj.suh") == suh_raw, f"suh differs at expert {e}"
    shared_suh = np.frombuffer(suh_raw, dtype=np.float16).copy()
    assert shared_suh.shape == (K_DIM,)
    mcg_raw = src.raw(f"model.layers.{LAYER}.mlp.experts.0.up_proj.mcg")
    assert np.frombuffer(mcg_raw, dtype=np.int32)[0] == MCG_VALUE

    if args.test_experts:
        eids = [int(x) for x in args.test_experts.split(",") if x.strip()]
        sfm = None
        if args.mxfp4_dir and Path(args.mxfp4_dir).exists():
            wm = json.load(open(Path(args.mxfp4_dir) / "model.safetensors.index.json"))["weight_map"]
            sfm = _PureSafeTensorReader(Path(args.mxfp4_dir) / wm["layers.5.feed_forward.up_proj"])
        for n, eid in enumerate(eids):
            t0 = time.perf_counter()
            epfx = f"model.layers.{LAYER}.mlp.experts.{eid}"
            sv = src.arr(f"{epfx}.up_proj.svh")
            trellis, svh, err_bf16, g_sc, w_dec_nk, cos_w = q.quantize_expert_up_proj(
                bf16_mm[eid], shared_suh, sv, return_decoded=True, selfcheck=(n == 0))
            dt = time.perf_counter() - t0
            assert trellis.shape == (TILES_K, TILES_N, WORDS) and trellis.dtype == np.int16
            w_bf16_nk = ((bf16_mm[eid].astype(np.uint32) << np.uint32(16)).view(np.float32)).T
            # independent CPU decode (helper module, separate implementation)
            w_cpu = decode_exl3_mcg_matrix(trellis, shared_suh, svh, k_bits=3)
            err_cpu = float(np.linalg.norm(w_bf16_nk - w_cpu) / np.linalg.norm(w_bf16_nk))
            dec_diff = float(np.max(np.abs(w_cpu - w_dec_nk)))
            line = (f"[K3-test] L05/E{eid:03d} ({dt:.1f}s, g={g_sc:.3f}): err_vs_BF16={err_bf16:.5f} cos_W={cos_w:.5f} | "
                    f"CPU-decode err={err_cpu:.5f} max|gpu-cpu|={dec_diff:.2e}")
            if sfm is not None:
                w_mx = decode_mxfp4_matrix(sfm.get_slice0("layers.5.feed_forward.up_proj", eid),
                                           sfm.get_slice0("layers.5.feed_forward.up_proj_scale", eid))
                err_mx = float(np.linalg.norm(w_bf16_nk - w_mx) / np.linalg.norm(w_bf16_nk))
                line += f" | MXFP4 err_vs_BF16={err_mx:.5f}"
            print(line, flush=True)
        print(f"K3_QUANTIZER_TEST_OK total={time.perf_counter() - t_start:.1f}s")
        return

    # ---------------------------- full 256-expert run ----------------------------
    assert args.out, "--out required for full 256-expert mode"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part = out_path.with_suffix(".safetensors.partial")
    prog_path = out_path.with_suffix(".progress.json")
    header, hdr_bytes, data_base, total_data = build_layout(src)
    expected_size = data_base + total_data
    print(f"[L05-K3] layout: header={len(hdr_bytes)} B, data={total_data} B, file={expected_size} B", flush=True)

    prog = {"done": [], "err": {}, "g": {}, "elapsed": 0.0}
    if part.exists() and prog_path.exists() and part.stat().st_size == expected_size:
        prog = json.load(open(prog_path))
        print(f"[L05-K3] RESUMING with {len(prog['done'])} experts done", flush=True)
    else:
        with open(part, "wb") as fp:
            fp.write(struct.pack("<Q", len(hdr_bytes)))
            fp.write(hdr_bytes)
            fp.truncate(expected_size)
    done = set(prog["done"])
    prior_elapsed = float(prog["elapsed"])

    t_all0 = time.perf_counter()
    fp = open(part, "r+b")

    def put(key: str, data: bytes):
        lo, hi = header[key]["data_offsets"]
        assert len(data) == hi - lo, (key, len(data), hi - lo)
        fp.seek(data_base + lo)
        fp.write(data)

    for eid in range(256):
        if eid in done:
            continue
        epfx = f"model.layers.{LAYER}.mlp.experts.{eid}"
        for suffix in ("trellis", "suh", "svh", "mcg"):
            put(f"{epfx}.down_proj.{suffix}", src.raw(f"{epfx}.down_proj.{suffix}"))
        sv = src.arr(f"{epfx}.up_proj.svh")
        trellis, svh, err_bf16, g_sc, _, _ = q.quantize_expert_up_proj(bf16_mm[eid], shared_suh, sv)
        put(f"{epfx}.up_proj.trellis", np.ascontiguousarray(trellis).tobytes())
        put(f"{epfx}.up_proj.suh", suh_raw)
        put(f"{epfx}.up_proj.svh", np.ascontiguousarray(svh).tobytes())
        put(f"{epfx}.up_proj.mcg", mcg_raw)
        fp.flush()
        os.fsync(fp.fileno())
        done.add(eid)
        prog["err"][str(eid)] = err_bf16
        prog["g"][str(eid)] = g_sc
        prog["done"] = sorted(done)
        prog["elapsed"] = prior_elapsed + (time.perf_counter() - t_all0)
        tmp = prog_path.with_suffix(".progress.tmp")
        json.dump(prog, open(tmp, "w"))
        os.replace(tmp, prog_path)

        errs = list(prog["err"].values())
        if len(done) % 8 == 0 or eid in (206, 255) or len(done) <= 2:
            dt = time.perf_counter() - t_all0
            print(
                f"[L05-K3] {len(done):3d}/256 | E{eid:03d} err_vs_BF16={err_bf16:.5f} (g={g_sc:.3f}) | "
                f"mean={np.mean(errs):.5f} max={np.max(errs):.5f} | session={dt:.0f}s",
                flush=True,
            )
    fp.close()

    errs_all = [prog["err"][str(e)] for e in range(256)]
    g_all = [prog["g"][str(e)] for e in range(256)]
    os.replace(part, out_path)
    print(f"[L05-K3] hashing {out_path} ...", flush=True)
    out_sha = sha256_file(out_path)
    sz = out_path.stat().st_size
    runtime = prior_elapsed + (time.perf_counter() - t_all0)
    print(
        f"[L05-K3] DONE! {out_path} ({sz} B, sha256={out_sha}) | 256-expert err_vs_BF16: "
        f"mean={np.mean(errs_all):.5f}, max={np.max(errs_all):.5f} (E{int(np.argmax(errs_all))}), "
        f"L05/E206={errs_all[206]:.5f} | quantize runtime {runtime:.0f}s"
    )

    report = {
        "layer": LAYER,
        "bits_up": 3,
        "format": "exl3 v1.2.0 mcg 0xCBAC1FED, up_proj K=3, trellis I16 [512,256,48]",
        "bf16_source": {"repo": args.bf16_repo, "sha": args.bf16_sha, "bin": args.bf16_bin,
                        "tensor": "layers.5.feed_forward.up_proj [256,8192,4096] BF16"},
        "input_shard_4bit": {"path": args.patched_k4, "sha256": sha256_file(Path(args.patched_k4))},
        "script": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve())},
        "output": {"path": str(out_path), "size_bytes": sz, "sha256": out_sha},
        "summary": {
            "err_vs_bf16_mean": float(np.mean(errs_all)),
            "err_vs_bf16_max": float(np.max(errs_all)),
            "err_vs_bf16_max_expert": int(np.argmax(errs_all)),
            "err_vs_bf16_min": float(np.min(errs_all)),
            "err_vs_bf16_E206": errs_all[206],
            "quantize_runtime_s": runtime,
        },
        "per_expert": [{"expert": e, "err_vs_bf16": errs_all[e], "g_scale": g_all[e]} for e in range(256)],
    }
    rp = Path(args.report) if args.report else out_path.parent / "quant_report.json"
    json.dump(report, open(rp, "w"), indent=2)
    print(f"[L05-K3] report -> {rp}")
    print("L05_EXL3_K3_REQUANT_OK")


if __name__ == "__main__":
    main()
