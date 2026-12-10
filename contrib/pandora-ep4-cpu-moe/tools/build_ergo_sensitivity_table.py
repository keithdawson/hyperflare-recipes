#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline Amazon MXFP4 vs Mia EXL3 (mcg 0xCBAC1FED) sensitivity-table builder & parity sweep.

For every MoE layer (1..63) and expert (0..255), computes the exact relative Frobenius weight
discrepancy between official serving precision (Amazon-FMR/Ergo MXFP4 4.25 bpw) and Mia-AiLab's
2.50 bpw EXL3 checkpoint (up=2 bpw, down=3 bpw):

    err_up = ||W_mxfp4_up - W_exl3_up||_F / ||W_mxfp4_up||_F
    err_dn = ||W_mxfp4_dn - W_exl3_dn||_F / ||W_mxfp4_dn||_F
    score  = (err_up + err_dn) * routing_frequency

This serves two purposes:
  1. Full-model EXL3 vs MXFP4 weight-space parity sweep (flags any decode bug if err >= 0.90).
  2. Builds the 63 x 256 float32 sensitivity table consumed by Improvement 2.6
     (`FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE`) to tie-break equal-cost overflow candidates toward
     the highest-sensitivity experts at zero speed cost.

Supports:
  - Pure NumPy CPU fallback (zero external dependencies beyond numpy).
  - Automatic CuPy CUDA acceleration (`--device auto|gpu|cpu`) for ~300x faster expert decoding.
  - Sequential whole-layer parallel I/O (`--sequential-layer`) to avoid random HDD/SMB seeks.
  - Atomic per-layer resumable checkpointing (`--resume-dir`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gc
import hashlib
import json
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np

_ST_DTYPES = {
    "U8": np.uint8,
    "I8": np.int8,
    "I16": np.int16,
    "U16": np.uint16,
    "F16": np.float16,
    "I32": np.int32,
    "U32": np.uint32,
    "F32": np.float32,
}


class _PureSafeTensorReader:
    """Zero-dependency safetensors reader supporting slice-0 and full-tensor reads."""

    def __init__(self, path: Path) -> None:
        self._fp = open(path, "rb", buffering=16 * 1024 * 1024)
        hlen = struct.unpack("<Q", self._fp.read(8))[0]
        self._header = json.loads(self._fp.read(hlen).decode("utf-8"))
        self._data_base = 8 + hlen

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> "_PureSafeTensorReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def get_tensor(self, key: str) -> np.ndarray:
        meta = self._header[key]
        dt = _ST_DTYPES[meta["dtype"]]
        lo, hi = meta["data_offsets"]
        self._fp.seek(self._data_base + lo)
        buf = self._fp.read(hi - lo)
        return np.frombuffer(buf, dtype=dt).reshape(meta["shape"]).copy()

    def get_slice0(self, key: str, idx: int) -> np.ndarray:
        meta = self._header[key]
        dt = _ST_DTYPES[meta["dtype"]]
        shape = meta["shape"]
        lo, _hi = meta["data_offsets"]
        elem_size = np.dtype(dt).itemsize
        stride0 = int(np.prod(shape[1:])) * elem_size
        self._fp.seek(self._data_base + lo + idx * stride0)
        buf = self._fp.read(stride0)
        return np.frombuffer(buf, dtype=dt).reshape(shape[1:]).copy()


class _InMemorySafeTensors:
    """Reads an entire safetensors file sequentially once into RAM for zero-seek tensor access."""

    def __init__(self, path: Path) -> None:
        with open(path, "rb", buffering=16 * 1024 * 1024) as fp:
            hlen = struct.unpack("<Q", fp.read(8))[0]
            self._header = json.loads(fp.read(hlen).decode("utf-8"))
            self._blob = fp.read()

    def view_tensor(self, key: str) -> np.ndarray:
        meta = self._header[key]
        dt = _ST_DTYPES[meta["dtype"]]
        lo, hi = meta["data_offsets"]
        return np.frombuffer(self._blob, dtype=dt, count=(hi - lo) // np.dtype(dt).itemsize, offset=lo).reshape(
            meta["shape"]
        )


NUM_LAYERS = 63
NUM_EXPERTS = 256
HIDDEN = 8192
INTER = 4096

# OCP MXFP4 E2M1 4-bit nibble lookup table
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_UE8M0_LUT = np.array([0.0 if i == 255 else float(2.0 ** (i - 127)) for i in range(256)], dtype=np.float32)


def _build_had128() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return h / np.float32(np.sqrt(128.0))


def _build_mcg_lut() -> np.ndarray:
    """Exact 65536-entry ExLlamaV3 v1.2.0 `mcg` (0xCBAC1FED) FP16 lookup table matching CUDA PTX."""
    states = np.arange(65536, dtype=np.uint32)
    prod = (states * np.uint32(0xCBAC1FED)) & np.uint32(0xFFFFFFFF)
    # lop3.b32 (0x6a): (prod & 0x8fff8fff) ^ 0x3b603b60, then f16x2 add of lo16 + hi16
    masked = (prod & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
    lo16 = (masked & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    hi16 = ((masked >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    return (lo16.astype(np.float32) + hi16.astype(np.float32)).astype(np.float16).astype(np.float32)


def _lane_geom_tables(k_bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact port of `exlr8_lane_geom<K>` from `ergo_exlr8_ep8_sm89.cu`."""
    ring = 8 * k_bits
    lanes = np.arange(32, dtype=np.uint32)
    b1 = (8 * lanes + 257) * k_bits
    b0 = b1 - 16
    b2 = b1 + 7 * k_bits
    i0 = b0 >> 5
    i2 = (b2 - 1) >> 5
    ia = np.where(i0 >= ring, i0 - ring, i0)
    ib = np.where(i2 >= ring, i2 - ring, i2)
    s2 = (i2 + 1) * 32 - b2
    return ia, ib, s2


_HAD128 = _build_had128()
_MCG_LUT = _build_mcg_lut()
_GEOM_CACHE = {2: _lane_geom_tables(2), 3: _lane_geom_tables(3)}


def decode_exl3_mcg_matrix(
    trellis_i16: np.ndarray,
    suh_f16: np.ndarray,
    svh_f16: np.ndarray,
    k_bits: int,
) -> np.ndarray:
    """Decode Mia EXL3 `mcg` trellis `[K/16, N/16, 16*K]` into `[N, K]` float32 (exact CUDA match)."""
    k16, n16, words16 = trellis_i16.shape
    tw = 8 * k_bits
    assert words16 == 16 * k_bits
    tiles_u32 = np.ascontiguousarray(trellis_i16).view(np.uint32).reshape(k16 * n16, tw)
    ia, ib, s2 = _GEOM_CACHE[k_bits]

    a = tiles_u32[:, ia].astype(np.uint64)
    b = tiles_u32[:, ib].astype(np.uint64)
    merged = (a << np.uint64(32)) | b
    win_a = ((merged >> s2[None, :].astype(np.uint64)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    win_b = ((merged >> (s2[None, :] + 4 * k_bits).astype(np.uint64)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)

    sh0, sh1, sh2 = 3 * k_bits, 2 * k_bits, 1 * k_bits
    v_0l_x = _MCG_LUT[(win_b >> sh0) & 0xFFFF]
    v_0l_y = _MCG_LUT[(win_b >> sh1) & 0xFFFF]
    v_1l_x = _MCG_LUT[(win_b >> sh2) & 0xFFFF]
    v_1l_y = _MCG_LUT[win_b & 0xFFFF]
    v_0h_x = _MCG_LUT[(win_a >> sh0) & 0xFFFF]
    v_0h_y = _MCG_LUT[(win_a >> sh1) & 0xFFFF]
    v_1h_x = _MCG_LUT[(win_a >> sh2) & 0xFFFF]
    v_1h_y = _MCG_LUT[win_a & 0xFFFF]

    lanes = np.arange(32, dtype=np.int32)
    g = lanes >> 2
    t = lanes & 3
    out_tiles = np.empty((k16 * n16, 16, 16), dtype=np.float32)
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

    w_tmp = w_rot.reshape(n_dim, k_dim // 128, 128) @ _HAD128
    w_tmp = w_tmp.reshape(n_dim // 128, 128, k_dim)
    w_full = np.einsum("ab,nbc->nac", _HAD128, w_tmp, optimize=True).reshape(n_dim, k_dim)
    w_full *= svh_f16.astype(np.float32)[:, None]
    w_full *= suh_f16.astype(np.float32)[None, :]
    return w_full


def decode_mxfp4_matrix(packed_u8: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    """Decode OCP MXFP4 `[rows, cols/2]` U8 + `[rows, cols/32]` UE8M0 into `[rows, cols]` float32."""
    rows, half_cols = packed_u8.shape
    cols = half_cols * 2
    lo = _E2M1_LUT[packed_u8 & 0x0F]
    hi = _E2M1_LUT[(packed_u8 >> 4) & 0x0F]
    vals = np.empty((rows, cols), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    sc = _UE8M0_LUT[scales_u8]
    vals = vals.reshape(rows, cols // 32, 32) * sc[:, :, None]
    return vals.reshape(rows, cols)


class _CuPyEvaluator:
    """CuPy CUDA implementation matching CPU decode_mxfp4_matrix & decode_exl3_mcg_matrix."""

    def __init__(self) -> None:
        import cupy as cp

        self.cp = cp
        self.e2m1 = cp.asarray(_E2M1_LUT)
        self.ue8m0 = cp.asarray(_UE8M0_LUT)
        self.had128 = cp.asarray(_HAD128)
        self.mcg_lut = cp.asarray(_MCG_LUT)
        lanes = cp.arange(32, dtype=cp.int32)
        self.g = lanes >> 2
        self.t = lanes & 3
        self.geom = {}
        for k_bits in (2, 3):
            ia, ib, s2 = _GEOM_CACHE[k_bits]
            self.geom[k_bits] = (
                cp.asarray(ia),
                cp.asarray(ib),
                cp.asarray(s2, dtype=cp.uint64)[None, :],
            )

    def decode_mxfp4(self, packed_u8: np.ndarray, scales_u8: np.ndarray):
        cp = self.cp
        p = cp.asarray(packed_u8)
        s = cp.asarray(scales_u8)
        rows, half_cols = p.shape
        cols = half_cols * 2
        vals = cp.empty((rows, cols), dtype=cp.float32)
        vals[:, 0::2] = self.e2m1[p & 0x0F]
        vals[:, 1::2] = self.e2m1[(p >> 4) & 0x0F]
        sc = self.ue8m0[s]
        vals = vals.reshape(rows, cols // 32, 32) * sc[:, :, None]
        return vals.reshape(rows, cols)

    def decode_exl3_mcg(
        self,
        trellis_i16: np.ndarray,
        suh_f16: np.ndarray,
        svh_f16: np.ndarray,
        k_bits: int,
    ):
        cp = self.cp
        k16, n16, words16 = trellis_i16.shape
        tw = 8 * k_bits
        assert words16 == 16 * k_bits
        tiles_u32 = cp.asarray(np.ascontiguousarray(trellis_i16).view(np.uint32).reshape(k16 * n16, tw))
        ia, ib, s2 = self.geom[k_bits]

        a = tiles_u32[:, ia].astype(cp.uint64)
        b = tiles_u32[:, ib].astype(cp.uint64)
        merged = (a << cp.uint64(32)) | b
        win_a = ((merged >> s2) & cp.uint64(0xFFFFFFFF)).astype(cp.uint32)
        win_b = ((merged >> (s2 + cp.uint64(4 * k_bits))) & cp.uint64(0xFFFFFFFF)).astype(cp.uint32)

        sh0, sh1, sh2 = 3 * k_bits, 2 * k_bits, 1 * k_bits
        out_tiles = cp.empty((k16 * n16, 16, 16), dtype=cp.float32)
        g, t = self.g, self.t
        out_tiles[:, g, 2 * t + 0] = self.mcg_lut[(win_b >> sh0) & 0xFFFF]
        out_tiles[:, g, 2 * t + 1] = self.mcg_lut[(win_b >> sh1) & 0xFFFF]
        out_tiles[:, g, 2 * t + 8] = self.mcg_lut[(win_b >> sh2) & 0xFFFF]
        out_tiles[:, g, 2 * t + 9] = self.mcg_lut[win_b & 0xFFFF]
        out_tiles[:, g + 8, 2 * t + 0] = self.mcg_lut[(win_a >> sh0) & 0xFFFF]
        out_tiles[:, g + 8, 2 * t + 1] = self.mcg_lut[(win_a >> sh1) & 0xFFFF]
        out_tiles[:, g + 8, 2 * t + 8] = self.mcg_lut[(win_a >> sh2) & 0xFFFF]
        out_tiles[:, g + 8, 2 * t + 9] = self.mcg_lut[win_a & 0xFFFF]

        n_dim = n16 * 16
        k_dim = k16 * 16
        w_rot = out_tiles.reshape(k16, n16, 16, 16).transpose(1, 2, 0, 3).reshape(n_dim, k_dim)
        w_tmp = cp.matmul(w_rot.reshape(n_dim, k_dim // 128, 128), self.had128)
        w_tmp = w_tmp.reshape(n_dim // 128, 128, k_dim)
        w_full = cp.matmul(self.had128, w_tmp).reshape(n_dim, k_dim)
        w_full *= cp.asarray(svh_f16, dtype=cp.float32)[:, None]
        w_full *= cp.asarray(suh_f16, dtype=cp.float32)[None, :]
        return w_full

    def rel_err(
        self,
        packed_u8: np.ndarray,
        scales_u8: np.ndarray,
        trellis_i16: np.ndarray,
        suh_f16: np.ndarray,
        svh_f16: np.ndarray,
        k_bits: int,
    ) -> float:
        cp = self.cp
        w_m = self.decode_mxfp4(packed_u8, scales_u8)
        w_e = self.decode_exl3_mcg(trellis_i16, suh_f16, svh_f16, k_bits)
        norm_m = float(cp.linalg.norm(w_m)) + 1e-12
        diff = w_m - w_e
        err = float(cp.linalg.norm(diff)) / norm_m
        return err


def _cupy_available() -> bool:
    try:
        import cupy as cp

        _ = cp.zeros(1, dtype=cp.float32)
        return True
    except Exception:
        return False


def _process_layer_cpu(task: tuple[int, str, str, dict[str, str], list[int], list[int]]) -> dict[str, Any]:
    layer_1b, mxfp4_dir, exl3_dir, mxfp4_wm, expert_ids, layer_counts = task
    exl3_file = Path(exl3_dir) / f"model-experts-{layer_1b:02d}.safetensors"
    up_key = f"layers.{layer_1b}.feed_forward.up_proj"
    up_sc_key = f"layers.{layer_1b}.feed_forward.up_proj_scale"
    dn_key = f"layers.{layer_1b}.feed_forward.down_proj"
    dn_sc_key = f"layers.{layer_1b}.feed_forward.down_proj_scale"

    mxfp4_handles: dict[str, _PureSafeTensorReader] = {}
    try:
        def _reader(key: str) -> _PureSafeTensorReader:
            shard = mxfp4_wm[key]
            h = mxfp4_handles.get(shard)
            if h is None:
                h = _PureSafeTensorReader(Path(mxfp4_dir) / shard)
                mxfp4_handles[shard] = h
            return h

        r_up = _reader(up_key)
        r_up_sc = _reader(up_sc_key)
        r_dn = _reader(dn_key)
        r_dn_sc = _reader(dn_sc_key)

        total_cnt = float(sum(layer_counts)) or 1.0
        err_up_row = [0.0] * NUM_EXPERTS
        err_dn_row = [0.0] * NUM_EXPERTS
        score_row = [0.0] * NUM_EXPERTS
        max_err = 0.0

        with _PureSafeTensorReader(exl3_file) as fe:
            for e in expert_ids:
                pfx = f"model.layers.{layer_1b}.mlp.experts.{e}"
                w_mxfp4_up = decode_mxfp4_matrix(r_up.get_slice0(up_key, e), r_up_sc.get_slice0(up_sc_key, e))
                w_exl3_up = decode_exl3_mcg_matrix(
                    fe.get_tensor(f"{pfx}.up_proj.trellis"),
                    fe.get_tensor(f"{pfx}.up_proj.suh"),
                    fe.get_tensor(f"{pfx}.up_proj.svh"),
                    k_bits=2,
                )
                norm_up = float(np.linalg.norm(w_mxfp4_up)) + 1e-12
                eu = float(np.linalg.norm(w_mxfp4_up - w_exl3_up)) / norm_up

                w_mxfp4_dn = decode_mxfp4_matrix(r_dn.get_slice0(dn_key, e), r_dn_sc.get_slice0(dn_sc_key, e))
                w_exl3_dn = decode_exl3_mcg_matrix(
                    fe.get_tensor(f"{pfx}.down_proj.trellis"),
                    fe.get_tensor(f"{pfx}.down_proj.suh"),
                    fe.get_tensor(f"{pfx}.down_proj.svh"),
                    k_bits=3,
                )
                norm_dn = float(np.linalg.norm(w_mxfp4_dn)) + 1e-12
                ed = float(np.linalg.norm(w_mxfp4_dn - w_exl3_dn)) / norm_dn

                if not np.isfinite(eu) or not np.isfinite(ed) or eu >= 0.90 or ed >= 0.90:
                    raise RuntimeError(
                        f"Parity anomaly at L{layer_1b:02d}/E{e:03d}: err_up={eu:.4f}, err_dn={ed:.4f}"
                    )
                max_err = max(max_err, eu, ed)
                err_up_row[e] = round(eu, 6)
                err_dn_row[e] = round(ed, 6)
                freq = float(layer_counts[e]) / total_cnt
                score_row[e] = round((eu + ed) * freq, 8)
        return {
            "layer": layer_1b,
            "err_up": err_up_row,
            "err_dn": err_dn_row,
            "scores": score_row,
            "max_err": max_err,
        }
    finally:
        for h in mxfp4_handles.values():
            h.close()
        mxfp4_handles.clear()


def _read_mxfp4_layer_sequential(
    layer_1b: int, mxfp4_dir: Path, mxfp4_wm: dict[str, str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keys = [
        f"layers.{layer_1b}.feed_forward.up_proj",
        f"layers.{layer_1b}.feed_forward.up_proj_scale",
        f"layers.{layer_1b}.feed_forward.down_proj",
        f"layers.{layer_1b}.feed_forward.down_proj_scale",
    ]
    handles: dict[str, _PureSafeTensorReader] = {}
    out: list[np.ndarray] = []
    try:
        for k in keys:
            shard = mxfp4_wm[k]
            h = handles.get(shard)
            if h is None:
                h = _PureSafeTensorReader(mxfp4_dir / shard)
                handles[shard] = h
            out.append(h.get_tensor(k))
    finally:
        for h in handles.values():
            h.close()
    return out[0], out[1], out[2], out[3]


def _process_layer_gpu(
    ev: _CuPyEvaluator,
    layer_1b: int,
    mxfp4_dir: Path,
    exl3_dir: Path,
    mxfp4_wm: dict[str, str],
    expert_ids: list[int],
    layer_counts: list[int],
    sequential_layer: bool,
) -> dict[str, Any]:
    exl3_file = exl3_dir / f"model-experts-{layer_1b:02d}.safetensors"
    total_cnt = float(sum(layer_counts)) or 1.0
    err_up_row = [0.0] * NUM_EXPERTS
    err_dn_row = [0.0] * NUM_EXPERTS
    score_row = [0.0] * NUM_EXPERTS
    max_err = 0.0

    t_io0 = time.perf_counter()
    if sequential_layer and len(expert_ids) > 16:
        # Read MXFP4 layer tensors and EXL3 layer file sequentially in parallel (2 separate I/O streams).
        with ThreadPoolExecutor(max_workers=2) as io_pool:
            f_mxfp4 = io_pool.submit(_read_mxfp4_layer_sequential, layer_1b, mxfp4_dir, mxfp4_wm)
            f_exl3 = io_pool.submit(_InMemorySafeTensors, exl3_file)
            up_all, up_sc_all, dn_all, dn_sc_all = f_mxfp4.result()
            exl3_mem = f_exl3.result()
        t_io = time.perf_counter() - t_io0

        t_gpu0 = time.perf_counter()
        try:
            for e in expert_ids:
                pfx = f"model.layers.{layer_1b}.mlp.experts.{e}"
                eu = ev.rel_err(
                    up_all[e],
                    up_sc_all[e],
                    exl3_mem.view_tensor(f"{pfx}.up_proj.trellis"),
                    exl3_mem.view_tensor(f"{pfx}.up_proj.suh"),
                    exl3_mem.view_tensor(f"{pfx}.up_proj.svh"),
                    k_bits=2,
                )
                ed = ev.rel_err(
                    dn_all[e],
                    dn_sc_all[e],
                    exl3_mem.view_tensor(f"{pfx}.down_proj.trellis"),
                    exl3_mem.view_tensor(f"{pfx}.down_proj.suh"),
                    exl3_mem.view_tensor(f"{pfx}.down_proj.svh"),
                    k_bits=3,
                )
                if not np.isfinite(eu) or not np.isfinite(ed) or eu >= 0.90 or ed >= 0.90:
                    raise RuntimeError(
                        f"Parity anomaly at L{layer_1b:02d}/E{e:03d}: err_up={eu:.4f}, err_dn={ed:.4f}"
                    )
                max_err = max(max_err, eu, ed)
                err_up_row[e] = round(eu, 6)
                err_dn_row[e] = round(ed, 6)
                freq = float(layer_counts[e]) / total_cnt
                score_row[e] = round((eu + ed) * freq, 8)
        finally:
            del up_all, up_sc_all, dn_all, dn_sc_all, exl3_mem
            gc.collect()
        t_gpu = time.perf_counter() - t_gpu0
    else:
        up_key = f"layers.{layer_1b}.feed_forward.up_proj"
        up_sc_key = f"layers.{layer_1b}.feed_forward.up_proj_scale"
        dn_key = f"layers.{layer_1b}.feed_forward.down_proj"
        dn_sc_key = f"layers.{layer_1b}.feed_forward.down_proj_scale"
        mxfp4_handles: dict[str, _PureSafeTensorReader] = {}
        try:
            def _reader(key: str) -> _PureSafeTensorReader:
                shard = mxfp4_wm[key]
                h = mxfp4_handles.get(shard)
                if h is None:
                    h = _PureSafeTensorReader(mxfp4_dir / shard)
                    mxfp4_handles[shard] = h
                return h

            r_up, r_up_sc = _reader(up_key), _reader(up_sc_key)
            r_dn, r_dn_sc = _reader(dn_key), _reader(dn_sc_key)
            t_io = 0.0
            t_gpu = 0.0
            with _PureSafeTensorReader(exl3_file) as fe:
                for e in expert_ids:
                    t0 = time.perf_counter()
                    pfx = f"model.layers.{layer_1b}.mlp.experts.{e}"
                    up_p, up_s = r_up.get_slice0(up_key, e), r_up_sc.get_slice0(up_sc_key, e)
                    dn_p, dn_s = r_dn.get_slice0(dn_key, e), r_dn_sc.get_slice0(dn_sc_key, e)
                    ut, usu, usv = (
                        fe.get_tensor(f"{pfx}.up_proj.trellis"),
                        fe.get_tensor(f"{pfx}.up_proj.suh"),
                        fe.get_tensor(f"{pfx}.up_proj.svh"),
                    )
                    dt, dsu, dsv = (
                        fe.get_tensor(f"{pfx}.down_proj.trellis"),
                        fe.get_tensor(f"{pfx}.down_proj.suh"),
                        fe.get_tensor(f"{pfx}.down_proj.svh"),
                    )
                    t1 = time.perf_counter()
                    eu = ev.rel_err(up_p, up_s, ut, usu, usv, k_bits=2)
                    ed = ev.rel_err(dn_p, dn_s, dt, dsu, dsv, k_bits=3)
                    t2 = time.perf_counter()
                    t_io += t1 - t0
                    t_gpu += t2 - t1
                    if not np.isfinite(eu) or not np.isfinite(ed) or eu >= 0.90 or ed >= 0.90:
                        raise RuntimeError(
                            f"Parity anomaly at L{layer_1b:02d}/E{e:03d}: err_up={eu:.4f}, err_dn={ed:.4f}"
                        )
                    max_err = max(max_err, eu, ed)
                    err_up_row[e] = round(eu, 6)
                    err_dn_row[e] = round(ed, 6)
                    freq = float(layer_counts[e]) / total_cnt
                    score_row[e] = round((eu + ed) * freq, 8)
        finally:
            for h in mxfp4_handles.values():
                h.close()

    return {
        "layer": layer_1b,
        "err_up": err_up_row,
        "err_dn": err_dn_row,
        "scores": score_row,
        "max_err": max_err,
        "io_s": round(t_io, 2),
        "gpu_s": round(t_gpu, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 63x256 Ergo MXFP4 vs EXL3 sensitivity table.")
    ap.add_argument("--mxfp4-dir", type=Path, required=True, help="Amazon Ergo MXFP4 checkpoint directory")
    ap.add_argument("--exl3-dir", type=Path, required=True, help="Mia EXL3 mcg checkpoint directory")
    ap.add_argument("--counts-json", type=Path, required=True, help="Hugh ergo_63L_expert_counts.json")
    ap.add_argument("--out", type=Path, required=True, help="Output sensitivity JSON path")
    ap.add_argument("--workers", type=int, default=4, help="Parallel CPU worker processes (CPU mode only)")
    ap.add_argument(
        "--device",
        choices=("auto", "gpu", "cpu"),
        default="auto",
        help="Compute backend: auto (CuPy GPU if available, else NumPy CPU), gpu, or cpu",
    )
    ap.add_argument(
        "--no-sequential-layer",
        action="store_true",
        help="Disable whole-layer sequential reads in GPU mode (uses per-expert seeks instead)",
    )
    ap.add_argument(
        "--resume-dir",
        type=Path,
        default=None,
        help="Optional directory for atomic per-layer JSON checkpoints (enables resuming interrupted sweeps)",
    )
    ap.add_argument(
        "--sample-check",
        action="store_true",
        help="Fast parity smoke check on 4 representative experts across layers 1, 32, 63",
    )
    args = ap.parse_args()

    use_gpu = _cupy_available() if args.device == "auto" else (args.device == "gpu")
    wm = json.loads((args.mxfp4_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    counts_all = json.loads(args.counts_json.read_text(encoding="utf-8"))["counts_all"]

    if args.sample_check:
        tasks = [
            (1, str(args.mxfp4_dir), str(args.exl3_dir), wm, [0, 7], counts_all[0]),
            (32, str(args.mxfp4_dir), str(args.exl3_dir), wm, [128], counts_all[31]),
            (63, str(args.mxfp4_dir), str(args.exl3_dir), wm, [255], counts_all[62]),
        ]
    else:
        tasks = [
            (li + 1, str(args.mxfp4_dir), str(args.exl3_dir), wm, list(range(NUM_EXPERTS)), counts_all[li])
            for li in range(NUM_LAYERS)
        ]

    if args.resume_dir is not None:
        args.resume_dir.mkdir(parents=True, exist_ok=True)

    layers_scores: dict[str, list[float]] = {str(i + 1): [0.0] * NUM_EXPERTS for i in range(NUM_LAYERS)}
    err_up_all: list[float] = []
    err_dn_all: list[float] = []
    results: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    if use_gpu:
        print(
            f"[sensitivity] Using CuPy GPU backend (sequential_layer={not args.no_sequential_layer}, "
            f"tasks={len(tasks)})",
            flush=True,
        )
        ev = _CuPyEvaluator()
        done_count = 0
        computed_count = 0
        t_compute_start = time.perf_counter()
        for layer_1b, _m, _e, _wm, eids, lcounts in tasks:
            ckpt = (args.resume_dir / f"layer_{layer_1b:02d}.json") if args.resume_dir else None
            if ckpt is not None and ckpt.exists():
                res = json.loads(ckpt.read_text(encoding="utf-8"))
                results.append(res)
                done_count += 1
                print(
                    f"[sensitivity] L{layer_1b:02d}/{len(tasks)} RESUMED from {ckpt.name} "
                    f"(max_err={res['max_err']:.4f})",
                    flush=True,
                )
                continue
            res = _process_layer_gpu(
                ev,
                layer_1b,
                args.mxfp4_dir,
                args.exl3_dir,
                wm,
                eids,
                lcounts,
                sequential_layer=(not args.no_sequential_layer),
            )
            if ckpt is not None:
                tmp = ckpt.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(res, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
                tmp.replace(ckpt)
            results.append(res)
            done_count += 1
            computed_count += 1
            elapsed = time.perf_counter() - t_compute_start
            rem = len(tasks) - done_count
            eta_min = (elapsed / computed_count) * rem / 60.0 if computed_count > 0 else 0.0
            print(
                f"[sensitivity] L{layer_1b:02d} ({done_count}/{len(tasks)}) "
                f"io={res['io_s']:.1f}s gpu={res['gpu_s']:.2f}s max_err={res['max_err']:.4f} "
                f"elapsed={elapsed/60.0:.1f}m eta={eta_min:.1f}m",
                flush=True,
            )
    else:
        print(f"[sensitivity] Using NumPy CPU backend (workers={args.workers}, tasks={len(tasks)})", flush=True)
        pending = []
        for t in tasks:
            layer_1b = t[0]
            ckpt = (args.resume_dir / f"layer_{layer_1b:02d}.json") if args.resume_dir else None
            if ckpt is not None and ckpt.exists():
                results.append(json.loads(ckpt.read_text(encoding="utf-8")))
            else:
                pending.append(t)
        if args.workers <= 1 or len(pending) <= 1:
            for t in pending:
                res = _process_layer_cpu(t)
                if args.resume_dir is not None:
                    ckpt = args.resume_dir / f"layer_{res['layer']:02d}.json"
                    tmp = ckpt.with_suffix(".json.tmp")
                    tmp.write_text(json.dumps(res, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
                    tmp.replace(ckpt)
                results.append(res)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for res in pool.map(_process_layer_cpu, pending):
                    if args.resume_dir is not None:
                        ckpt = args.resume_dir / f"layer_{res['layer']:02d}.json"
                        tmp = ckpt.with_suffix(".json.tmp")
                        tmp.write_text(json.dumps(res, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
                        tmp.replace(ckpt)
                    results.append(res)

    results.sort(key=lambda r: int(r["layer"]))
    for res in results:
        lk = str(res["layer"])
        layers_scores[lk] = res["scores"]
        for v in res["err_up"]:
            if v > 0.0:
                err_up_all.append(v)
        for v in res["err_dn"]:
            if v > 0.0:
                err_dn_all.append(v)

    doc = {
        "format": "ergo-sensitivity-v1",
        "meta": {
            "num_experts": NUM_EXPERTS,
            "num_layers": NUM_LAYERS,
            "sample_check": bool(args.sample_check),
            "mean_rel_err_up": round(float(np.mean(err_up_all)), 6) if err_up_all else 0.0,
            "mean_rel_err_dn": round(float(np.mean(err_dn_all)), 6) if err_dn_all else 0.0,
            "max_rel_err_up": round(float(np.max(err_up_all)), 6) if err_up_all else 0.0,
            "max_rel_err_dn": round(float(np.max(err_dn_all)), 6) if err_dn_all else 0.0,
        },
        "layers": layers_scores,
    }
    payload = (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    total_min = (time.perf_counter() - t_start) / 60.0
    print(f"Wrote {args.out} ({len(payload)} bytes, sha256={digest}) in {total_min:.2f}m", flush=True)
    print(json.dumps(doc["meta"], indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
