# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unified SM89 Static Per-Row FP8 Linear Projection + Fused Stride-Aware KV Staging.

Provides Ignition / torch.compile / CUDA-Graph / CUDA_DISABLE_JIT=1 safe wrappers for:
  - RowFP8Weight (@weight_container, persistent_empty E4M3 values + FP32 row scales)
  - PreparedRowFP8Projection:
      * M <= 18 and N <= 8192 and K % 64 == 0: native SM89 W8A16 BF16-MMA Split-K cubin
        (zero activation quantization, exact BF16 activation range for DSpark |V| up to 215k)
      * Otherwise (M > 18 or lm_head N > 8192): fused Triton dynamic per-row FP8 quant +
        scalar torch._scaled_mm(1.0, 1.0, use_fast_accum=False) + fused Triton row/col scale.
        `use_fast_accum=False` is MANDATORY to avoid Ada 13-bit FP8 accumulator KL drift.
  - PreparedRowFP8Relu2MLP (fuses scale + ReLU^2 + dynamic FP8 quant between up & down when M > 18)
  - PreparedRowFP8SwiGLUMLP (DSpark 5L SwiGLU MLP)
  - stage_windows_kv_fused & stage_paged_tail_kv_fused (stride-aware for 1-plane kv_packed!)
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cuda.bindings.driver as cu
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

_W8A16_SOURCE = Path(__file__).with_name("w8a16_fp8_sm89.cu")
_W8A16_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_W8A16_MODULES: dict[int, tuple[object, dict[str, object]]] = {}

_W8A16_KERNELS = (
    "w8a16_bn16_m8_bf16", "w8a16_bn16_m16_bf16", "w8a16_bn16_m40_bf16",
    "w8a16_bn16_m8_fp32", "w8a16_bn16_m16_fp32", "w8a16_bn16_m40_fp32",
    "w8a16_bn32_m8_bf16", "w8a16_bn32_m16_bf16", "w8a16_bn32_m40_bf16",
    "w8a16_bn32_m8_fp32", "w8a16_bn32_m16_fp32", "w8a16_bn32_m40_fp32",
    "w8a16_fp8_splitk_reduce_bf16", "w8a16_fp8_splitk_reduce_fp32",
)


def is_row_fp8_dense_enabled() -> bool:
    return os.getenv("FLARE_ERGO_ROW_FP8", "1").strip().lower() in ("1", "true", "yes", "on")


def is_row_fp8_head_enabled() -> bool:
    raw = os.getenv("FLARE_ERGO_ROW_FP8_HEAD", "").strip().lower()
    if raw:
        return raw in ("1", "true", "yes", "on")
    return is_row_fp8_dense_enabled()


def is_row_fp8_dspark_enabled() -> bool:
    raw = os.getenv("FLARE_ERGO_ROW_FP8_DSPARK", "").strip().lower()
    if raw:
        return raw in ("1", "true", "yes", "on")
    return is_row_fp8_dense_enabled()


def is_fp8_markov_enabled() -> bool:
    raw = os.getenv("FLARE_ERGO_FP8_MARKOV", "").strip().lower()
    if raw:
        return raw in ("1", "true", "yes", "on")
    return is_row_fp8_dense_enabled()


def is_bf16_logits_enabled() -> bool:
    raw = os.getenv("FLARE_ERGO_BF16_LOGITS", "").strip().lower()
    if raw:
        return raw in ("1", "true", "yes", "on")
    return is_row_fp8_dense_enabled()


def is_fused_kv_stage_enabled() -> bool:
    return os.getenv("FLARE_ERGO_FUSED_KV_STAGE", "1").strip().lower() not in ("0", "false", "no", "off")


def _check_cu(res, label: str) -> None:
    st = res[0] if isinstance(res, tuple) else res
    if st != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label} failed with CUresult={st}")


def _find_nvcc() -> str:
    candidates = []
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidates.append(Path(cuda_home) / "bin" / "nvcc")
    which = shutil.which("nvcc")
    if which:
        candidates.append(Path(which))
    try:
        import importlib.util
        import sysconfig

        search_roots: list[Path] = []
        spec = importlib.util.find_spec("nvidia")
        if spec is not None and spec.submodule_search_locations:
            search_roots.extend(Path(p) for p in spec.submodule_search_locations)
        for key in ("platlib", "purelib"):
            p = sysconfig.get_paths().get(key)
            if p:
                search_roots.append(Path(p) / "nvidia")
        for root in search_roots:
            candidates.append(root / "cu13" / "bin" / "nvcc")
            candidates.append(root / "cuda_nvcc" / "bin" / "nvcc")
    except Exception:
        pass
    candidates.append(Path("/usr/local/cuda/bin/nvcc"))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise RuntimeError("nvcc not found")


def compile_w8a16_cubin(capability: tuple[int, int] = (8, 9)) -> bytes:
    cached = _W8A16_CUBIN_CACHE.get(capability)
    if cached is not None:
        return cached
    if not _W8A16_SOURCE.is_file():
        raise FileNotFoundError(f"missing W8A16 CUDA source: {_W8A16_SOURCE}")
    src_bytes = _W8A16_SOURCE.read_bytes()
    nvcc = _find_nvcc()
    ver = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout
    arch = f"sm_{capability[0]}{capability[1]}a" if capability >= (12, 0) else f"sm_{capability[0]}{capability[1]}"
    digest = hashlib.sha256(arch.encode() + b"\0" + ver.encode() + b"\0" + src_bytes).hexdigest()[:24]
    cache_root = Path(os.environ.get("B12X_SM89_CUBIN_CACHE", Path.home() / ".cache" / "b12x_sm89_cubins"))
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = cache_root / f"w8a16_fp8_{arch}_{digest}.cubin"
    if out_path.is_file():
        data = out_path.read_bytes()
        if data.startswith(b"\x7fELF"):
            _W8A16_CUBIN_CACHE[capability] = data
            return data
    tmp_path = cache_root / f".{out_path.name}.{os.getpid()}.tmp"
    try:
        subprocess.run(
            [
                nvcc, "-O3", "--use_fast_math", "-std=c++17", "--cubin",
                f"-arch={arch}", "-o", str(tmp_path), str(_W8A16_SOURCE),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        data = tmp_path.read_bytes()
        if not data.startswith(b"\x7fELF"):
            raise RuntimeError(f"nvcc did not produce ELF cubin for {_W8A16_SOURCE}")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    _W8A16_CUBIN_CACHE[capability] = data
    return data


def load_w8a16_fns(device: torch.device | int) -> dict[str, object]:
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    cached = _W8A16_MODULES.get(ordinal)
    if cached is not None:
        return cached[1]
    cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
    data = compile_w8a16_cubin(cap)
    with torch.cuda.device(ordinal):
        torch.empty(0, device=f"cuda:{ordinal}")
        res, mod = cu.cuModuleLoadData(data)
        _check_cu(res, "cuModuleLoadData(w8a16_fp8_sm89)")
        fns = {}
        for name in _W8A16_KERNELS:
            r2, fn = cu.cuModuleGetFunction(mod, name.encode("ascii"))
            _check_cu(r2, f"cuModuleGetFunction({name})")
            fns[name] = fn
        _W8A16_MODULES[ordinal] = (mod, fns)
        return fns


def _cu_launch(fn, grid: tuple[int, int, int], block: tuple[int, int, int], stream_ptr: int, c_args: list) -> None:
    arr = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
    _check_cu(
        cu.cuLaunchKernel(
            fn, int(grid[0]), int(grid[1]), int(grid[2]),
            int(block[0]), int(block[1]), int(block[2]),
            0, cu.CUstream(int(stream_ptr)), ctypes.addressof(arr), 0,
        ),
        "cuLaunchKernel(w8a16_fp8_sm89)",
    )


@weight_container(("values", "scale"))
@dataclass(frozen=True)
class RowFP8Weight:
    """Static per-row FP8 E4M3FN weight [N, K] + FP32 scale [N] (zero runtime weight quant)."""

    values: torch.Tensor
    scale: torch.Tensor

    @property
    def out_features(self) -> int:
        return int(self.values.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.values.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.values.shape[0]), int(self.values.shape[1]))

    @property
    def device(self) -> torch.device:
        return self.values.device

    @classmethod
    @torch.no_grad()
    def from_bf16(cls, w_bf16: torch.Tensor, *, rows_per_chunk: int = 4096) -> RowFP8Weight:
        if w_bf16.ndim != 2 or w_bf16.dtype != torch.bfloat16:
            raise ValueError(f"RowFP8Weight requires 2D BF16 weight, got {w_bf16.dtype} {tuple(w_bf16.shape)}")
        rows, cols = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        if rows % 16 or cols % 64:
            raise ValueError(f"RowFP8Weight requires [N%16==0, K%64==0], got ({rows}, {cols})")
        w = w_bf16.contiguous()
        values = persistent_empty((rows, cols), dtype=torch.float8_e4m3fn, device=w.device)
        scale = persistent_empty((rows,), dtype=torch.float32, device=w.device)
        for start in range(0, rows, rows_per_chunk):
            end = min(start + rows_per_chunk, rows)
            blk = w[start:end].float()
            sc = blk.abs().amax(dim=-1).clamp_min(1e-12) / 448.0
            values[start:end] = (blk / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            scale[start:end] = sc
        record_numeric_tensor(scale)
        return cls(values=values, scale=scale)


def maybe_row_fp8(w: torch.Tensor) -> RowFP8Weight | torch.Tensor:
    if (
        isinstance(w, torch.Tensor)
        and w.ndim == 2
        and w.dtype == torch.bfloat16
        and w.shape[0] % 16 == 0
        and w.shape[1] % 64 == 0
    ):
        return RowFP8Weight.from_bf16(w)
    return w


def select_w8a16_schedule(N: int, K: int) -> tuple[int, int]:
    if N <= 256 and K >= 4096:
        bn, sk = 16, 16
    elif N <= 1280 and K >= 4096:
        bn, sk = 32, 8
    elif N <= 4096 and K >= 4096:
        bn, sk = 16, 2
    else:
        bn, sk = (32, 1) if K >= 2048 else (16, 1)
    while sk > 1 and (K // 64) < sk * 4:
        sk //= 2
    return bn, sk


@torch.library.custom_op(
    "flare::ergo_row_fp8_w8a16",
    mutates_args=("out", "partial"),
)
def _ergo_row_fp8_w8a16_op(
    x: torch.Tensor,
    w_values: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    partial: torch.Tensor,
    bn: int,
    split_k: int,
) -> None:
    M, K = int(x.shape[0]), int(x.shape[1])
    N = int(w_values.shape[0])
    fns = load_w8a16_fns(x.device)
    m_tag = "m8" if M <= 8 else ("m16" if M <= 16 else "m40")
    d_tag = "fp32" if out.dtype == torch.float32 else "bf16"
    fn = fns[f"w8a16_bn{bn}_{m_tag}_{d_tag}"]
    sp = int(torch.cuda.current_stream(x.device).cuda_stream)
    args = [
        ctypes.c_uint64(x.data_ptr()),
        ctypes.c_uint64(w_values.data_ptr()),
        ctypes.c_uint64(w_scale.data_ptr()),
        ctypes.c_uint64(out.data_ptr()),
        ctypes.c_uint64(partial.data_ptr() if split_k > 1 else 0),
        ctypes.c_int32(M),
        ctypes.c_int32(N),
        ctypes.c_int32(K),
        ctypes.c_int32(split_k),
    ]
    _cu_launch(fn, ((N + bn - 1) // bn, split_k, 1), (128, 1, 1), sp, args)
    if split_k > 1:
        rfn = fns[f"w8a16_fp8_splitk_reduce_{d_tag}"]
        rargs = [
            ctypes.c_uint64(partial.data_ptr()),
            ctypes.c_uint64(w_scale.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_int32(M),
            ctypes.c_int32(N),
            ctypes.c_int32(split_k),
        ]
        _cu_launch(rfn, ((M * N + 255) // 256, 1, 1), (256, 1, 1), sp, rargs)


@_ergo_row_fp8_w8a16_op.register_fake
def _fake_ergo_row_fp8_w8a16_op(x, w_values, w_scale, out, partial, bn, split_k) -> None:
    return None


@triton.jit
def _dyn_row_fp8_quant_kernel(x_ptr, y_ptr, s_ptr, stride_x, stride_y, K: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_K)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + cols
        mask = offs < K
        v = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    scale = tl.maximum(amax / 448.0, 1e-12)
    inv_scale = 1.0 / scale
    tl.store(s_ptr + row, scale)
    for k0 in range(0, K, BLOCK_K):
        offs = k0 + cols
        mask = offs < K
        v = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(v * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(y_ptr + row * stride_y + offs, q, mask=mask)


@triton.jit
def _row_col_scale_inplace_kernel(z_ptr, sa_ptr, sb_ptr, M, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    sa = tl.load(sa_ptr + row).to(tl.float32)
    sb = tl.load(sb_ptr + cols, mask=mask, other=1.0).to(tl.float32)
    offs = row.to(tl.int64) * N + cols
    z = tl.load(z_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(z_ptr + offs, z * sa * sb, mask=mask)


@triton.jit
def _fused_scale_relu2_fp8quant_kernel(
    z_ptr, sa_ptr, sb_ptr, y_fp8_ptr, y_s_ptr, N: tl.constexpr, BLOCK_N: tl.constexpr
):
    row = tl.program_id(0)
    sa = tl.load(sa_ptr + row).to(tl.float32)
    cols = tl.arange(0, BLOCK_N)
    amax = 0.0
    for c0 in range(0, N, BLOCK_N):
        offs = c0 + cols
        m = offs < N
        z = tl.load(z_ptr + row.to(tl.int64) * N + offs, mask=m, other=0.0).to(tl.float32)
        sb = tl.load(sb_ptr + offs, mask=m, other=1.0).to(tl.float32)
        v = tl.maximum(z * sa * sb, 0.0)
        v = v * v
        amax = tl.maximum(amax, tl.max(v, axis=0))
    scale = tl.maximum(amax / 448.0, 1e-12)
    inv_s = 1.0 / scale
    tl.store(y_s_ptr + row, scale)
    for c0 in range(0, N, BLOCK_N):
        offs = c0 + cols
        m = offs < N
        z = tl.load(z_ptr + row.to(tl.int64) * N + offs, mask=m, other=0.0).to(tl.float32)
        sb = tl.load(sb_ptr + offs, mask=m, other=1.0).to(tl.float32)
        v = tl.maximum(z * sa * sb, 0.0)
        v = v * v
        q = tl.clamp(v * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(y_fp8_ptr + row.to(tl.int64) * N + offs, q, mask=m)


@torch.library.custom_op(
    "flare::ergo_row_fp8_quant",
    mutates_args=("x_fp8", "x_s"),
)
def _ergo_row_fp8_quant_op(x: torch.Tensor, x_fp8: torch.Tensor, x_s: torch.Tensor) -> None:
    M, K = int(x.shape[0]), int(x.shape[1])
    BLOCK_K = 1024 if K >= 1024 else (512 if K >= 512 else 128)
    _dyn_row_fp8_quant_kernel[(M,)](x, x_fp8, x_s, x.stride(0), x_fp8.stride(0), K=K, BLOCK_K=BLOCK_K, num_warps=4)


@_ergo_row_fp8_quant_op.register_fake
def _fake_ergo_row_fp8_quant_op(x, x_fp8, x_s) -> None:
    return None


@torch.library.custom_op(
    "flare::ergo_row_fp8_post_scale",
    mutates_args=("out",),
)
def _ergo_row_fp8_post_scale_op(out: torch.Tensor, x_s: torch.Tensor, w_scale: torch.Tensor) -> None:
    M, N = int(out.shape[0]), int(out.shape[1])
    BLOCK_N = 1024 if N >= 1024 else 256
    _row_col_scale_inplace_kernel[(M, triton.cdiv(N, BLOCK_N))](out, x_s, w_scale, M, N=N, BLOCK_N=BLOCK_N, num_warps=4)


@_ergo_row_fp8_post_scale_op.register_fake
def _fake_ergo_row_fp8_post_scale_op(out, x_s, w_scale) -> None:
    return None


@torch.library.custom_op(
    "flare::ergo_row_fp8_fused_relu2_quant",
    mutates_args=("y_fp8", "y_s"),
)
def _ergo_row_fp8_fused_relu2_quant_op(
    z: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, y_fp8: torch.Tensor, y_s: torch.Tensor
) -> None:
    M, N = int(z.shape[0]), int(z.shape[1])
    BLOCK_N = 1024 if N >= 1024 else (512 if N >= 512 else 128)
    _fused_scale_relu2_fp8quant_kernel[(M,)](z, sa, sb, y_fp8, y_s, N=N, BLOCK_N=BLOCK_N, num_warps=4)


@_ergo_row_fp8_fused_relu2_quant_op.register_fake
def _fake_ergo_row_fp8_fused_relu2_quant_op(z, sa, sb, y_fp8, y_s) -> None:
    return None


def _get_or_make_unit_scale(device: torch.device, unit_scale: torch.Tensor | None) -> torch.Tensor:
    if unit_scale is not None:
        return unit_scale
    s = persistent_empty((1,), torch.float32, device).fill_(1.0)
    record_numeric_tensor(s)
    return s


class PreparedRowFP8Projection:
    """Functional SM89 Row-FP8 projection (W8A16 cubin for small M, W8A8_fa0 scaled_mm otherwise)."""

    def __init__(
        self,
        source: torch.Tensor,
        weight: RowFP8Weight,
        output: torch.Tensor,
        *,
        unit_scale: torch.Tensor | None = None,
        session=None,
        name: str = "",
        w8a16_max_m: int = 18,
    ):
        del session, name
        self.weight = weight
        self.tokens = int(source.shape[0])
        self.in_features = int(weight.in_features)
        self.out_features = int(weight.out_features)
        self.out_dtype = output.dtype
        self.device = source.device
        self.use_w8a16 = (
            self.tokens <= w8a16_max_m
            and self.out_features <= 8192
            and self.in_features % 64 == 0
        )
        if self.use_w8a16:
            load_w8a16_fns(self.device)
            self.bn, self.split_k = select_w8a16_schedule(self.out_features, self.in_features)
            self.unit_scale = None
        else:
            self.bn, self.split_k = 0, 1
            self.unit_scale = _get_or_make_unit_scale(self.device, unit_scale)

    def functional(self, *, session=None):
        del session
        return self

    def __call__(self, source: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        x = source.contiguous()
        M, K = int(x.shape[0]), int(x.shape[1])
        N = self.out_features
        if out is None:
            out = torch.empty((M, N), dtype=self.out_dtype, device=x.device)
        if self.use_w8a16:
            partial = (
                torch.empty((self.split_k * M * N,), dtype=torch.float32, device=x.device)
                if self.split_k > 1
                else torch.empty((1,), dtype=torch.float32, device=x.device)
            )
            _ergo_row_fp8_w8a16_op(x, self.weight.values, self.weight.scale, out, partial, self.bn, self.split_k)
            return out
        x_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
        x_s = torch.empty((M,), dtype=torch.float32, device=x.device)
        _ergo_row_fp8_quant_op(x, x_fp8, x_s)
        # MANDATORY use_fast_accum=False (Ada 13-bit FP8 accum penalty proof)
        torch._scaled_mm(
            x_fp8,
            self.weight.values.t(),
            scale_a=self.unit_scale,
            scale_b=self.unit_scale,
            out_dtype=self.out_dtype,
            use_fast_accum=False,
            out=out,
        )
        _ergo_row_fp8_post_scale_op(out, x_s, self.weight.scale)
        return out


class PreparedRowFP8Relu2MLP:
    """SM89 Row-FP8 ungated ReLU^2 MLP with fused scale+ReLU^2+FP8-quant bridge for M > 18."""

    def __init__(
        self,
        source: torch.Tensor,
        up_weight: RowFP8Weight,
        down_weight: RowFP8Weight,
        projected: torch.Tensor,
        intermediate: torch.Tensor,
        output: torch.Tensor,
        *,
        unit_scale: torch.Tensor | None = None,
        session=None,
        name: str = "",
    ):
        del session, name
        self.up_weight = up_weight
        self.down_weight = down_weight
        self.tokens = int(source.shape[0])
        self.device = source.device
        self.fused_w8a8 = self.tokens > 18
        if not self.fused_w8a8:
            self.up_proj = PreparedRowFP8Projection(source, up_weight, projected, unit_scale=unit_scale)
            self.down_proj = PreparedRowFP8Projection(intermediate, down_weight, output, unit_scale=unit_scale)
            self.unit_scale = None
        else:
            self.up_proj = None
            self.down_proj = None
            self.unit_scale = _get_or_make_unit_scale(self.device, unit_scale)

    def functional(self, *, session=None):
        del session
        return self

    def __call__(self, source: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        if not self.fused_w8a8:
            val = self.up_proj(source)
            mid = torch.relu(val).square()
            return self.down_proj(mid, out=out)
        x = source.contiguous()
        M, K = int(x.shape[0]), int(x.shape[1])
        N_up = self.up_weight.out_features
        N_dn = self.down_weight.out_features
        x_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
        x_s = torch.empty((M,), dtype=torch.float32, device=x.device)
        _ergo_row_fp8_quant_op(x, x_fp8, x_s)
        z_up = torch.empty((M, N_up), dtype=torch.bfloat16, device=x.device)
        torch._scaled_mm(
            x_fp8,
            self.up_weight.values.t(),
            scale_a=self.unit_scale,
            scale_b=self.unit_scale,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
            out=z_up,
        )
        mid_fp8 = torch.empty((M, N_up), dtype=torch.float8_e4m3fn, device=x.device)
        mid_s = torch.empty((M,), dtype=torch.float32, device=x.device)
        _ergo_row_fp8_fused_relu2_quant_op(z_up, x_s, self.up_weight.scale, mid_fp8, mid_s)
        if out is None:
            out = torch.empty((M, N_dn), dtype=torch.bfloat16, device=x.device)
        torch._scaled_mm(
            mid_fp8,
            self.down_weight.values.t(),
            scale_a=self.unit_scale,
            scale_b=self.unit_scale,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
            out=out,
        )
        _ergo_row_fp8_post_scale_op(out, mid_s, self.down_weight.scale)
        return out


class PreparedRowFP8SwiGLUMLP:
    """SM89 Row-FP8 gated SwiGLU MLP for DSpark 5L."""

    def __init__(
        self,
        source: torch.Tensor,
        weights,
        gate_up: torch.Tensor,
        intermediate: torch.Tensor,
        output: torch.Tensor,
        *,
        unit_scale: torch.Tensor | None = None,
        session=None,
        name: str = "",
    ):
        self.up_proj = PreparedRowFP8Projection(
            source, weights.gate_up, gate_up, unit_scale=unit_scale, session=session, name=f"{name}.gate_up"
        )
        self.down_proj = PreparedRowFP8Projection(
            intermediate, weights.down, output, unit_scale=unit_scale, session=session, name=f"{name}.down"
        )

    def functional(self, *, session=None):
        del session
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        gu = self.up_proj(source)
        gate, up = gu.chunk(2, dim=-1)
        mid = (F.silu(gate.float()).to(gate.dtype) * up).contiguous()
        return self.down_proj(mid)


# ============================================================================
# Fused Stride-Aware Triton KV Staging (bit-exact w/ 1-plane kv_packed!)
# ============================================================================

@triton.jit
def _stage_windows_kv_fused_strided_kernel(
    k_hist_ptr, v_hist_ptr,
    k_cur_ptr, v_cur_ptr,
    k_out_ptr, v_out_ptr,
    starts_ptr, lengths_ptr, state_rows_ptr, qsl_ptr,
    kh_s0, kh_s1, kh_s2,
    vh_s0, vh_s1, vh_s2,
    kc_s0, kc_s1,
    vc_s0, vc_s1,
    N_CUR,
    CAP: tl.constexpr,
    WINDOW: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    req = tl.program_id(0)
    blk = tl.program_id(1)
    head = tl.program_id(2)
    offs = blk * BLOCK_T + tl.arange(0, BLOCK_T)
    m_off = offs < CAP
    start = tl.load(starts_ptr + req)
    length = tl.load(lengths_ptr + req)
    srow = tl.load(state_rows_ptr + req).to(tl.int64)
    qsl = tl.load(qsl_ptr + req)
    first = tl.maximum(start - WINDOW, 0)
    pos = first + offs
    valid = m_off & (length > 0) & (pos < start + length)
    is_hist = pos < start
    cols = tl.arange(0, D)[None, :]

    z_fp8 = tl.full((), 0.0, dtype=tl.float8e4nv)
    slot_t = (pos % WINDOW).to(tl.int64)
    kh_off = srow * kh_s0 + slot_t[:, None] * kh_s1 + head.to(tl.int64) * kh_s2 + cols
    vh_off = srow * vh_s0 + slot_t[:, None] * vh_s1 + head.to(tl.int64) * vh_s2 + cols
    hk = tl.load(k_hist_ptr + kh_off, mask=(valid & is_hist)[:, None], other=z_fp8)
    hv = tl.load(v_hist_ptr + vh_off, mask=(valid & is_hist)[:, None], other=z_fp8)

    c_idx = tl.minimum(tl.maximum(qsl + pos - start, 0), N_CUR - 1).to(tl.int64)
    kc_off = c_idx[:, None] * kc_s0 + head.to(tl.int64) * kc_s1 + cols
    vc_off = c_idx[:, None] * vc_s0 + head.to(tl.int64) * vc_s1 + cols
    ck_f = tl.load(k_cur_ptr + kc_off, mask=(valid & (~is_hist))[:, None], other=0.0).to(tl.float32)
    cv_f = tl.load(v_cur_ptr + vc_off, mask=(valid & (~is_hist))[:, None], other=0.0).to(tl.float32)
    ck = tl.clamp(ck_f, -448.0, 448.0).to(tl.float8e4nv)
    cv = tl.clamp(cv_f, -448.0, 448.0).to(tl.float8e4nv)

    ok = tl.where(valid[:, None], tl.where(is_hist[:, None], hk, ck), z_fp8)
    ov = tl.where(valid[:, None], tl.where(is_hist[:, None], hv, cv), z_fp8)

    o_row = (req.to(tl.int64) * CAP + offs.to(tl.int64))
    o_off = (o_row[:, None] * HKV + head.to(tl.int64)) * D + cols
    tl.store(k_out_ptr + o_off, ok, mask=m_off[:, None])
    tl.store(v_out_ptr + o_off, ov, mask=m_off[:, None])


@torch.library.custom_op(
    "flare::ergo_stage_windows_kv_fused",
    mutates_args=("k_out", "v_out"),
)
def _ergo_stage_windows_kv_fused_op(
    k_hist: torch.Tensor,
    v_hist: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    state_rows: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    B = int(starts.numel())
    cap = int(k_out.shape[0] * k_out.shape[1] // B)
    window = int(k_hist.shape[1])
    hkv = int(k_cur.shape[1])
    dim = int(k_cur.shape[2])
    BLOCK_T = 16
    _stage_windows_kv_fused_strided_kernel[(B, triton.cdiv(cap, BLOCK_T), hkv)](
        k_hist, v_hist, k_cur, v_cur, k_out, v_out,
        starts, lengths, state_rows, query_start_loc,
        int(k_hist.stride(0)), int(k_hist.stride(1)), int(k_hist.stride(2)),
        int(v_hist.stride(0)), int(v_hist.stride(1)), int(v_hist.stride(2)),
        int(k_cur.stride(0)), int(k_cur.stride(1)),
        int(v_cur.stride(0)), int(v_cur.stride(1)),
        int(k_cur.shape[0]),
        CAP=cap, WINDOW=window, HKV=hkv, D=dim, BLOCK_T=BLOCK_T, num_warps=4,
    )


@_ergo_stage_windows_kv_fused_op.register_fake
def _fake_ergo_stage_windows_kv_fused_op(
    k_hist, v_hist, k_cur, v_cur, k_out, v_out, starts, lengths, state_rows, query_start_loc
) -> None:
    return None


def stage_windows_kv_fused(k_hist, v_hist, k_cur, v_cur, k_out, v_out, metadata) -> None:
    _ergo_stage_windows_kv_fused_op(
        k_hist, v_hist, k_cur, v_cur, k_out, v_out,
        metadata.starts, metadata.lengths, metadata.state_rows, metadata.query_start_loc,
    )


@triton.jit
def _stage_paged_tail_kv_strided_kernel(
    k_hist_ptr, v_hist_ptr,
    k_cur_ptr, v_cur_ptr,
    k_out_ptr, v_out_ptr,
    starts_ptr, lengths_ptr, pt_ptr, qsl_ptr,
    kh_s0, kh_s1, kh_s2,
    vh_s0, vh_s1, vh_s2,
    kc_s0, kc_s1,
    vc_s0, vc_s1,
    N_CUR,
    PT_STRIDE: tl.constexpr,
    PT_COLS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    TAIL_CAP: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    req = tl.program_id(0)
    blk = tl.program_id(1)
    head = tl.program_id(2)
    offs = blk * BLOCK_T + tl.arange(0, BLOCK_T)
    m_off = offs < TAIL_CAP
    start = tl.load(starts_ptr + req)
    length = tl.load(lengths_ptr + req)
    qsl = tl.load(qsl_ptr + req)
    prefix = start % PAGE_TOKENS
    col_p = tl.minimum(start // PAGE_TOKENS, PT_COLS - 1)
    src_page = tl.maximum(tl.load(pt_ptr + req * PT_STRIDE + col_p), 0).to(tl.int64)
    valid = m_off & (length > 0) & (offs < prefix + length)
    is_prev = offs < prefix
    cols = tl.arange(0, D)[None, :]

    slot_t = (offs % PAGE_TOKENS).to(tl.int64)
    kh_off = src_page * kh_s0 + slot_t[:, None] * kh_s1 + head.to(tl.int64) * kh_s2 + cols
    vh_off = src_page * vh_s0 + slot_t[:, None] * vh_s1 + head.to(tl.int64) * vh_s2 + cols
    hk = tl.load(k_hist_ptr + kh_off, mask=(valid & is_prev)[:, None], other=0.0)
    hv = tl.load(v_hist_ptr + vh_off, mask=(valid & is_prev)[:, None], other=0.0)

    c_idx = tl.minimum(tl.maximum(qsl + offs - prefix, 0), N_CUR - 1).to(tl.int64)
    kc_off = c_idx[:, None] * kc_s0 + head.to(tl.int64) * kc_s1 + cols
    vc_off = c_idx[:, None] * vc_s0 + head.to(tl.int64) * vc_s1 + cols
    ck = tl.load(k_cur_ptr + kc_off, mask=(valid & (~is_prev))[:, None], other=0.0)
    cv = tl.load(v_cur_ptr + vc_off, mask=(valid & (~is_prev))[:, None], other=0.0)

    ok = tl.where(valid[:, None], tl.where(is_prev[:, None], hk, ck), 0.0)
    ov = tl.where(valid[:, None], tl.where(is_prev[:, None], hv, cv), 0.0)

    o_row = req.to(tl.int64) * TAIL_CAP + offs.to(tl.int64)
    o_off = (o_row[:, None] * HKV + head.to(tl.int64)) * D + cols
    tl.store(k_out_ptr + o_off, ok, mask=m_off[:, None])
    tl.store(v_out_ptr + o_off, ov, mask=m_off[:, None])


@torch.library.custom_op(
    "flare::ergo_stage_paged_tail_kv_fused",
    mutates_args=("k_out", "v_out"),
)
def _ergo_stage_paged_tail_kv_fused_op(
    k_hist: torch.Tensor,
    v_hist: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    tail_pages: int,
) -> None:
    B = int(starts.numel())
    page_tokens = int(k_hist.shape[1])
    tail_cap = int(tail_pages) * page_tokens
    hkv = int(k_cur.shape[1])
    dim = int(k_cur.shape[2])
    BLOCK_T = 16
    _stage_paged_tail_kv_strided_kernel[(B, triton.cdiv(tail_cap, BLOCK_T), hkv)](
        k_hist, v_hist, k_cur, v_cur, k_out, v_out,
        starts, lengths, page_table, query_start_loc,
        int(k_hist.stride(0)), int(k_hist.stride(1)), int(k_hist.stride(2)),
        int(v_hist.stride(0)), int(v_hist.stride(1)), int(v_hist.stride(2)),
        int(k_cur.stride(0)), int(k_cur.stride(1)),
        int(v_cur.stride(0)), int(v_cur.stride(1)),
        int(k_cur.shape[0]),
        PT_STRIDE=int(page_table.stride(0)),
        PT_COLS=int(page_table.shape[1]),
        PAGE_TOKENS=page_tokens,
        TAIL_CAP=tail_cap,
        HKV=hkv,
        D=dim,
        BLOCK_T=BLOCK_T,
        num_warps=4,
    )


@_ergo_stage_paged_tail_kv_fused_op.register_fake
def _fake_ergo_stage_paged_tail_kv_fused_op(
    k_hist, v_hist, k_cur, v_cur, k_out, v_out, starts, lengths, page_table, query_start_loc, tail_pages
) -> None:
    return None


def stage_paged_tail_kv_fused(
    k_hist: torch.Tensor,
    v_hist: torch.Tensor,
    k_cur: torch.Tensor,
    v_cur: torch.Tensor,
    metadata,
    tail_pages: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B = int(metadata.starts.numel())
    page_tokens = int(k_hist.shape[1])
    hkv = int(k_cur.shape[1])
    dim = int(k_cur.shape[2])
    k_out = torch.empty((B * tail_pages, page_tokens, hkv, dim), dtype=k_hist.dtype, device=k_cur.device)
    v_out = torch.empty((B * tail_pages, page_tokens, hkv, dim), dtype=v_hist.dtype, device=v_cur.device)
    _ergo_stage_paged_tail_kv_fused_op(
        k_hist, v_hist, k_cur, v_cur, k_out, v_out,
        metadata.starts, metadata.lengths, metadata.page_table, metadata.query_start_loc,
        int(tail_pages),
    )
    return k_out, v_out
