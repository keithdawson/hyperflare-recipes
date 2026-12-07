"""Native SM89 (Ada Lovelace) Amazon Ergo TFQ5 (3.0 bpw) Grouped MoE v2 + GPU LRU Cache.

Compiles ``ergo_tfq5_sm89_v2.cu`` into a cached ELF64 ``sm_89`` cubin via ``nvcc --cubin``,
loads it per CUDA device with ``cuModuleLoadData`` BEFORE CUDA graph capture (so
heliopause captures & strips the cubin natively for ``CUDA_DISABLE_JIT=1`` serving),
and launches via ``cuLaunchKernel`` on the active PyTorch CUDA stream.

v2 upgrades over Gate-1 v1:
  - Coarsened Up kernels (BR=4 for BM16, BR=2 for BM32) + 8-warp parallel nb==1 FWHT
    + single-br fallbacks when ``n_br_up % BR_PER_CTA != 0``.
  - Separable contiguous FWHT128 (coalesced ``uint2``/``float4`` I/O) + 32-bit TFQ5 decoder.
  - Fused ``ergo_tfq5_lru_resolve_and_group_bm{16,32}`` with SMEM parallel argmin victim
    scan + optional zero-overhead ``lru_stats[6]`` + 228-CTA L2-warm ``lru_gather``.
  - Shrunk Down ``sm_out[8*128]`` + parallel ``nb==1`` epilogue + 0-stack-frame unrolled MS.
  - Tuned Gate-1 v2 schedule: BM16/Up-BR4 through ``T <= 144`` (``T < 256``), BM32/Up-BR2
    for ``T >= 256``, with ``ksplit`` = 16/8/4/2/1 for ``T`` = 1/9/18/36..72/144.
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

_SOURCE = Path(__file__).with_name("ergo_tfq5_sm89_v2.cu")
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}

_LRU_GATHER_CTAS = 228  # 2 x 114 SMs on RTX 4090 D

_KERNELS = (
    "ergo_tfq5_lru_resolve_and_group_bm16",
    "ergo_tfq5_lru_resolve_and_group_bm32",
    "ergo_tfq5_lru_gather_kernel",
    "ergo_tfq5_stage_uncached_plan",
    "ergo_tfq5_route_group_bm16",
    "ergo_tfq5_route_group_bm32",
    "ergo_tfq5_up_bm16",
    "ergo_tfq5_up_bm16_sk",
    "ergo_tfq5_up_bm16_br4",
    "ergo_tfq5_up_bm16_br4_sk",
    "ergo_tfq5_up_bm32",
    "ergo_tfq5_up_bm32_br2",
    "ergo_tfq5_up_sk_epilogue",
    "ergo_tfq5_down_bm16_br2",
    "ergo_tfq5_down_bm16_br4",
    "ergo_tfq5_down_bm16_br8",
    "ergo_tfq5_down_bm32_br4",
    "ergo_tfq5_down_bm32_br8",
    "ergo_tfq5_down_bm16_stream",
    "ergo_tfq5_down_bm32_stream",
)


@dataclass(frozen=True)
class _FallbackScratchSpec:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device | str | int


def _check_cu(res, label: str) -> None:
    status = res[0] if isinstance(res, tuple) else res
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label} failed with CUresult={status}")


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
    raise RuntimeError("nvcc not found; required to compile ergo_tfq5_sm89_v2.cu")


def compile_ergo_tfq5_cubin(capability: tuple[int, int] = (8, 9)) -> bytes:
    cached = _CUBIN_CACHE.get(capability)
    if cached is not None:
        return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing Ergo TFQ5 SM89 v2 CUDA source: {_SOURCE}")
    src_bytes = _SOURCE.read_bytes()
    nvcc = _find_nvcc()
    ver = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout
    arch = f"sm_{capability[0]}{capability[1]}a" if capability >= (12, 0) else f"sm_{capability[0]}{capability[1]}"
    digest = hashlib.sha256(arch.encode() + b"\0" + ver.encode() + b"\0" + src_bytes).hexdigest()[:24]

    cache_root = Path(os.environ.get("B12X_SM89_CUBIN_CACHE", Path.home() / ".cache" / "b12x_sm89_cubins"))
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = cache_root / f"ergo_tfq5_v2_{arch}_{digest}.cubin"
    if out_path.is_file():
        data = out_path.read_bytes()
        if data.startswith(b"\x7fELF"):
            _CUBIN_CACHE[capability] = data
            return data

    tmp_path = cache_root / f".{out_path.name}.{os.getpid()}.tmp"
    try:
        subprocess.run(
            [
                nvcc,
                "-O3",
                "--use_fast_math",
                "-std=c++17",
                "--cubin",
                f"-arch={arch}",
                "-o",
                str(tmp_path),
                str(_SOURCE),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        data = tmp_path.read_bytes()
        if not data.startswith(b"\x7fELF"):
            raise RuntimeError("nvcc did not produce an ELF64 cubin")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    _CUBIN_CACHE[capability] = data
    return data


def load_ergo_tfq5_functions(device: torch.device | int) -> dict[str, object]:
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    entry = _MODULES.get(ordinal)
    if entry is not None:
        return entry[1]
    with torch.cuda.device(ordinal):
        torch.empty(0, device=f"cuda:{ordinal}")
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_ergo_tfq5_cubin(cap)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(ergo_tfq5_sm89_v2)")
        fns = {}
        for name in _KERNELS:
            r2, fn = cu.cuModuleGetFunction(mod, name.encode("ascii"))
            _check_cu(r2, f"cuModuleGetFunction({name})")
            fns[name] = fn
        _MODULES[ordinal] = (mod, fns)
        return fns


def _launch(fn, grid: tuple[int, int, int], block: tuple[int, int, int], stream_ptr: int, c_args: list) -> None:
    arr = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
    res = cu.cuLaunchKernel(
        fn,
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        int(block[2]),
        0,
        cu.CUstream(int(stream_ptr)),
        ctypes.addressof(arr),
        0,
    )
    _check_cu(res, "cuLaunchKernel(ergo_tfq5_sm89_v2)")


def _fit_ksplit(target: int, n_bc_up: int) -> int:
    ks = min(target, n_bc_up)
    while ks > 1 and (n_bc_up % ks != 0):
        ks //= 2
    return max(1, ks)


def select_tfq5_schedule(max_tokens: int, hidden: int, local_inter: int) -> tuple[int, int, int, int]:
    """Return ``(bm, up_br_per_cta, ksplit, down_br_per_cta)`` tuned for SM89 v2.

    Schedule (Ergo TP8 ``H=8192, I_local=512``):
      - ``T <= 1``       : BM16, Up-BR4, sk16, Down-BR2
      - ``2 <= T <= 9``  : BM16, Up-BR4, sk8,  Down-BR4
      - ``10 <= T <= 18``: BM16, Up-BR4, sk4,  Down-BR4
      - ``19 <= T <= 72``: BM16, Up-BR4, sk2,  Down-BR4
      - ``73 <= T < 256``: BM16, Up-BR4, sk1,  Down-BR4 (covers ``T=144``)
      - ``T >= 256``     : BM32, Up-BR2, sk1,  Down-BR8 (covers ``T=256, 512, 2048``)
    Automatically falls back to ``up_br=1`` if ``(local_inter // 128) % up_br != 0``,
    and to streaming Down (``down_br=0``) when ``local_inter > 512``.
    """
    n_br_up = local_inter // 128
    n_bc_up = hidden // 128
    n_br_dn = hidden // 128
    n_bc_dn = local_inter // 128

    if max_tokens < 192:
        bm = 16
        if max_tokens <= 1:
            # 64-reg 4-CTA/SM up_bm16_sk beats 127-reg up_bm16_br4_sk by +9.4% at T=1
            up_br = 1
            target_sk = 8
            down_br = 2 if (n_bc_dn <= 4 and n_br_dn % 2 == 0) else 0
        elif max_tokens <= 9:
            up_br = 4 if (n_br_up >= 4 and n_br_up % 4 == 0) else 1
            target_sk = 8 if up_br == 4 else 2
            down_br = 4 if (n_bc_dn <= 4 and n_br_dn % 4 == 0) else 0
        elif max_tokens <= 18:
            up_br = 4 if (n_br_up >= 4 and n_br_up % 4 == 0) else 1
            target_sk = 4 if up_br == 4 else 1
            down_br = 4 if (n_bc_dn <= 4 and n_br_dn % 4 == 0) else 0
        elif max_tokens <= 72:
            up_br = 4 if (n_br_up >= 4 and n_br_up % 4 == 0) else 1
            target_sk = 2 if up_br == 4 else 1
            down_br = 4 if (n_bc_dn <= 4 and n_br_dn % 4 == 0) else 0
        else:
            # T=73..191 (e.g. T=144): 64-reg up_bm16 beats 124-reg up_bm16_br4 by +6%+
            up_br = 1
            target_sk = 1
            down_br = 4 if (n_bc_dn <= 4 and n_br_dn % 4 == 0) else 0
        ksplit = _fit_ksplit(target_sk, n_bc_up)
    else:
        bm = 32
        # T=192..640 (e.g. T=512): 64-reg 0-stack up_bm32; T>=641 (e.g. T=2048): up_bm32_br2 (+9.9%)
        up_br = 2 if (max_tokens > 640 and n_br_up >= 2 and n_br_up % 2 == 0) else 1
        ksplit = 1
        if n_bc_dn <= 4 and n_br_dn % 8 == 0:
            down_br = 8
        elif n_bc_dn <= 4 and n_br_dn % 4 == 0:
            down_br = 4
        else:
            down_br = 0
    return bm, up_br, ksplit, down_br


def launch_ergo_tfq5_moe_phases(
    *,
    fns: dict[str, object],
    stream_ptr: int,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    vram_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor | None,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    slot_to_expert: torch.Tensor | None,
    slot_stamp: torch.Tensor | None,
    lru_clock: torch.Tensor | None,
    active_slots: torch.Tensor | None,
    lru_stats: torch.Tensor | None,
    raw_routes: torch.Tensor,
    scratch: list[torch.Tensor],
    num_experts: int,
    max_slots: int,
    hidden: int,
    local_inter: int,
    allow_evict: int,
    bm: int,
    up_br: int,
    ksplit: int,
    down_br: int,
    run_group_and_up: bool = True,
    run_down: bool = True,
) -> None:
    """Low-level SM89 v2 launcher with explicit schedule parameters & Up/Down phase control."""
    max_tokens = int(hidden_states.shape[0])
    top_k = int(topk_ids.shape[1])
    routes = max_tokens * top_k
    n_br_up = local_inter // 128
    n_br_dn = hidden // 128
    grid_tasks = min(num_experts + routes // bm, routes)

    (
        sorted_tok,
        sorted_ridx,
        tasks,
        num_tasks,
        act_rot,
        act_sc,
        sk_partials,
        miss_e,
        miss_s,
        num_miss,
    ) = scratch

    vt_ptr = int(valid_tokens.data_ptr()) if valid_tokens is not None else 0
    e2s_ptr = int(expert_to_slot.data_ptr()) if expert_to_slot is not None else 0
    as_ptr = int(active_slots.data_ptr()) if active_slots is not None else 0
    stats_ptr = int(lru_stats.data_ptr()) if lru_stats is not None else 0
    vram_ptr = int(vram_w_packed.data_ptr())
    host_ptr = int(host_w_packed.data_ptr()) if host_w_packed is not None else 0

    if run_group_and_up:
        # 1. Fused LRU Resolve + Route Grouping (+ 228-CTA L2-warm Gather) OR standalone Route Grouping
        #    When slot_to_expert is None (all-VRAM OR pre-staged prefill chunk with staged_w/staged_e2s),
        #    skip LRU resolve/gather and run standalone route_group directly!
        if host_ptr != 0 and expert_to_slot is not None and slot_to_expert is not None:
            u4_per_expert = int(vram_w_packed.shape[1]) // 4
            fused_fn = (
                fns["ergo_tfq5_lru_resolve_and_group_bm16"]
                if bm == 16
                else fns["ergo_tfq5_lru_resolve_and_group_bm32"]
            )
            _launch(
                fused_fn,
                (1, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(topk_ids.data_ptr()),
                    ctypes.c_uint64(vt_ptr),
                    ctypes.c_uint64(e2s_ptr),
                    ctypes.c_uint64(slot_to_expert.data_ptr()),
                    ctypes.c_uint64(slot_stamp.data_ptr()),
                    ctypes.c_uint64(lru_clock.data_ptr()),
                    ctypes.c_uint64(as_ptr),
                    ctypes.c_uint64(miss_e.data_ptr()),
                    ctypes.c_uint64(miss_s.data_ptr()),
                    ctypes.c_uint64(num_miss.data_ptr()),
                    ctypes.c_uint64(sorted_tok.data_ptr()),
                    ctypes.c_uint64(sorted_ridx.data_ptr()),
                    ctypes.c_uint64(tasks.data_ptr()),
                    ctypes.c_uint64(num_tasks.data_ptr()),
                    ctypes.c_uint64(stats_ptr),
                    ctypes.c_uint32(max_tokens),
                    ctypes.c_uint32(top_k),
                    ctypes.c_uint32(num_experts),
                    ctypes.c_uint32(max_slots),
                    ctypes.c_uint32(allow_evict),
                ],
            )
            _launch(
                fns["ergo_tfq5_lru_gather_kernel"],
                (_LRU_GATHER_CTAS, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(host_ptr),
                    ctypes.c_uint64(vram_ptr),
                    ctypes.c_uint64(miss_e.data_ptr()),
                    ctypes.c_uint64(miss_s.data_ptr()),
                    ctypes.c_uint64(num_miss.data_ptr()),
                    ctypes.c_uint64(u4_per_expert),
                ],
            )
        else:
            grp_fn = fns["ergo_tfq5_route_group_bm16"] if bm == 16 else fns["ergo_tfq5_route_group_bm32"]
            _launch(
                grp_fn,
                (1, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(topk_ids.data_ptr()),
                    ctypes.c_uint64(vt_ptr),
                    ctypes.c_uint64(e2s_ptr),
                    ctypes.c_uint64(as_ptr),
                    ctypes.c_uint32(max_tokens),
                    ctypes.c_uint32(top_k),
                    ctypes.c_uint32(num_experts),
                    ctypes.c_uint32(max_slots),
                    ctypes.c_uint64(sorted_tok.data_ptr()),
                    ctypes.c_uint64(sorted_ridx.data_ptr()),
                    ctypes.c_uint64(tasks.data_ptr()),
                    ctypes.c_uint64(num_tasks.data_ptr()),
                ],
            )

        # 2. Coarsened Grouped Up + Contiguous FWHT + FP32 ReLU^2 + Down-FWHT (+ Dynamic Per-Block Scale)
        if bm == 16 and ksplit > 1:
            if up_br == 4 and (n_br_up % 4 == 0):
                up_sk_fn, gx_up = fns["ergo_tfq5_up_bm16_br4_sk"], n_br_up // 4
            else:
                up_sk_fn, gx_up = fns["ergo_tfq5_up_bm16_sk"], n_br_up
            _launch(
                up_sk_fn,
                (gx_up, ksplit, grid_tasks),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(vram_ptr),
                    ctypes.c_uint64(host_ptr),
                    ctypes.c_uint64(sc_up.data_ptr()),
                    ctypes.c_uint64(su_up.data_ptr()),
                    ctypes.c_uint64(sv_up.data_ptr()),
                    ctypes.c_uint64(su_dn.data_ptr()),
                    ctypes.c_uint64(lut_fp16.data_ptr()),
                    ctypes.c_uint64(hidden_states.data_ptr()),
                    ctypes.c_uint64(sorted_tok.data_ptr()),
                    ctypes.c_uint64(tasks.data_ptr()),
                    ctypes.c_uint64(num_tasks.data_ptr()),
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(0),
                    ctypes.c_uint64(sk_partials.data_ptr()),
                    ctypes.c_uint32(hidden),
                    ctypes.c_uint32(local_inter),
                    ctypes.c_uint32(routes),
                    ctypes.c_uint32(ksplit),
                ],
            )
            ep_threads = 32 if max_tokens <= 1 else 128
            _launch(
                fns["ergo_tfq5_up_sk_epilogue"],
                (n_br_up, grid_tasks, 1),
                (ep_threads, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(sk_partials.data_ptr()),
                    ctypes.c_uint64(sv_up.data_ptr()),
                    ctypes.c_uint64(su_dn.data_ptr()),
                    ctypes.c_uint64(tasks.data_ptr()),
                    ctypes.c_uint64(num_tasks.data_ptr()),
                    ctypes.c_uint64(act_rot.data_ptr()),
                    ctypes.c_uint64(act_sc.data_ptr()),
                    ctypes.c_uint32(local_inter),
                    ctypes.c_uint32(routes),
                    ctypes.c_uint32(ksplit),
                ],
            )
        else:
            if bm == 16:
                if up_br == 4 and (n_br_up % 4 == 0):
                    up_fn, gx_up = fns["ergo_tfq5_up_bm16_br4"], n_br_up // 4
                else:
                    up_fn, gx_up = fns["ergo_tfq5_up_bm16"], n_br_up
            else:
                if up_br == 2 and (n_br_up % 2 == 0):
                    up_fn, gx_up = fns["ergo_tfq5_up_bm32_br2"], n_br_up // 2
                else:
                    up_fn, gx_up = fns["ergo_tfq5_up_bm32"], n_br_up
            _launch(
                up_fn,
                (gx_up, grid_tasks, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(vram_ptr),
                    ctypes.c_uint64(host_ptr),
                    ctypes.c_uint64(sc_up.data_ptr()),
                    ctypes.c_uint64(su_up.data_ptr()),
                    ctypes.c_uint64(sv_up.data_ptr()),
                    ctypes.c_uint64(su_dn.data_ptr()),
                    ctypes.c_uint64(lut_fp16.data_ptr()),
                    ctypes.c_uint64(hidden_states.data_ptr()),
                    ctypes.c_uint64(sorted_tok.data_ptr()),
                    ctypes.c_uint64(tasks.data_ptr()),
                    ctypes.c_uint64(num_tasks.data_ptr()),
                    ctypes.c_uint64(act_rot.data_ptr()),
                    ctypes.c_uint64(act_sc.data_ptr()),
                    ctypes.c_uint64(0),
                    ctypes.c_uint32(hidden),
                    ctypes.c_uint32(local_inter),
                    ctypes.c_uint32(routes),
                    ctypes.c_uint32(1),
                ],
            )

    if run_down:
        # 3. Grouped Down -> raw_routes[T, top_k, H] BF16
        if bm == 16:
            if down_br == 2 and (n_br_dn % 2 == 0):
                dn_fn, gx = fns["ergo_tfq5_down_bm16_br2"], n_br_dn // 2
            elif down_br == 4 and (n_br_dn % 4 == 0):
                dn_fn, gx = fns["ergo_tfq5_down_bm16_br4"], n_br_dn // 4
            elif down_br == 8 and (n_br_dn % 8 == 0):
                dn_fn, gx = fns["ergo_tfq5_down_bm16_br8"], n_br_dn // 8
            else:
                dn_fn, gx = fns["ergo_tfq5_down_bm16_stream"], n_br_dn
        else:
            if down_br == 4 and (n_br_dn % 4 == 0):
                dn_fn, gx = fns["ergo_tfq5_down_bm32_br4"], n_br_dn // 4
            elif down_br == 8 and (n_br_dn % 8 == 0):
                dn_fn, gx = fns["ergo_tfq5_down_bm32_br8"], n_br_dn // 8
            else:
                dn_fn, gx = fns["ergo_tfq5_down_bm32_stream"], n_br_dn

        _launch(
            dn_fn,
            (gx, grid_tasks, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(vram_ptr),
                ctypes.c_uint64(host_ptr),
                ctypes.c_uint64(sc_dn.data_ptr()),
                ctypes.c_uint64(sv_dn.data_ptr()),
                ctypes.c_uint64(lut_fp16.data_ptr()),
                ctypes.c_uint64(act_rot.data_ptr()),
                ctypes.c_uint64(act_sc.data_ptr()),
                ctypes.c_uint64(sorted_ridx.data_ptr()),
                ctypes.c_uint64(tasks.data_ptr()),
                ctypes.c_uint64(num_tasks.data_ptr()),
                ctypes.c_uint64(raw_routes.data_ptr()),
                ctypes.c_uint32(hidden),
                ctypes.c_uint32(local_inter),
            ],
        )


@torch.library.custom_op(
    "flare::ergo_tfq5_moe_v2",
    mutates_args=(
        "raw_routes",
        "vram_w_packed",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "lru_clock",
        "lru_stats",
        "scratch",
    ),
)
def _ergo_tfq5_moe_v2_op(
    hidden_states: torch.Tensor,            # [T, H] bf16
    topk_ids: torch.Tensor,                 # [T, top_k] int32
    valid_tokens: torch.Tensor | None,      # [1] int32 or None
    vram_w_packed: torch.Tensor,            # [max_slots, slab_words] uint32/int32
    host_w_packed: torch.Tensor | None,     # [E, slab_words] MappedHost device_view (None if all-VRAM)
    sc_up: torch.Tensor,                    # [E, I_local/128, H/128] fp16
    sc_dn: torch.Tensor,                    # [E, H/128, I_local/128] fp16
    su_up: torch.Tensor,                    # [E, H] fp16
    sv_up: torch.Tensor,                    # [E, I_local] fp16
    su_dn: torch.Tensor,                    # [E, I_local] fp16
    sv_dn: torch.Tensor,                    # [E, H] fp16
    lut_fp16: torch.Tensor,                 # [2048] uint16/int16
    expert_to_slot: torch.Tensor | None,    # [E] int32 (None if all-VRAM)
    slot_to_expert: torch.Tensor | None,    # [max_slots] int32
    slot_stamp: torch.Tensor | None,        # [max_slots] int64
    lru_clock: torch.Tensor | None,         # [1] int64
    active_slots: torch.Tensor | None,      # [1] int32 (Elastic VMM live slot count)
    lru_stats: torch.Tensor | None,         # [6] int64/uint64 or None
    raw_routes: torch.Tensor,               # [T, top_k, H] bf16
    scratch: list[torch.Tensor],            # [sorted_tok, sorted_ridx, tasks, num_tasks, act_rot, act_sc, sk_partials, miss_e, miss_s, num_miss]
    num_experts: int,
    max_slots: int,
    hidden: int,
    local_inter: int,
    allow_evict: int,
) -> None:
    device = hidden_states.device
    fns = load_ergo_tfq5_functions(device)
    max_tokens = int(hidden_states.shape[0])
    bm, up_br, ksplit, down_br = select_tfq5_schedule(max_tokens, hidden, local_inter)
    with torch.cuda.device(device):
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        launch_ergo_tfq5_moe_phases(
            fns=fns,
            stream_ptr=stream_ptr,
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            valid_tokens=valid_tokens,
            vram_w_packed=vram_w_packed,
            host_w_packed=host_w_packed,
            sc_up=sc_up,
            sc_dn=sc_dn,
            su_up=su_up,
            sv_up=sv_up,
            su_dn=su_dn,
            sv_dn=sv_dn,
            lut_fp16=lut_fp16,
            expert_to_slot=expert_to_slot,
            slot_to_expert=slot_to_expert,
            slot_stamp=slot_stamp,
            lru_clock=lru_clock,
            active_slots=active_slots,
            lru_stats=lru_stats,
            raw_routes=raw_routes,
            scratch=scratch,
            num_experts=num_experts,
            max_slots=max_slots,
            hidden=hidden,
            local_inter=local_inter,
            allow_evict=allow_evict,
            bm=bm,
            up_br=up_br,
            ksplit=ksplit,
            down_br=down_br,
        )


@_ergo_tfq5_moe_v2_op.register_fake
def _fake_ergo_tfq5_moe_v2_op(
    hidden_states, topk_ids, valid_tokens, vram_w_packed, host_w_packed,
    sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn, lut_fp16,
    expert_to_slot, slot_to_expert, slot_stamp, lru_clock, active_slots, lru_stats,
    raw_routes, scratch, num_experts, max_slots, hidden, local_inter, allow_evict,
):
    pass


@torch.library.custom_op(
    "flare::ergo_tfq5_stage_uncached_v2",
    mutates_args=(
        "vram_w_packed",
        "stage_w_packed",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "lru_clock",
        "stage_e2s_out",
        "plan_scratch",
    ),
)
def _ergo_tfq5_stage_uncached_v2_op(
    vram_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor,
    stage_w_packed: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    lru_clock: torch.Tensor,
    active_slots: torch.Tensor | None,
    stage_e2s_out: torch.Tensor,
    plan_scratch: list[torch.Tensor],
    num_experts: int,
    max_slots: int,
    stage_cap: int,
) -> None:
    device = vram_w_packed.device
    fns = load_ergo_tfq5_functions(device)
    fill_e, fill_s, num_fill, stage_e, stage_s, num_stage = plan_scratch
    as_ptr = int(active_slots.data_ptr()) if active_slots is not None else 0
    u4_per_expert = int(vram_w_packed.shape[1]) // 4
    with torch.cuda.device(device):
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        _launch(
            fns["ergo_tfq5_stage_uncached_plan"],
            (1, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(expert_to_slot.data_ptr()),
                ctypes.c_uint64(slot_to_expert.data_ptr()),
                ctypes.c_uint64(slot_stamp.data_ptr()),
                ctypes.c_uint64(lru_clock.data_ptr()),
                ctypes.c_uint64(as_ptr),
                ctypes.c_uint64(fill_e.data_ptr()),
                ctypes.c_uint64(fill_s.data_ptr()),
                ctypes.c_uint64(num_fill.data_ptr()),
                ctypes.c_uint64(stage_e.data_ptr()),
                ctypes.c_uint64(stage_s.data_ptr()),
                ctypes.c_uint64(num_stage.data_ptr()),
                ctypes.c_uint64(stage_e2s_out.data_ptr()),
                ctypes.c_uint32(num_experts),
                ctypes.c_uint32(max_slots),
                ctypes.c_uint32(stage_cap),
            ],
        )
        # 1) Cold-boot free-slot fill (instant exit once warm)
        _launch(
            fns["ergo_tfq5_lru_gather_kernel"],
            (_LRU_GATHER_CTAS, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(host_w_packed.data_ptr()),
                ctypes.c_uint64(vram_w_packed.data_ptr()),
                ctypes.c_uint64(fill_e.data_ptr()),
                ctypes.c_uint64(fill_s.data_ptr()),
                ctypes.c_uint64(num_fill.data_ptr()),
                ctypes.c_uint64(u4_per_expert),
            ],
        )
        # 2) Stage remaining uncached experts ONCE into transient GDDR6X stage_w_packed
        _launch(
            fns["ergo_tfq5_lru_gather_kernel"],
            (_LRU_GATHER_CTAS, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(host_w_packed.data_ptr()),
                ctypes.c_uint64(stage_w_packed.data_ptr()),
                ctypes.c_uint64(stage_e.data_ptr()),
                ctypes.c_uint64(stage_s.data_ptr()),
                ctypes.c_uint64(num_stage.data_ptr()),
                ctypes.c_uint64(u4_per_expert),
            ],
        )


@_ergo_tfq5_stage_uncached_v2_op.register_fake
def _fake_ergo_tfq5_stage_uncached_v2_op(
    vram_w_packed, host_w_packed, stage_w_packed, expert_to_slot, slot_to_expert,
    slot_stamp, lru_clock, active_slots, stage_e2s_out, plan_scratch,
    num_experts, max_slots, stage_cap,
):
    pass


def tfq5_moe_scratch_specs(
    max_tokens: int,
    top_k: int,
    num_experts: int,
    hidden: int,
    local_inter: int,
    device,
    *,
    ksplit_override: int | None = None,
    bm_override: int | None = None,
):
    try:
        from b12x._lib.scratch import ScratchBufferSpec as SpecCls
    except ImportError:
        SpecCls = _FallbackScratchSpec

    bm, _, ksplit, _ = select_tfq5_schedule(max_tokens, hidden, local_inter)
    if bm_override is not None:
        bm = int(bm_override)
    if ksplit_override is not None:
        ksplit = int(ksplit_override)
    routes = max_tokens * top_k
    max_tasks = min(num_experts + routes // bm, routes)
    n_br_up = local_inter // 128
    return (
        SpecCls(name="ergo_tfq5.sorted_tok", shape=(routes,), dtype=torch.int32, device=device),
        SpecCls(name="ergo_tfq5.sorted_ridx", shape=(routes,), dtype=torch.int32, device=device),
        SpecCls(name="ergo_tfq5.tasks", shape=(max_tasks * 4,), dtype=torch.int32, device=device),
        SpecCls(name="ergo_tfq5.num_tasks", shape=(1,), dtype=torch.int32, device=device),
        SpecCls(name="ergo_tfq5.act_rot", shape=(routes, local_inter), dtype=torch.float16, device=device),
        SpecCls(name="ergo_tfq5.act_sc", shape=(routes, n_br_up), dtype=torch.float32, device=device),
        SpecCls(
            name="ergo_tfq5.sk_partials",
            shape=(ksplit, routes, local_inter) if ksplit > 1 else (1,),
            dtype=torch.float32,
            device=device,
        ),
        SpecCls(name="ergo_tfq5.miss_e", shape=(num_experts,), dtype=torch.int32, device=device),
        SpecCls(name="ergo_tfq5.miss_s", shape=(num_experts,), dtype=torch.int32, device=device),
        SpecCls(name="ergo_tfq5.num_miss", shape=(1,), dtype=torch.int32, device=device),
    )


def allocate_tfq5_moe_scratch(
    max_tokens: int,
    top_k: int,
    num_experts: int,
    hidden: int,
    local_inter: int,
    device,
    *,
    ksplit_override: int | None = None,
    bm_override: int | None = None,
):
    specs = tfq5_moe_scratch_specs(
        max_tokens,
        top_k,
        num_experts,
        hidden,
        local_inter,
        device,
        ksplit_override=ksplit_override,
        bm_override=bm_override,
    )
    return [torch.empty(s.shape, dtype=s.dtype, device=s.device) for s in specs]


def run_ergo_tfq5_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    vram_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor | None,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    raw_routes: torch.Tensor,
    scratch: list[torch.Tensor],
    *,
    num_experts: int,
    max_slots: int,
    hidden: int,
    local_inter: int,
    expert_to_slot: torch.Tensor | None = None,
    slot_to_expert: torch.Tensor | None = None,
    slot_stamp: torch.Tensor | None = None,
    lru_clock: torch.Tensor | None = None,
    active_slots: torch.Tensor | None = None,
    lru_stats: torch.Tensor | None = None,
    allow_evict: int = 1,
) -> torch.Tensor:
    _ergo_tfq5_moe_v2_op(
        hidden_states,
        topk_ids,
        valid_tokens,
        vram_w_packed,
        host_w_packed,
        sc_up,
        sc_dn,
        su_up,
        sv_up,
        su_dn,
        sv_dn,
        lut_fp16,
        expert_to_slot,
        slot_to_expert,
        slot_stamp,
        lru_clock,
        active_slots,
        lru_stats,
        raw_routes,
        scratch,
        int(num_experts),
        int(max_slots),
        int(hidden),
        int(local_inter),
        int(allow_evict),
    )
    return raw_routes


class PreparedTfq5RoutedExperts:
    """Drop-in Flare prepared routed-experts module for SM89 TFQ5 v2 (3.0 bpw) + GPU LRU."""

    def __init__(
        self,
        source: torch.Tensor,
        experts,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session=None,
        name: str = "",
        workspace=None,
        allow_evict: int = 1,
        lru_stats: torch.Tensor | None = None,
    ):
        del session, name, workspace, weights
        device = source.device
        # Load the ELF64 SM89 v2 cubin eagerly BEFORE any CUDA graph capture or torch.compile.
        load_ergo_tfq5_functions(device)
        self.experts = experts
        self.device = device
        self.max_tokens = int(source.shape[0])
        self.top_k = int(ids.shape[1])
        self.output = output
        self.output_layout = (tuple(output.shape), output.stride(), output.dtype)
        self.scratch_specs = tfq5_moe_scratch_specs(
            self.max_tokens,
            self.top_k,
            experts.num_experts,
            experts.hidden,
            experts.local_inter,
            device,
        )
        no_evict_min = int(os.environ.get("FLARE_ERGO_TFQ5_NO_EVICT_MIN_TOKENS", "72") or "72")
        if self.max_tokens >= no_evict_min and no_evict_min > 0:
            # High-batch / prefill policy: allow_evict=2 (fill-free-only on cold boot,
            # zero Bélády thrash of hot decode experts once cache is warm).
            raw_pe = os.environ.get("FLARE_ERGO_TFQ5_PREFILL_EVICT", "2").strip()
            self.allow_evict = int(raw_pe) if raw_pe else 2
        else:
            self.allow_evict = int(allow_evict)
        self.lru_stats = lru_stats
        self.plan = None

    def functional(self, *, session=None):
        del session
        self.output = None
        return self

    def stage_uncached_for_prefill(self) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        """Stage all uncached Host experts ONCE into a transient GDDR6X buffer for chunked prefill.

        Returns ``(stage_w_packed, stage_e2s)`` (reused across all 512-token chunks in one layer,
        then released to the graph pool before the next layer), or ``(None, None)`` when all
        experts are already resident in VRAM or staging is disabled via
        ``FLARE_ERGO_TFQ5_PREFILL_STAGE=0``.
        """
        if os.environ.get("FLARE_ERGO_TFQ5_PREFILL_STAGE", "1").strip() == "0":
            return None, None
        ex = self.experts
        if ex.host_w_packed is None or ex.expert_to_slot is None:
            return None, None
        stage_cap = int(ex.num_experts) - int(ex.max_slots)
        if stage_cap <= 0:
            return None, None
        slab_words = int(ex.vram_w_packed.shape[1])
        stage_w = torch.empty(
            (stage_cap, slab_words), dtype=ex.vram_w_packed.dtype, device=self.device
        )
        stage_e2s = torch.empty((ex.num_experts,), dtype=torch.int32, device=self.device)
        plan_scratch = [
            torch.empty((ex.num_experts,), dtype=torch.int32, device=self.device),
            torch.empty((ex.num_experts,), dtype=torch.int32, device=self.device),
            torch.empty((1,), dtype=torch.int32, device=self.device),
            torch.empty((ex.num_experts,), dtype=torch.int32, device=self.device),
            torch.empty((ex.num_experts,), dtype=torch.int32, device=self.device),
            torch.empty((1,), dtype=torch.int32, device=self.device),
        ]
        _ergo_tfq5_stage_uncached_v2_op(
            ex.vram_w_packed,
            ex.host_w_packed,
            stage_w,
            ex.expert_to_slot,
            ex.slot_to_expert,
            ex.slot_stamp,
            ex.lru_clock,
            ex.active_slots,
            stage_e2s,
            plan_scratch,
            int(ex.num_experts),
            int(ex.max_slots),
            int(stage_cap),
        )
        return stage_w, stage_e2s

    def __call__(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor | None = None,
        valid_tokens: torch.Tensor | None = None,
        *,
        staged_w: torch.Tensor | None = None,
        staged_e2s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del weights
        shape, stride, dtype = self.output_layout
        out = (
            torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
            if self.output is None
            else self.output
        )
        scratch = [torch.empty(s.shape, dtype=s.dtype, device=self.device) for s in self.scratch_specs]
        ex = self.experts
        stats = self.lru_stats if self.lru_stats is not None else getattr(ex, "lru_stats", None)
        if staged_w is not None and staged_e2s is not None:
            # Pre-staged prefill chunk: route_group + Up/Down read 100% from GDDR6X VRAM!
            return run_ergo_tfq5_moe(
                hidden,
                ids,
                valid_tokens,
                ex.vram_w_packed,
                staged_w,
                ex.sc_up,
                ex.sc_dn,
                ex.su_up,
                ex.sv_up,
                ex.su_dn,
                ex.sv_dn,
                ex.lut_fp16,
                out,
                scratch,
                num_experts=ex.num_experts,
                max_slots=ex.max_slots,
                hidden=ex.hidden,
                local_inter=ex.local_inter,
                expert_to_slot=staged_e2s,
                slot_to_expert=None,
                slot_stamp=None,
                lru_clock=None,
                active_slots=ex.active_slots,
                lru_stats=None,
                allow_evict=0,
            )
        return run_ergo_tfq5_moe(
            hidden,
            ids,
            valid_tokens,
            ex.vram_w_packed,
            ex.host_w_packed,
            ex.sc_up,
            ex.sc_dn,
            ex.su_up,
            ex.sv_up,
            ex.su_dn,
            ex.sv_dn,
            ex.lut_fp16,
            out,
            scratch,
            num_experts=ex.num_experts,
            max_slots=ex.max_slots,
            hidden=ex.hidden,
            local_inter=ex.local_inter,
            expert_to_slot=ex.expert_to_slot,
            slot_to_expert=ex.slot_to_expert,
            slot_stamp=ex.slot_stamp,
            lru_clock=ex.lru_clock,
            active_slots=ex.active_slots,
            lru_stats=stats,
            allow_evict=self.allow_evict,
        )
