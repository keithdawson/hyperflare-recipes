"""Wave-5 Native SM89 (Ada Lovelace) Amazon Ergo TFQ5 (3.0 bpw) EP8 Kernel Wrapper.

Compiles ``ergo_tfq5_ep8_sm89.cu`` into a cached ELF64 ``sm_89`` cubin via ``nvcc --cubin``,
loads it per CUDA device with ``cuModuleLoadData`` BEFORE CUDA graph capture (ready for
``CUDA_DISABLE_JIT=1`` Flare/Helios serving), and launches via ``cuLaunchKernel``.

Provides:
  - Engine A (Fused Single-Launch Grouped TFQ5): BM=64 & BM=128, FP16 / FP8 / Hybrid FP8->FP16
  - Engine B (Bank-Free Direct Dequant -> Custom Device-Count-Aware SM89 TC GEMM):
      FP16 / FP8 / Hybrid FP8->FP16, 100% static CUDA Graph safe (reads d_counts on device)
  - EP8 Decode (T=1..144, I_full=4096) with bank-free LUT, I=4096 streaming & split-K down
  - EP8 Fused Local Finalize (per-expert FP32 RMSNorm + BF16 round + router weight + accum)
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import cuda.bindings.driver as cu
import torch

_SOURCE = Path(__file__).with_name("ergo_tfq5_ep8_sm89.cu")
_CUBIN_CACHE: dict[tuple[int, int], bytes] = {}
_MODULES: dict[int, tuple[object, dict[str, object]]] = {}

ERGO_RMS_EPS = 1e-12
ERGO_ROUTED_SCALE = 2.8284271247461903

_KERNELS = (
    # Section 0: EP8 route grouping
    "ep8_route_group_bm16",
    "ep8_route_group_bm32",
    "ep8_route_group_bm64",
    "ep8_route_group_bm128",
    "ep8_route_group_bm256",
    "ep8_route_group_bm320",
    # Section 1: Engine A (Fused Single-Launch Grouped TFQ5)
    "ep8_fused_up_bm64_fp16",
    "ep8_fused_up_bm64_fp8",
    "ep8_fused_up_bm64_fp8_outf16",
    "ep8_fused_down_bm64_fp16",
    "ep8_fused_down_bm64_fp8",
    "ep8_fused_up_bm128_fp16",
    "ep8_fused_up_bm128_fp8",
    "ep8_fused_up_bm128_fp8_outf16",
    "ep8_fused_down_bm128_fp16",
    "ep8_fused_down_bm128_fp8",
    "ep8_fused_up_bm256_fp16",
    "ep8_fused_up_bm256_fp8",
    "ep8_fused_up_bm256_fp8_outf16",
    "ep8_fused_down_bm256_fp16",
    "ep8_fused_down_bm256_fp8",
    "ep8_fused_up_bm320_fp8",
    "ep8_fused_up_bm320_fp8_outf16",
    "ep8_fused_down_bm320_fp8",
    # Section 2: Engine B (Bank-Free Dequant + Persistent Device-Count-Aware TC GEMMs + Glue)
    "ep8_tfq5_dequant_e4m3",
    "ep8_tfq5_dequant_fp16",
    "ep8_tfq5_dequant_e4m3_v2",
    "ep8_tfq5_dequant_fp16_v2",
    "ep8_gemm_fp16_blocksc_64x128",
    "ep8_gemm_fp16_blocksc_64x64",
    "ep8_gemm_fp8_blocksc_64x128",
    "ep8_gemm_fp8_blocksc_64x64",
    "ep8_gemm_fp16_128x128_dsk",
    "ep8_gemm_fp8_128x128_dsk",
    "ep8_up_dsk_epilogue_fp16",
    "ep8_up_dsk_epilogue_fp8",
    "ep8_dn_dsk_fwht_rmsnorm_accum",
    "ep8_up_prep_fp16",
    "ep8_up_prep_fp8",
    "ep8_up_epilogue_to_dn_prep_fp16",
    "ep8_up_epilogue_to_dn_prep_fp8",
    "ep8_dn_fwht_rmsnorm_accum",
    "ep8_zero_f32",
    "ep8_cast_accum_to_bf16",
    # Section 3: EP8 Local Finalize + EP8 Decode (I=4096)
    "ep8_local_finalize_bf16",
    "ep8_dec_up_bm16_br1",
    "ep8_dec_up_bm16_br1_sk",
    "ep8_dec_up_bm16_br2",
    "ep8_dec_up_bm16_br2_sk",
    "ep8_dec_up_bm16_br4",
    "ep8_dec_up_bm16_br4_sk",
    "ep8_dec_up_sk_epilogue",
    "ep8_dec_down_bm16_br1",
    "ep8_dec_down_bm16_br1_sk",
    "ep8_dec_down_bm16_br2",
    "ep8_dec_down_bm16_br2_sk",
    "ep8_dec_down_bm16_br4",
    "ep8_dec_down_sk_epilogue",
    # Section 4: Wave-5 EP8 Dynamic Decode LRU & Dynamic Prefill Staging
    "ep8_decode_lru_plan",
    "ep8_decode_lru_gather",
    "ep8_prefill_stage_plan",
    # Section 5: Prefill-5k+ Champions (EngA-v4 F16Acc + fast a64 prep + coalesced SM-copy)
    "p5k3_up_prep_fast_a64",
    "p5k_fused_up_bm256_f16acc",
    "p5k_fused_up_bm320_f16acc",
    "p5k_fused_down_bm256_f16acc",
    "p5k_fused_down_bm320_f16acc",
    "ep8_sm_copy_coalesced",
    # Section 6: Wave-7C / v7-EP8 Parallax Exact-32 TinyLFU + Zero-PCIe End-of-Prefill D2D
    "ep8_prefill_accum_freq",
    "ep8_prefill_d2d_install_plan",
    "ep8_prefill_d2d_copy",
    "ep8_parallax_lfu_plan",
    "ep8_parallax_layer_exit",
    "ep8_parallax_async_sm_copy_cs",
    "ep8_parallax_dekker_commit",
    "ep8_singlecopy_lfu_plan",
)


def _check_cu(res, label: str) -> None:
    status = res[0] if isinstance(res, tuple) else res
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{label} failed with CUresult={status}")


# Wide 64-expert-stride plan_buf layout matching ep8_prefill_stage_plan in ergo_tfq5_ep8_sm89.cu
EP8_PLAN_BUF_INTS = 1536
EP8_PLAN_PASS1_E2S_OFF = 512
EP8_PLAN_PASS2_E2S_OFF = 576
EP8_PLAN_FILL_SRC_OFF = 640
EP8_PLAN_FILL_DST_OFF = 704
EP8_PLAN_STAGE_A_SRC_OFF = 768
EP8_PLAN_STAGE_A_DST_OFF = 832
EP8_PLAN_STAGE_B_SRC_OFF = 896
EP8_PLAN_STAGE_B_DST_OFF = 960
EP8_PLAN_ALL_E2S_OFF = 1024
EP8_PLAN_NUM_FILL_OFF = 1088
EP8_PLAN_NUM_A_OFF = 1089
EP8_PLAN_NUM_B_OFF = 1090


def find_nvcc() -> str:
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


def compile_ep8_cubin(capability: tuple[int, int] = (8, 9), *, force: bool = False) -> bytes:
    if not force:
        cached = _CUBIN_CACHE.get(capability)
        if cached is not None:
            return cached
    if not _SOURCE.is_file():
        raise FileNotFoundError(f"missing EP8 CUDA source: {_SOURCE}")
    src_bytes = _SOURCE.read_bytes()
    nvcc = find_nvcc()
    ver = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout
    arch = f"sm_{capability[0]}{capability[1]}a" if capability >= (12, 0) else f"sm_{capability[0]}{capability[1]}"
    digest = hashlib.sha256(arch.encode() + b"\0" + ver.encode() + b"\0" + src_bytes).hexdigest()[:24]

    cache_root = Path(os.environ.get("B12X_SM89_CUBIN_CACHE", Path.home() / ".cache" / "b12x_sm89_cubins"))
    cache_root.mkdir(parents=True, exist_ok=True)
    out_path = cache_root / f"ergo_tfq5_ep8_{arch}_{digest}.cubin"
    if not force and out_path.is_file():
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


DYN_SMEM_BYTES: dict[str, int] = {
    "ep8_gemm_fp8_128x128_dsk": 50176,
    "ep8_gemm_fp16_128x128_dsk": 50176,
    "ep8_fused_up_bm256_fp8": 58880,
    "ep8_fused_up_bm256_fp8_outf16": 58880,
    "ep8_fused_down_bm256_fp8": 58880,
    "ep8_fused_up_bm320_fp8": 67072,
    "ep8_fused_up_bm320_fp8_outf16": 67072,
    "ep8_fused_down_bm320_fp8": 67072,
    "ep8_fused_up_bm256_fp16": 75264,
    "ep8_fused_down_bm256_fp16": 75264,
    "p5k_fused_up_bm256_f16acc": 65536,
    "p5k_fused_down_bm256_f16acc": 65536,
    "p5k_fused_up_bm320_f16acc": 73728,
    "p5k_fused_down_bm320_f16acc": 73728,
}


def load_ep8_functions(device: torch.device | int, *, force: bool = False) -> dict[str, object]:
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    if not force and ordinal in _MODULES:
        return _MODULES[ordinal][1]
    with torch.cuda.device(ordinal):
        torch.empty(0, device=f"cuda:{ordinal}")
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(ordinal))
        cubin = compile_ep8_cubin(cap, force=force)
        res, mod = cu.cuModuleLoadData(cubin)
        _check_cu(res, "cuModuleLoadData(ergo_tfq5_ep8_sm89)")
        fns = {}
        for name in _KERNELS:
            r2, fn = cu.cuModuleGetFunction(mod, name.encode("ascii"))
            _check_cu(r2, f"cuModuleGetFunction({name})")
            smem_req = DYN_SMEM_BYTES.get(name, 0)
            if smem_req > 49152:
                r3 = cu.cuFuncSetAttribute(
                    fn,
                    cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem_req,
                )
                _check_cu(r3, f"cuFuncSetAttribute({name}, smem={smem_req})")
            fns[name] = fn
        _MODULES[ordinal] = (mod, fns)
        return fns


def launch(
    fn,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    stream_ptr: int,
    c_args: list,
    *,
    smem_bytes: int = 0,
) -> None:
    arr = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
    res = cu.cuLaunchKernel(
        fn,
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        int(block[2]),
        int(smem_bytes),
        cu.CUstream(int(stream_ptr)),
        ctypes.addressof(arr),
        0,
    )
    _check_cu(res, "cuLaunchKernel(ergo_tfq5_ep8_sm89)")


def build_lut_e4m3_from_fp16(lut_fp16_u16: torch.Tensor) -> torch.Tensor:
    """Convert [2048] uint16/int16 FP16 TFQ5 codebook directly to [2048] uint8 FP8 E4M3."""
    lut_f16 = lut_fp16_u16.view(torch.float16)
    return lut_f16.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()


def allocate_ep8_scratch(
    max_tokens: int,
    top_k: int,
    num_local_experts: int,
    hidden: int,
    inter: int,
    device: torch.device,
    *,
    max_local_routes: int | None = None,
    engine_b_batch: int = 2,
    ksplit_up: int = 1,
    ksplit_dn: int = 1,
) -> dict[str, torch.Tensor]:
    """Allocate all static CUDA-graph-safe scratch buffers for EP8 Engine A, Engine B, and Decode."""
    max_r = int(max_local_routes) if max_local_routes is not None else int(max_tokens * top_k)
    max_tasks = min(num_local_experts + max_r // 16, max_r)
    n_br_up = inter // 128
    n_bc_up = hidden // 128

    # Engine B reusable L2-hot buffers:
    # W_dq: [B_exp, max(N*K)] in fp16 (64 MiB * B) or e4m3 (32 MiB * B)
    # Y_batch: holds max(1024, max_tokens * engine_b_batch) rows for deterministic Split-K
    #   (proven upper bound: ks=4 for M_e<=256 -> <=1024; ks=2 for M_e<=512 -> <=1024; ks=1 -> <=max_tokens)
    y_rows = max(1024, min(max_r, max_tokens * engine_b_batch))
    return {
        "d_counts": torch.empty((num_local_experts,), dtype=torch.int32, device=device),
        "d_offsets": torch.empty((num_local_experts,), dtype=torch.int32, device=device),
        "d_total_routes": torch.empty((1,), dtype=torch.int32, device=device),
        "sorted_tok": torch.empty((max_r,), dtype=torch.int32, device=device),
        "sorted_ridx": torch.empty((max_r,), dtype=torch.int32, device=device),
        "route_to_pos": torch.empty((max_tokens * top_k,), dtype=torch.int32, device=device),
        "tasks": torch.empty((max_tasks * 4,), dtype=torch.int32, device=device),
        "num_tasks": torch.empty((1,), dtype=torch.int32, device=device),
        # Shared activation buffers
        "act_rot_f16": torch.empty((max_r, inter), dtype=torch.float16, device=device),
        "act_rot_f8": torch.empty((max_r, inter), dtype=torch.uint8, device=device),
        "act_sc": torch.empty((max_r, n_br_up), dtype=torch.float32, device=device),
        # Engine A & Decode compact down output (only for local routes!)
        "local_down_out": torch.empty((max_r, hidden), dtype=torch.bfloat16, device=device),
        # Decode split-K buffers
        "sk_up": torch.empty((ksplit_up, max_r, inter), dtype=torch.float32, device=device) if ksplit_up > 1 else torch.empty((1,), dtype=torch.float32, device=device),
        "sk_dn": torch.empty((ksplit_dn, max_r, hidden), dtype=torch.float32, device=device) if ksplit_dn > 1 else torch.empty((1,), dtype=torch.float32, device=device),
        # Engine B L2-hot buffers
        "a_up_f16": torch.empty((max_r, hidden), dtype=torch.float16, device=device),
        "a_up_f8": torch.empty((max_r, hidden), dtype=torch.uint8, device=device),
        "a_up_sc": torch.empty((max_r, n_bc_up), dtype=torch.float32, device=device),
        "w_dq_f16": torch.empty((engine_b_batch, hidden * inter), dtype=torch.float16, device=device),
        "w_dq_f8": torch.empty((engine_b_batch, hidden * inter), dtype=torch.uint8, device=device),
        "y_up_rot": torch.empty((y_rows, inter), dtype=torch.float32, device=device),
        "y_dn_rot": torch.empty((y_rows, hidden), dtype=torch.float32, device=device),
        "out_acc": torch.empty((max_tokens, hidden), dtype=torch.float32, device=device),
    }


def _ptr(t: torch.Tensor | None) -> int:
    return int(t.data_ptr()) if t is not None else 0


def run_route_group(
    fns: dict[str, object],
    stream_ptr: int,
    *,
    bm: int,
    topk_ids: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor | None,
    expert_to_slot: torch.Tensor | None,
    active_slots: torch.Tensor | None,
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    scratch: dict[str, torch.Tensor],
) -> None:
    max_tokens, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    fn = fns[f"ep8_route_group_bm{bm}"]
    launch(
        fn,
        (1, 1, 1),
        (256, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(_ptr(topk_ids)),
            ctypes.c_uint64(_ptr(valid_tokens)),
            ctypes.c_uint64(_ptr(global_to_local)),
            ctypes.c_uint64(_ptr(expert_to_slot)),
            ctypes.c_uint64(_ptr(active_slots)),
            ctypes.c_uint32(max_tokens),
            ctypes.c_uint32(top_k),
            ctypes.c_uint32(num_global_experts),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(max_slots),
            ctypes.c_uint64(_ptr(scratch["d_counts"])),
            ctypes.c_uint64(_ptr(scratch["d_offsets"])),
            ctypes.c_uint64(_ptr(scratch["d_total_routes"])),
            ctypes.c_uint64(_ptr(scratch["sorted_tok"])),
            ctypes.c_uint64(_ptr(scratch["sorted_ridx"])),
            ctypes.c_uint64(_ptr(scratch["route_to_pos"])),
            ctypes.c_uint64(_ptr(scratch["tasks"])),
            ctypes.c_uint64(_ptr(scratch["num_tasks"])),
        ],
    )


def run_local_finalize(
    fns: dict[str, object],
    stream_ptr: int,
    *,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor | None,
    expert_out_norm: torch.Tensor,
    shared_partial: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: dict[str, torch.Tensor],
    hidden: int,
    eps: float = ERGO_RMS_EPS,
    extra_scale: float = 1.0,
) -> None:
    max_tokens, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    launch(
        fns["ep8_local_finalize_bf16"],
        (max_tokens, 1, 1),
        (256, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(_ptr(scratch["local_down_out"])),
            ctypes.c_uint64(_ptr(expert_out_norm)),
            ctypes.c_uint64(_ptr(topk_weights)),
            ctypes.c_uint64(_ptr(topk_ids)),
            ctypes.c_uint64(_ptr(global_to_local)),
            ctypes.c_uint64(_ptr(scratch["route_to_pos"])),
            ctypes.c_uint64(_ptr(valid_tokens)),
            ctypes.c_uint64(_ptr(shared_partial)),
            ctypes.c_uint64(_ptr(out_bf16)),
            ctypes.c_uint32(max_tokens),
            ctypes.c_uint32(top_k),
            ctypes.c_uint32(hidden),
            ctypes.c_float(eps),
            ctypes.c_float(extra_scale),
        ],
    )


def run_engine_a_prefill(
    fns: dict[str, object],
    stream_ptr: int,
    *,
    bm: int,
    mode: str,  # "fp16" | "fp8" | "hybrid" (fp8 up + fp16 down)
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor | None,
    vram_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor | None,
    expert_to_slot: torch.Tensor | None,
    active_slots: torch.Tensor | None,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    lut_e4m3: torch.Tensor,
    expert_out_norm: torch.Tensor,
    shared_partial: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: dict[str, torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    hidden: int,
    inter: int,
    eps: float = ERGO_RMS_EPS,
    extra_scale: float = 1.0,
) -> None:
    assert bm in (64, 128), f"Engine A requires bm in (64, 128), got {bm}"
    assert mode in ("fp16", "fp8", "hybrid")
    max_routes = int(scratch["sorted_tok"].shape[0])
    grid_tasks = min(num_local_experts + max_routes // bm, max_routes)
    threads = 256 if bm == 64 else 512
    n_br_up = inter // 128
    n_br_dn = hidden // 128

    run_route_group(
        fns, stream_ptr, bm=bm, topk_ids=topk_ids, valid_tokens=valid_tokens,
        global_to_local=global_to_local, expert_to_slot=expert_to_slot, active_slots=active_slots,
        num_global_experts=num_global_experts, num_local_experts=num_local_experts,
        max_slots=max_slots, scratch=scratch,
    )

    if mode == "fp16":
        up_fn = fns[f"ep8_fused_up_bm{bm}_fp16"]
        dn_fn = fns[f"ep8_fused_down_bm{bm}_fp16"]
        up_lut, dn_lut = lut_fp16, lut_fp16
        act_rot = scratch["act_rot_f16"]
    elif mode == "fp8":
        up_fn = fns[f"ep8_fused_up_bm{bm}_fp8"]
        dn_fn = fns[f"ep8_fused_down_bm{bm}_fp8"]
        up_lut, dn_lut = lut_e4m3, lut_e4m3
        act_rot = scratch["act_rot_f8"]
    else:  # hybrid: fp8 up -> fp16 act_rot -> fp16 down
        up_fn = fns[f"ep8_fused_up_bm{bm}_fp8_outf16"]
        dn_fn = fns[f"ep8_fused_down_bm{bm}_fp16"]
        up_lut, dn_lut = lut_e4m3, lut_fp16
        act_rot = scratch["act_rot_f16"]

    launch(
        up_fn,
        (n_br_up, grid_tasks, 1),
        (threads, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(_ptr(vram_w_packed)),
            ctypes.c_uint64(_ptr(host_w_packed)),
            ctypes.c_uint64(_ptr(sc_up)),
            ctypes.c_uint64(_ptr(su_up)),
            ctypes.c_uint64(_ptr(sv_up)),
            ctypes.c_uint64(_ptr(su_dn)),
            ctypes.c_uint64(_ptr(up_lut)),
            ctypes.c_uint64(_ptr(hidden_states)),
            ctypes.c_uint64(_ptr(scratch["sorted_tok"])),
            ctypes.c_uint64(_ptr(scratch["tasks"])),
            ctypes.c_uint64(_ptr(scratch["num_tasks"])),
            ctypes.c_uint64(_ptr(act_rot)),
            ctypes.c_uint64(_ptr(scratch["act_sc"])),
            ctypes.c_uint32(hidden),
            ctypes.c_uint32(inter),
        ],
    )
    launch(
        dn_fn,
        (n_br_dn, grid_tasks, 1),
        (threads, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(_ptr(vram_w_packed)),
            ctypes.c_uint64(_ptr(host_w_packed)),
            ctypes.c_uint64(_ptr(sc_dn)),
            ctypes.c_uint64(_ptr(sv_dn)),
            ctypes.c_uint64(_ptr(dn_lut)),
            ctypes.c_uint64(_ptr(act_rot)),
            ctypes.c_uint64(_ptr(scratch["act_sc"])),
            ctypes.c_uint64(_ptr(scratch["tasks"])),
            ctypes.c_uint64(_ptr(scratch["num_tasks"])),
            ctypes.c_uint64(_ptr(scratch["local_down_out"])),
            ctypes.c_uint32(hidden),
            ctypes.c_uint32(inter),
        ],
    )
    run_local_finalize(
        fns, stream_ptr, topk_ids=topk_ids, topk_weights=topk_weights, valid_tokens=valid_tokens,
        global_to_local=global_to_local, expert_out_norm=expert_out_norm, shared_partial=shared_partial,
        out_bf16=out_bf16, scratch=scratch, hidden=hidden, eps=eps, extra_scale=extra_scale,
    )


def run_engine_b_prefill(
    fns: dict[str, object],
    stream_ptr: int,
    *,
    mode: str,        # "fp16" | "fp8" | "hybrid"
    bn: int = 128,    # 128 (256 th) or 64 (128 th)
    batch_exp: int = 1,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor | None,
    vram_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor | None,
    expert_to_slot: torch.Tensor | None,
    active_slots: torch.Tensor | None,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    lut_e4m3: torch.Tensor,
    expert_out_norm: torch.Tensor,
    shared_partial: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: dict[str, torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    hidden: int,
    inter: int,
    eps: float = ERGO_RMS_EPS,
    extra_scale: float = 1.0,
) -> None:
    """Two-Stage L2-Hot Bank-Free Dequant -> Custom Device-Count-Aware SM89 TC GEMM."""
    assert mode in ("fp16", "fp8", "hybrid")
    assert bn in (64, 128)
    max_tokens = int(hidden_states.shape[0])
    n_blks = (inter // 128) * (hidden // 128)
    gemm_ctas = 228 if bn == 128 else 456
    gemm_threads = 256 if bn == 128 else 128

    up_fp8 = mode in ("fp8", "hybrid")
    dn_fp8 = mode == "fp8"

    # 1. Group routes + zero FP32 out_acc
    run_route_group(
        fns, stream_ptr, bm=64, topk_ids=topk_ids, valid_tokens=valid_tokens,
        global_to_local=global_to_local, expert_to_slot=expert_to_slot, active_slots=active_slots,
        num_global_experts=num_global_experts, num_local_experts=num_local_experts,
        max_slots=max_slots, scratch=scratch,
    )
    launch(
        fns["ep8_zero_f32"],
        (228, 1, 1),
        (256, 1, 1),
        stream_ptr,
        [ctypes.c_uint64(_ptr(scratch["out_acc"])), ctypes.c_uint64(max_tokens * hidden)],
    )

    # 2. Prepare rotated inputs A_up_rot for all local routes in 1 persistent launch
    if up_fp8:
        launch(
            fns["ep8_up_prep_fp8"],
            (456, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(hidden_states)),
                ctypes.c_uint64(_ptr(su_up)),
                ctypes.c_uint64(_ptr(scratch["sorted_tok"])),
                ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(scratch["d_offsets"])),
                ctypes.c_uint64(_ptr(scratch["a_up_f8"])),
                ctypes.c_uint64(_ptr(scratch["a_up_sc"])),
                ctypes.c_uint32(num_local_experts),
                ctypes.c_uint32(hidden),
            ],
        )
    else:
        launch(
            fns["ep8_up_prep_fp16"],
            (456, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(hidden_states)),
                ctypes.c_uint64(_ptr(su_up)),
                ctypes.c_uint64(_ptr(scratch["sorted_tok"])),
                ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(scratch["d_offsets"])),
                ctypes.c_uint64(_ptr(scratch["a_up_f16"])),
                ctypes.c_uint32(num_local_experts),
                ctypes.c_uint32(hidden),
            ],
        )

    dq_up_fn = fns["ep8_tfq5_dequant_e4m3"] if up_fp8 else fns["ep8_tfq5_dequant_fp16"]
    dq_dn_fn = fns["ep8_tfq5_dequant_e4m3"] if dn_fp8 else fns["ep8_tfq5_dequant_fp16"]
    gemm_up_fn = fns[f"ep8_gemm_{'fp8' if up_fp8 else 'fp16'}_blocksc_64x{bn}"]
    gemm_dn_fn = fns[f"ep8_gemm_{'fp8' if dn_fp8 else 'fp16'}_blocksc_64x{bn}"]
    ep_up_fn = fns["ep8_up_epilogue_to_dn_prep_fp8"] if dn_fp8 else fns["ep8_up_epilogue_to_dn_prep_fp16"]

    w_dq_up = scratch["w_dq_f8"] if up_fp8 else scratch["w_dq_f16"]
    w_dq_dn = scratch["w_dq_f8"] if dn_fp8 else scratch["w_dq_f16"]
    a_up = scratch["a_up_f8"] if up_fp8 else scratch["a_up_f16"]
    a_up_sc_ptr = _ptr(scratch["a_up_sc"]) if up_fp8 else 0
    act_dn = scratch["act_rot_f8"] if dn_fp8 else scratch["act_rot_f16"]

    # 3. L2-Hot expert-batched loop (100% static CUDA Graph unrolled over e0 = 0..E_local-1!)
    for e0 in range(0, num_local_experts, batch_exp):
        b_cur = min(batch_exp, num_local_experts - e0)
        # 3a. Up dequant (cold GDDR6X -> L2-hot w_dq_up)
        launch(
            dq_up_fn,
            (n_blks, b_cur, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(vram_w_packed)),
                ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(expert_to_slot)),
                ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(lut_e4m3 if up_fp8 else lut_fp16)),
                ctypes.c_uint64(_ptr(w_dq_up)),
                ctypes.c_uint32(e0),
                ctypes.c_uint32(b_cur),
                ctypes.c_uint32(0),
                ctypes.c_uint32(inter),
                ctypes.c_uint32(hidden),
            ],
        )
        # 3b. Up TC GEMM (L2-hot w_dq_up -> L2-hot y_up_rot)
        launch(
            gemm_up_fn,
            (gemm_ctas, 1, 1),
            (gemm_threads, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(a_up)),
                ctypes.c_uint64(a_up_sc_ptr),
                ctypes.c_uint64(_ptr(w_dq_up)),
                ctypes.c_uint64(_ptr(sc_up)),
                ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(scratch["d_offsets"])),
                ctypes.c_uint64(_ptr(scratch["y_up_rot"])),
                ctypes.c_uint32(e0),
                ctypes.c_uint32(b_cur),
                ctypes.c_uint32(inter),
                ctypes.c_uint32(hidden),
                ctypes.c_uint32(0),
            ],
        )
        # 3c. Fused Up Epilogue -> Down Prep (L2-hot y_up_rot -> act_dn + act_sc)
        launch(
            ep_up_fn,
            (456, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(scratch["y_up_rot"])),
                ctypes.c_uint64(_ptr(sv_up)),
                ctypes.c_uint64(_ptr(su_dn)),
                ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(scratch["d_offsets"])),
                ctypes.c_uint64(_ptr(act_dn)),
                ctypes.c_uint64(_ptr(scratch["act_sc"])),
                ctypes.c_uint32(e0),
                ctypes.c_uint32(b_cur),
                ctypes.c_uint32(inter),
            ],
        )
        # 3d. Down dequant (cold GDDR6X -> L2-hot w_dq_dn)
        launch(
            dq_dn_fn,
            (n_blks, b_cur, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(vram_w_packed)),
                ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(expert_to_slot)),
                ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(lut_e4m3 if dn_fp8 else lut_fp16)),
                ctypes.c_uint64(_ptr(w_dq_dn)),
                ctypes.c_uint32(e0),
                ctypes.c_uint32(b_cur),
                ctypes.c_uint32(1),
                ctypes.c_uint32(hidden),
                ctypes.c_uint32(inter),
            ],
        )
        # 3e. Down TC GEMM (L2-hot w_dq_dn -> L2-hot y_dn_rot)
        launch(
            gemm_dn_fn,
            (gemm_ctas, 1, 1),
            (gemm_threads, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(act_dn)),
                ctypes.c_uint64(_ptr(scratch["act_sc"])),
                ctypes.c_uint64(_ptr(w_dq_dn)),
                ctypes.c_uint64(_ptr(sc_dn)),
                ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(scratch["d_offsets"])),
                ctypes.c_uint64(_ptr(scratch["y_dn_rot"])),
                ctypes.c_uint32(e0),
                ctypes.c_uint32(b_cur),
                ctypes.c_uint32(hidden),
                ctypes.c_uint32(inter),
                ctypes.c_uint32(0),
            ],
        )
        # 3f. Fused Down FWHT + RMSNorm + router_weight + FP32 accum
        launch(
            fns["ep8_dn_fwht_rmsnorm_accum"],
            (228, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(scratch["y_dn_rot"])),
                ctypes.c_uint64(_ptr(sv_dn)),
                ctypes.c_uint64(_ptr(expert_out_norm)),
                ctypes.c_uint64(_ptr(topk_weights)),
                ctypes.c_uint64(_ptr(scratch["sorted_tok"])),
                ctypes.c_uint64(_ptr(scratch["sorted_ridx"])),
                ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(scratch["d_offsets"])),
                ctypes.c_uint64(_ptr(scratch["out_acc"])),
                ctypes.c_uint32(e0),
                ctypes.c_uint32(b_cur),
                ctypes.c_uint32(hidden),
                ctypes.c_float(eps),
                ctypes.c_float(extra_scale),
            ],
        )

    # 4. Final cast FP32 out_acc (+ optional shared_partial) -> BF16 out_bf16
    launch(
        fns["ep8_cast_accum_to_bf16"],
        (228, 1, 1),
        (256, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(_ptr(scratch["out_acc"])),
            ctypes.c_uint64(_ptr(shared_partial)),
            ctypes.c_uint64(_ptr(valid_tokens)),
            ctypes.c_uint64(_ptr(out_bf16)),
            ctypes.c_uint32(max_tokens),
            ctypes.c_uint32(hidden),
        ],
    )


def select_ep8_decode_schedule(max_tokens: int) -> tuple[int, int, int, int]:
    """Return (up_br, up_ksplit, dn_br, dn_ksplit) tuned for EP8 H=8192, I=4096, E_local=32 on 8x RTX 4090 D SM89."""
    if max_tokens <= 1:
        return (1, 8, 1, 4)
    if max_tokens <= 9:
        return (1, 4, 1, 2)
    if max_tokens <= 18:
        return (1, 1, 1, 1)
    return (2, 1, 2, 1)


def run_ep8_decode(
    fns: dict[str, object],
    stream_ptr: int,
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor | None,
    vram_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor | None,
    expert_to_slot: torch.Tensor | None,
    active_slots: torch.Tensor | None,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    expert_out_norm: torch.Tensor,
    shared_partial: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: dict[str, torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    hidden: int,
    inter: int,
    schedule: tuple[int, int, int, int] | None = None,
    eps: float = ERGO_RMS_EPS,
    extra_scale: float = 1.0,
) -> None:
    max_tokens = int(hidden_states.shape[0])
    max_routes = int(scratch["sorted_tok"].shape[0])
    grid_tasks = min(num_local_experts + max_routes // 16, max_routes)
    up_br, up_ks, dn_br, dn_ks = schedule if schedule is not None else select_ep8_decode_schedule(max_tokens)
    n_br_up = inter // 128
    n_br_dn = hidden // 128

    run_route_group(
        fns, stream_ptr, bm=16, topk_ids=topk_ids, valid_tokens=valid_tokens,
        global_to_local=global_to_local, expert_to_slot=expert_to_slot, active_slots=active_slots,
        num_global_experts=num_global_experts, num_local_experts=num_local_experts,
        max_slots=max_slots, scratch=scratch,
    )

    if up_ks > 1:
        up_fn = fns[f"ep8_dec_up_bm16_br{up_br}_sk"]
        launch(
            up_fn,
            (n_br_up // up_br, up_ks, grid_tasks),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(vram_w_packed)),
                ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(sc_up)),
                ctypes.c_uint64(_ptr(su_up)),
                ctypes.c_uint64(_ptr(sv_up)),
                ctypes.c_uint64(_ptr(su_dn)),
                ctypes.c_uint64(_ptr(lut_fp16)),
                ctypes.c_uint64(_ptr(hidden_states)),
                ctypes.c_uint64(_ptr(scratch["sorted_tok"])),
                ctypes.c_uint64(_ptr(scratch["tasks"])),
                ctypes.c_uint64(_ptr(scratch["num_tasks"])),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
                ctypes.c_uint64(_ptr(scratch["sk_up"])),
                ctypes.c_uint32(hidden),
                ctypes.c_uint32(inter),
                ctypes.c_uint32(max_routes),
                ctypes.c_uint32(up_ks),
            ],
        )
        ep_th = 32 if max_tokens <= 1 else 128
        launch(
            fns["ep8_dec_up_sk_epilogue"],
            (n_br_up, grid_tasks, 1),
            (ep_th, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(scratch["sk_up"])),
                ctypes.c_uint64(_ptr(sv_up)),
                ctypes.c_uint64(_ptr(su_dn)),
                ctypes.c_uint64(_ptr(scratch["tasks"])),
                ctypes.c_uint64(_ptr(scratch["num_tasks"])),
                ctypes.c_uint64(_ptr(scratch["act_rot_f16"])),
                ctypes.c_uint64(_ptr(scratch["act_sc"])),
                ctypes.c_uint32(inter),
                ctypes.c_uint32(max_routes),
                ctypes.c_uint32(up_ks),
            ],
        )
    else:
        up_fn = fns[f"ep8_dec_up_bm16_br{up_br}"]
        launch(
            up_fn,
            (n_br_up // up_br, grid_tasks, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(vram_w_packed)),
                ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(sc_up)),
                ctypes.c_uint64(_ptr(su_up)),
                ctypes.c_uint64(_ptr(sv_up)),
                ctypes.c_uint64(_ptr(su_dn)),
                ctypes.c_uint64(_ptr(lut_fp16)),
                ctypes.c_uint64(_ptr(hidden_states)),
                ctypes.c_uint64(_ptr(scratch["sorted_tok"])),
                ctypes.c_uint64(_ptr(scratch["tasks"])),
                ctypes.c_uint64(_ptr(scratch["num_tasks"])),
                ctypes.c_uint64(_ptr(scratch["act_rot_f16"])),
                ctypes.c_uint64(_ptr(scratch["act_sc"])),
                ctypes.c_uint64(0),
                ctypes.c_uint32(hidden),
                ctypes.c_uint32(inter),
                ctypes.c_uint32(max_routes),
                ctypes.c_uint32(1),
            ],
        )

    if dn_ks > 1:
        dn_fn = fns[f"ep8_dec_down_bm16_br{dn_br}_sk"]
        launch(
            dn_fn,
            (n_br_dn // dn_br, dn_ks, grid_tasks),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(vram_w_packed)),
                ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(sc_dn)),
                ctypes.c_uint64(_ptr(sv_dn)),
                ctypes.c_uint64(_ptr(lut_fp16)),
                ctypes.c_uint64(_ptr(scratch["act_rot_f16"])),
                ctypes.c_uint64(_ptr(scratch["act_sc"])),
                ctypes.c_uint64(_ptr(scratch["tasks"])),
                ctypes.c_uint64(_ptr(scratch["num_tasks"])),
                ctypes.c_uint64(0),
                ctypes.c_uint64(_ptr(scratch["sk_dn"])),
                ctypes.c_uint32(hidden),
                ctypes.c_uint32(inter),
                ctypes.c_uint32(max_routes),
                ctypes.c_uint32(dn_ks),
            ],
        )
        ep_th = 32 if max_tokens <= 1 else 128
        launch(
            fns["ep8_dec_down_sk_epilogue"],
            (n_br_dn, grid_tasks, 1),
            (ep_th, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(scratch["sk_dn"])),
                ctypes.c_uint64(_ptr(sv_dn)),
                ctypes.c_uint64(_ptr(scratch["tasks"])),
                ctypes.c_uint64(_ptr(scratch["num_tasks"])),
                ctypes.c_uint64(_ptr(scratch["local_down_out"])),
                ctypes.c_uint32(hidden),
                ctypes.c_uint32(max_routes),
                ctypes.c_uint32(dn_ks),
            ],
        )
    else:
        dn_fn = fns[f"ep8_dec_down_bm16_br{dn_br}"]
        launch(
            dn_fn,
            (n_br_dn // dn_br, grid_tasks, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(vram_w_packed)),
                ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(sc_dn)),
                ctypes.c_uint64(_ptr(sv_dn)),
                ctypes.c_uint64(_ptr(lut_fp16)),
                ctypes.c_uint64(_ptr(scratch["act_rot_f16"])),
                ctypes.c_uint64(_ptr(scratch["act_sc"])),
                ctypes.c_uint64(_ptr(scratch["tasks"])),
                ctypes.c_uint64(_ptr(scratch["num_tasks"])),
                ctypes.c_uint64(_ptr(scratch["local_down_out"])),
                ctypes.c_uint64(0),
                ctypes.c_uint32(hidden),
                ctypes.c_uint32(inter),
                ctypes.c_uint32(max_routes),
                ctypes.c_uint32(1),
            ],
        )

    run_local_finalize(
        fns, stream_ptr, topk_ids=topk_ids, topk_weights=topk_weights, valid_tokens=valid_tokens,
        global_to_local=global_to_local, expert_out_norm=expert_out_norm, shared_partial=shared_partial,
        out_bf16=out_bf16, scratch=scratch, hidden=hidden, eps=eps, extra_scale=extra_scale,
    )


def run_engine_a_bm256_prefill(
    fns: dict[str, object],
    stream_ptr: int,
    *,
    mode: str,  # "fp16" | "fp8" | "hybrid"
    bm: int = 256,  # 256 (fp16/hybrid/fp8) or 320 (fp8 only — zero tail tasks at T=8192!)
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor | None,
    vram_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor | None,
    expert_to_slot: torch.Tensor | None,
    stage_w_packed: torch.Tensor | None = None,
    active_slots: torch.Tensor | None,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    lut_e4m3: torch.Tensor,
    expert_out_norm: torch.Tensor,
    shared_partial: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: dict[str, torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    hidden: int,
    inter: int,
    eps: float = ERGO_RMS_EPS,
    extra_scale: float = 1.0,
) -> None:
    """Engine A-v3: Dynamic-SMEM overlapped-A + 1x2 pipelined MMA + BM=256/320 weight-reuse fused TFQ5!"""
    assert mode in ("fp16", "fp8", "hybrid", "f16acc")
    assert bm in (256, 320)
    if bm == 320:
        assert mode in ("fp8", "f16acc"), "bm=320 is available for mode='fp8' or 'f16acc'"
    max_routes = int(scratch["sorted_tok"].shape[0])
    grid_tasks = min(num_local_experts + max_routes // bm, max_routes)
    n_br_up = inter // 128
    n_br_dn = hidden // 128
    is_f16acc = mode == "f16acc"
    up_fp8 = mode in ("fp8", "hybrid", "f16acc")
    dn_fp8 = mode in ("fp8", "f16acc")

    run_route_group(
        fns, stream_ptr, bm=bm, topk_ids=topk_ids, valid_tokens=valid_tokens,
        global_to_local=global_to_local, expert_to_slot=expert_to_slot, active_slots=active_slots,
        num_global_experts=num_global_experts, num_local_experts=num_local_experts,
        max_slots=max_slots, scratch=scratch,
    )

    if is_f16acc:
        launch(
            fns["p5k3_up_prep_fast_a64"], (456, 1, 1), (256, 1, 1), stream_ptr,
            [
                ctypes.c_uint64(_ptr(hidden_states)), ctypes.c_uint64(_ptr(su_up)),
                ctypes.c_uint64(_ptr(scratch["sorted_tok"])), ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(scratch["d_offsets"])), ctypes.c_uint64(_ptr(scratch["a_up_f8"])),
                ctypes.c_uint64(_ptr(scratch["a_up_sc"])),
                ctypes.c_uint32(0), ctypes.c_uint32(num_local_experts), ctypes.c_uint32(hidden),
            ],
        )
    elif up_fp8:
        launch(
            fns["ep8_up_prep_fp8"], (456, 1, 1), (256, 1, 1), stream_ptr,
            [
                ctypes.c_uint64(_ptr(hidden_states)), ctypes.c_uint64(_ptr(su_up)),
                ctypes.c_uint64(_ptr(scratch["sorted_tok"])), ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(scratch["d_offsets"])), ctypes.c_uint64(_ptr(scratch["a_up_f8"])),
                ctypes.c_uint64(_ptr(scratch["a_up_sc"])), ctypes.c_uint32(num_local_experts), ctypes.c_uint32(hidden),
            ],
        )
    else:
        launch(
            fns["ep8_up_prep_fp16"], (456, 1, 1), (256, 1, 1), stream_ptr,
            [
                ctypes.c_uint64(_ptr(hidden_states)), ctypes.c_uint64(_ptr(su_up)),
                ctypes.c_uint64(_ptr(scratch["sorted_tok"])), ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(scratch["d_offsets"])), ctypes.c_uint64(_ptr(scratch["a_up_f16"])),
                ctypes.c_uint32(num_local_experts), ctypes.c_uint32(hidden),
            ],
        )

    act_rot = scratch["act_rot_f8"] if dn_fp8 else scratch["act_rot_f16"]
    stage_ptr = _ptr(stage_w_packed) if stage_w_packed is not None else _ptr(host_w_packed)
    if is_f16acc:
        up_name = f"p5k_fused_up_bm{bm}_f16acc"
        launch(
            fns[up_name], (n_br_up, grid_tasks, 1), (512, 1, 1), stream_ptr,
            [
                ctypes.c_uint64(_ptr(vram_w_packed)), ctypes.c_uint64(stage_ptr), ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(sc_up)), ctypes.c_uint64(_ptr(sv_up)), ctypes.c_uint64(_ptr(su_dn)),
                ctypes.c_uint64(_ptr(lut_e4m3)), ctypes.c_uint64(_ptr(scratch["a_up_f8"])),
                ctypes.c_uint64(_ptr(scratch["a_up_sc"])), ctypes.c_uint64(_ptr(scratch["tasks"])),
                ctypes.c_uint64(_ptr(scratch["num_tasks"])), ctypes.c_uint64(_ptr(act_rot)),
                ctypes.c_uint64(_ptr(scratch["act_sc"])), ctypes.c_uint32(inter), ctypes.c_uint32(hidden),
            ],
            smem_bytes=DYN_SMEM_BYTES[up_name],
        )
    elif up_fp8:
        up_name = f"ep8_fused_up_bm{bm}_fp8" if dn_fp8 else f"ep8_fused_up_bm{bm}_fp8_outf16"
        launch(
            fns[up_name], (n_br_up, grid_tasks, 1), (512, 1, 1), stream_ptr,
            [
                ctypes.c_uint64(_ptr(vram_w_packed)), ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(sc_up)), ctypes.c_uint64(_ptr(sv_up)), ctypes.c_uint64(_ptr(su_dn)),
                ctypes.c_uint64(_ptr(lut_e4m3)), ctypes.c_uint64(_ptr(scratch["a_up_f8"])),
                ctypes.c_uint64(_ptr(scratch["a_up_sc"])), ctypes.c_uint64(_ptr(scratch["tasks"])),
                ctypes.c_uint64(_ptr(scratch["num_tasks"])), ctypes.c_uint64(_ptr(act_rot)),
                ctypes.c_uint64(_ptr(scratch["act_sc"])), ctypes.c_uint32(inter), ctypes.c_uint32(hidden),
            ],
            smem_bytes=DYN_SMEM_BYTES[up_name],
        )
    else:
        up_name = "ep8_fused_up_bm256_fp16"
        launch(
            fns[up_name], (n_br_up, grid_tasks, 1), (512, 1, 1), stream_ptr,
            [
                ctypes.c_uint64(_ptr(vram_w_packed)), ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(sc_up)), ctypes.c_uint64(_ptr(sv_up)), ctypes.c_uint64(_ptr(su_dn)),
                ctypes.c_uint64(_ptr(lut_fp16)), ctypes.c_uint64(_ptr(scratch["a_up_f16"])),
                ctypes.c_uint64(_ptr(scratch["tasks"])), ctypes.c_uint64(_ptr(scratch["num_tasks"])),
                ctypes.c_uint64(_ptr(act_rot)), ctypes.c_uint64(_ptr(scratch["act_sc"])),
                ctypes.c_uint32(inter), ctypes.c_uint32(hidden),
            ],
            smem_bytes=DYN_SMEM_BYTES[up_name],
        )

    if is_f16acc:
        dn_name = f"p5k_fused_down_bm{bm}_f16acc"
        dn_w_args = [ctypes.c_uint64(_ptr(vram_w_packed)), ctypes.c_uint64(stage_ptr), ctypes.c_uint64(_ptr(host_w_packed))]
    else:
        dn_name = f"ep8_fused_down_bm{bm}_fp8" if dn_fp8 else "ep8_fused_down_bm256_fp16"
        dn_w_args = [ctypes.c_uint64(_ptr(vram_w_packed)), ctypes.c_uint64(_ptr(host_w_packed))]
    launch(
        fns[dn_name], (n_br_dn, grid_tasks, 1), (512, 1, 1), stream_ptr,
        [
            *dn_w_args,
            ctypes.c_uint64(_ptr(sc_dn)), ctypes.c_uint64(_ptr(sv_dn)),
            ctypes.c_uint64(_ptr(lut_e4m3 if dn_fp8 else lut_fp16)),
            ctypes.c_uint64(_ptr(act_rot)), ctypes.c_uint64(_ptr(scratch["act_sc"])),
            ctypes.c_uint64(_ptr(scratch["tasks"])), ctypes.c_uint64(_ptr(scratch["num_tasks"])),
            ctypes.c_uint64(_ptr(scratch["local_down_out"])), ctypes.c_uint32(hidden), ctypes.c_uint32(inter),
        ],
        smem_bytes=DYN_SMEM_BYTES[dn_name],
    )
    run_local_finalize(
        fns, stream_ptr, topk_ids=topk_ids, topk_weights=topk_weights, valid_tokens=valid_tokens,
        global_to_local=global_to_local, expert_out_norm=expert_out_norm, shared_partial=shared_partial,
        out_bf16=out_bf16, scratch=scratch, hidden=hidden, eps=eps, extra_scale=extra_scale,
    )


def run_engine_b_v2_prefill(
    fns: dict[str, object],
    stream_ptr: int,
    *,
    mode: str,             # "fp16" | "fp8" | "hybrid"
    max_split_k: int = 4,  # dynamic device-side split-K cap (1, 2, or 4)
    fp16_halves: int = 2,  # 2 keeps FP16 W_dq at 32 MiB (100% L2-resident!)
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor | None,
    vram_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor | None,
    expert_to_slot: torch.Tensor | None,
    active_slots: torch.Tensor | None,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    lut_e4m3: torch.Tensor,
    expert_out_norm: torch.Tensor,
    shared_partial: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: dict[str, torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    hidden: int,
    inter: int,
    eps: float = ERGO_RMS_EPS,
    extra_scale: float = 1.0,
) -> None:
    """Engine B-v2: Persistent sm_lut-once 32-MiB L2-hot dequant + High-AI 128x128 DSK SM89 TC GEMMs!"""
    assert mode in ("fp16", "fp8", "hybrid")
    max_tokens = int(hidden_states.shape[0])
    n_br_up = inter // 128
    n_br_dn = hidden // 128
    up_fp8 = mode in ("fp8", "hybrid")
    dn_fp8 = mode == "fp8"

    run_route_group(
        fns, stream_ptr, bm=128, topk_ids=topk_ids, valid_tokens=valid_tokens,
        global_to_local=global_to_local, expert_to_slot=expert_to_slot, active_slots=active_slots,
        num_global_experts=num_global_experts, num_local_experts=num_local_experts,
        max_slots=max_slots, scratch=scratch,
    )
    launch(
        fns["ep8_zero_f32"], (228, 1, 1), (256, 1, 1), stream_ptr,
        [ctypes.c_uint64(_ptr(scratch["out_acc"])), ctypes.c_uint64(max_tokens * hidden)],
    )
    if up_fp8:
        launch(
            fns["ep8_up_prep_fp8"], (456, 1, 1), (256, 1, 1), stream_ptr,
            [
                ctypes.c_uint64(_ptr(hidden_states)), ctypes.c_uint64(_ptr(su_up)),
                ctypes.c_uint64(_ptr(scratch["sorted_tok"])), ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(scratch["d_offsets"])), ctypes.c_uint64(_ptr(scratch["a_up_f8"])),
                ctypes.c_uint64(_ptr(scratch["a_up_sc"])), ctypes.c_uint32(num_local_experts), ctypes.c_uint32(hidden),
            ],
        )
    else:
        launch(
            fns["ep8_up_prep_fp16"], (456, 1, 1), (256, 1, 1), stream_ptr,
            [
                ctypes.c_uint64(_ptr(hidden_states)), ctypes.c_uint64(_ptr(su_up)),
                ctypes.c_uint64(_ptr(scratch["sorted_tok"])), ctypes.c_uint64(_ptr(scratch["d_counts"])),
                ctypes.c_uint64(_ptr(scratch["d_offsets"])), ctypes.c_uint64(_ptr(scratch["a_up_f16"])),
                ctypes.c_uint32(num_local_experts), ctypes.c_uint32(hidden),
            ],
        )

    dq_up_fn = fns["ep8_tfq5_dequant_e4m3_v2" if up_fp8 else "ep8_tfq5_dequant_fp16_v2"]
    dq_dn_fn = fns["ep8_tfq5_dequant_e4m3_v2" if dn_fp8 else "ep8_tfq5_dequant_fp16_v2"]
    gemm_up_fn = fns["ep8_gemm_fp8_128x128_dsk" if up_fp8 else "ep8_gemm_fp16_128x128_dsk"]
    gemm_dn_fn = fns["ep8_gemm_fp8_128x128_dsk" if dn_fp8 else "ep8_gemm_fp16_128x128_dsk"]
    ep_up_fn = fns["ep8_up_dsk_epilogue_fp8" if dn_fp8 else "ep8_up_dsk_epilogue_fp16"]

    w_dq_up = scratch["w_dq_f8"] if up_fp8 else scratch["w_dq_f16"]
    w_dq_dn = scratch["w_dq_f8"] if dn_fp8 else scratch["w_dq_f16"]
    a_up = scratch["a_up_f8"] if up_fp8 else scratch["a_up_f16"]
    a_up_sc_ptr = _ptr(scratch["a_up_sc"]) if up_fp8 else 0
    act_dn = scratch["act_rot_f8"] if dn_fp8 else scratch["act_rot_f16"]

    up_slices = 1 if up_fp8 else fp16_halves
    dn_slices = 1 if dn_fp8 else fp16_halves
    up_br_step = n_br_up // up_slices
    dn_br_step = n_br_dn // dn_slices

    for eid in range(num_local_experts):
        for s in range(up_slices):
            br0 = s * up_br_step
            launch(
                dq_up_fn, (456, 1, 1), (256, 1, 1), stream_ptr,
                [
                    ctypes.c_uint64(_ptr(vram_w_packed)), ctypes.c_uint64(_ptr(host_w_packed)),
                    ctypes.c_uint64(_ptr(expert_to_slot)), ctypes.c_uint64(_ptr(scratch["d_counts"])),
                    ctypes.c_uint64(_ptr(lut_e4m3 if up_fp8 else lut_fp16)), ctypes.c_uint64(_ptr(w_dq_up)),
                    ctypes.c_uint32(eid), ctypes.c_uint32(0), ctypes.c_uint32(inter), ctypes.c_uint32(hidden),
                    ctypes.c_uint32(br0), ctypes.c_uint32(up_br_step),
                ],
            )
            launch(
                gemm_up_fn, (114, 1, 1), (512, 1, 1), stream_ptr,
                [
                    ctypes.c_uint64(_ptr(a_up)), ctypes.c_uint64(a_up_sc_ptr),
                    ctypes.c_uint64(_ptr(w_dq_up)), ctypes.c_uint64(_ptr(sc_up)),
                    ctypes.c_uint64(_ptr(scratch["d_counts"])), ctypes.c_uint64(_ptr(scratch["d_offsets"])),
                    ctypes.c_uint64(_ptr(scratch["y_up_rot"])), ctypes.c_uint32(eid),
                    ctypes.c_uint32(inter), ctypes.c_uint32(hidden),
                    ctypes.c_uint32(br0), ctypes.c_uint32(up_br_step), ctypes.c_uint32(max_split_k),
                ],
                smem_bytes=DYN_SMEM_BYTES["ep8_gemm_fp8_128x128_dsk" if up_fp8 else "ep8_gemm_fp16_128x128_dsk"],
            )
        launch(
            ep_up_fn, (456, 1, 1), (256, 1, 1), stream_ptr,
            [
                ctypes.c_uint64(_ptr(scratch["y_up_rot"])), ctypes.c_uint64(_ptr(sv_up)), ctypes.c_uint64(_ptr(su_dn)),
                ctypes.c_uint64(_ptr(scratch["d_counts"])), ctypes.c_uint64(_ptr(scratch["d_offsets"])),
                ctypes.c_uint64(_ptr(act_dn)), ctypes.c_uint64(_ptr(scratch["act_sc"])),
                ctypes.c_uint32(eid), ctypes.c_uint32(inter), ctypes.c_uint32(up_br_step), ctypes.c_uint32(max_split_k),
            ],
        )
        for s in range(dn_slices):
            br0 = s * dn_br_step
            launch(
                dq_dn_fn, (456, 1, 1), (256, 1, 1), stream_ptr,
                [
                    ctypes.c_uint64(_ptr(vram_w_packed)), ctypes.c_uint64(_ptr(host_w_packed)),
                    ctypes.c_uint64(_ptr(expert_to_slot)), ctypes.c_uint64(_ptr(scratch["d_counts"])),
                    ctypes.c_uint64(_ptr(lut_e4m3 if dn_fp8 else lut_fp16)), ctypes.c_uint64(_ptr(w_dq_dn)),
                    ctypes.c_uint32(eid), ctypes.c_uint32(1), ctypes.c_uint32(hidden), ctypes.c_uint32(inter),
                    ctypes.c_uint32(br0), ctypes.c_uint32(dn_br_step),
                ],
            )
            launch(
                gemm_dn_fn, (114, 1, 1), (512, 1, 1), stream_ptr,
                [
                    ctypes.c_uint64(_ptr(act_dn)), ctypes.c_uint64(_ptr(scratch["act_sc"])),
                    ctypes.c_uint64(_ptr(w_dq_dn)), ctypes.c_uint64(_ptr(sc_dn)),
                    ctypes.c_uint64(_ptr(scratch["d_counts"])), ctypes.c_uint64(_ptr(scratch["d_offsets"])),
                    ctypes.c_uint64(_ptr(scratch["y_dn_rot"])), ctypes.c_uint32(eid),
                    ctypes.c_uint32(hidden), ctypes.c_uint32(inter),
                    ctypes.c_uint32(br0), ctypes.c_uint32(dn_br_step), ctypes.c_uint32(max_split_k),
                ],
                smem_bytes=DYN_SMEM_BYTES["ep8_gemm_fp8_128x128_dsk" if dn_fp8 else "ep8_gemm_fp16_128x128_dsk"],
            )
        launch(
            fns["ep8_dn_dsk_fwht_rmsnorm_accum"], (228, 1, 1), (256, 1, 1), stream_ptr,
            [
                ctypes.c_uint64(_ptr(scratch["y_dn_rot"])), ctypes.c_uint64(_ptr(sv_dn)),
                ctypes.c_uint64(_ptr(expert_out_norm)), ctypes.c_uint64(_ptr(topk_weights)),
                ctypes.c_uint64(_ptr(scratch["sorted_tok"])), ctypes.c_uint64(_ptr(scratch["sorted_ridx"])),
                ctypes.c_uint64(_ptr(scratch["d_counts"])), ctypes.c_uint64(_ptr(scratch["d_offsets"])),
                ctypes.c_uint64(_ptr(scratch["out_acc"])), ctypes.c_uint32(eid),
                ctypes.c_uint32(hidden), ctypes.c_uint32(dn_br_step), ctypes.c_uint32(max_split_k),
                ctypes.c_float(eps), ctypes.c_float(extra_scale),
            ],
        )

    launch(
        fns["ep8_cast_accum_to_bf16"], (228, 1, 1), (256, 1, 1), stream_ptr,
        [
            ctypes.c_uint64(_ptr(scratch["out_acc"])), ctypes.c_uint64(_ptr(shared_partial)),
            ctypes.c_uint64(_ptr(valid_tokens)), ctypes.c_uint64(_ptr(out_bf16)),
            ctypes.c_uint32(max_tokens), ctypes.c_uint32(hidden),
        ],
    )


# ============================================================================
# Section 5: Flare Integration — Custom Ops, Split-Half CE Prefetch & Prepared Module
# ============================================================================

_COPY_STREAMS: dict[int, tuple[object, torch.cuda.ExternalStream]] = {}
_PASS2_STREAMS: dict[int, tuple[object, torch.cuda.ExternalStream]] = {}
_AR_STREAMS: dict[int, tuple[object, torch.cuda.ExternalStream]] = {}


def get_ep8_ar_stream(device: torch.device | int) -> tuple[object, torch.cuda.ExternalStream]:
    """Return a dedicated non-pooled HIGH-PRIORITY CUDA stream for overlapped P2P DmaAllReduce."""
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    cached = _AR_STREAMS.get(ordinal)
    if cached is not None:
        return cached
    with torch.cuda.device(ordinal):
        torch.empty(0, device=f"cuda:{ordinal}")
        res_p, _lo, hi = cu.cuCtxGetStreamPriorityRange()
        if int(res_p) == 0:
            res, st = cu.cuStreamCreateWithPriority(cu.CUstream_flags.CU_STREAM_NON_BLOCKING.value, int(hi))
            _check_cu(res, "cuStreamCreateWithPriority(ep8_ar_stream)")
        else:
            res, st = cu.cuStreamCreate(cu.CUstream_flags.CU_STREAM_NON_BLOCKING.value)
            _check_cu(res, "cuStreamCreate(ep8_ar_stream)")
        ext = torch.cuda.ExternalStream(int(st), device=torch.device(f"cuda:{ordinal}"))
        _AR_STREAMS[ordinal] = (st, ext)
        return st, ext


def get_ep8_pass2_stream(device: torch.device | int) -> tuple[object, torch.cuda.ExternalStream]:
    """Return a dedicated non-pooled normal-priority CUDA stream for MoE Pass-2 overlapped with shared_reduce."""
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    cached = _PASS2_STREAMS.get(ordinal)
    if cached is not None:
        return cached
    with torch.cuda.device(ordinal):
        torch.cuda.current_stream(ordinal)
        st, handle = cu.cuStreamCreate(cu.CUstream_flags.CU_STREAM_NON_BLOCKING)
        _check_cu(st, "cuStreamCreate(ep8_pass2)")
        ext = torch.cuda.ExternalStream(int(handle), device=torch.device(f"cuda:{ordinal}"))
        _PASS2_STREAMS[ordinal] = (handle, ext)
        return handle, ext


def get_ep8_copy_stream(device: torch.device | int) -> tuple[object, torch.cuda.ExternalStream]:
    """Return a dedicated non-pooled CU_STREAM_NON_BLOCKING Copy Engine stream for ``device``."""
    ordinal = device.index if isinstance(device, torch.device) else int(device)
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    cached = _COPY_STREAMS.get(ordinal)
    if cached is not None:
        return cached
    with torch.cuda.device(ordinal):
        torch.empty(0, device=f"cuda:{ordinal}")
        res_p, _lo, hi = cu.cuCtxGetStreamPriorityRange()
        if int(res_p) == 0:
            res, st = cu.cuStreamCreateWithPriority(cu.CUstream_flags.CU_STREAM_NON_BLOCKING.value, int(hi))
            _check_cu(res, "cuStreamCreateWithPriority(ep8_copy_stream)")
        else:
            res, st = cu.cuStreamCreate(cu.CUstream_flags.CU_STREAM_NON_BLOCKING.value)
            _check_cu(res, "cuStreamCreate(ep8_copy_stream)")
        ext = torch.cuda.ExternalStream(int(st), device=torch.device(f"cuda:{ordinal}"))
        _COPY_STREAMS[ordinal] = (st, ext)
        return st, ext


def _fit_div(target: int, dim_blocks: int) -> int:
    v = min(int(target), max(1, int(dim_blocks)))
    while v > 1 and (dim_blocks % v) != 0:
        v -= 1
    return max(1, v)


def select_ep8_decode_schedule_safe(max_tokens: int, hidden: int, inter: int) -> tuple[int, int, int, int]:
    u_br, u_ks, d_br, d_ks = select_ep8_decode_schedule(max_tokens)
    n_br_up = max(1, inter // 128)
    n_bc_up = max(1, hidden // 128)
    n_br_dn = max(1, hidden // 128)
    n_bc_dn = max(1, inter // 128)
    return (
        _fit_div(u_br, n_br_up),
        _fit_div(u_ks, n_bc_up),
        _fit_div(d_br, n_br_dn),
        _fit_div(d_ks, n_bc_dn),
    )


def resolve_ep8_prefill_mode() -> str:
    mode = os.environ.get("FLARE_ERGO_EP8_PREFILL_MODE", "f16acc").strip().lower()
    if mode not in ("f16acc", "fp8", "hybrid", "fp16"):
        raise ValueError(f"FLARE_ERGO_EP8_PREFILL_MODE must be f16acc|fp8|hybrid|fp16, got {mode!r}")
    return mode


@torch.library.custom_op(
    "flare::ergo_ep8_ce_prefetch_start",
    mutates_args=("dep", "stage_buf", "tok"),
)
def _ergo_ep8_ce_prefetch_start_op(
    dep: torch.Tensor,
    host_w_packed: torch.Tensor,
    stage_buf: torch.Tensor,
    tok: torch.Tensor,
    byte_offset: int,
    nbytes: int,
) -> None:
    """Fork Copy Engine stream after ``dep`` and start MappedHost->stage_buf DMA copy.

    Note: ``dep`` and ``tok`` are declared mutated solely to create strict FX/AOT barriers
    forcing prefetch start before subsequent readers of ``dep`` and before join; neither is written.
    """
    del tok
    if nbytes > 0:
        main_stream = torch.cuda.current_stream(dep.device)
        copy_cu, copy_ext = get_ep8_copy_stream(dep.device)
        copy_ext.wait_stream(main_stream)
        res = cu.cuMemcpyDtoDAsync(
            int(stage_buf.data_ptr()) + int(byte_offset),
            int(host_w_packed.data_ptr()) + int(byte_offset),
            int(nbytes),
            copy_cu,
        )
        _check_cu(res, "cuMemcpyDtoDAsync(ergo_ep8_ce_prefetch_start)")


@_ergo_ep8_ce_prefetch_start_op.register_fake
def _fake_ergo_ep8_ce_prefetch_start_op(
    dep: torch.Tensor,
    host_w_packed: torch.Tensor,
    stage_buf: torch.Tensor,
    tok: torch.Tensor,
    byte_offset: int,
    nbytes: int,
) -> None:
    return None


@torch.library.custom_op(
    "flare::ergo_ep8_ce_prefetch_join",
    mutates_args=("dep", "stage_buf"),
)
def _ergo_ep8_ce_prefetch_join_op(
    dep: torch.Tensor,
    prefetch_tok: torch.Tensor,
    stage_buf: torch.Tensor,
) -> None:
    """Join Copy Engine stream back onto main stream before readers of ``dep`` or ``stage_buf``."""
    del prefetch_tok, stage_buf
    main_stream = torch.cuda.current_stream(dep.device)
    _, copy_ext = get_ep8_copy_stream(dep.device)
    main_stream.wait_stream(copy_ext)


@_ergo_ep8_ce_prefetch_join_op.register_fake
def _fake_ergo_ep8_ce_prefetch_join_op(
    dep: torch.Tensor,
    prefetch_tok: torch.Tensor,
    stage_buf: torch.Tensor,
) -> None:
    return None


def ep8_ce_prefetch_start(
    dep: torch.Tensor,
    host_w_packed: torch.Tensor,
    stage_buf: torch.Tensor,
    byte_offset: int,
    nbytes: int,
) -> torch.Tensor:
    tok = torch.empty((1,), dtype=torch.int32, device=dep.device)
    _ergo_ep8_ce_prefetch_start_op(dep, host_w_packed, stage_buf, tok, int(byte_offset), int(nbytes))
    return tok


def ep8_ce_prefetch_join(
    dep: torch.Tensor,
    prefetch_tok: torch.Tensor,
    stage_buf: torch.Tensor,
) -> None:
    _ergo_ep8_ce_prefetch_join_op(dep, prefetch_tok, stage_buf)


@torch.library.custom_op(
    "flare::ergo_ep8_dyn_prefetch_plan_and_start_a",
    mutates_args=(
        "dep",
        "vram_w_packed",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "lru_clock",
        "stage_buf",
        "plan_buf",
        "tok",
    ),
)
def _ergo_ep8_dyn_prefetch_plan_and_start_a_op(
    dep: torch.Tensor,
    global_to_local: torch.Tensor,
    active_slots: torch.Tensor | None,
    vram_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    lru_clock: torch.Tensor,
    stage_buf: torch.Tensor,
    plan_buf: torch.Tensor,
    tok: torch.Tensor,
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    stage_cap: int,
    half_a_cap: int,
    copy_ctas: int,
    k_spare: int,
) -> None:
    del tok
    dev = dep.device
    fns = load_ep8_functions(dev)
    main_stream = torch.cuda.current_stream(dev)
    main_ptr = int(main_stream.cuda_stream)
    pbase = _ptr(plan_buf)
    u4_per_expert = int(vram_w_packed.shape[1]) // 4

    # 1. Plan on main stream (2 us): Elastic-aware cold-boot fill + Pass-1/Pass-2 maps + Half-A/Half-B lists
    launch(
        fns["ep8_prefill_stage_plan"],
        (1, 1, 1),
        (256, 1, 1),
        main_ptr,
        [
            ctypes.c_uint64(_ptr(global_to_local)),
            ctypes.c_uint64(_ptr(active_slots)),
            ctypes.c_uint64(_ptr(expert_to_slot)),
            ctypes.c_uint64(_ptr(slot_to_expert)),
            ctypes.c_uint64(_ptr(slot_stamp)),
            ctypes.c_uint64(_ptr(lru_clock)),
            ctypes.c_uint64(pbase),
            ctypes.c_uint32(num_global_experts),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(max_slots),
            ctypes.c_uint32(stage_cap),
            ctypes.c_uint32(half_a_cap),
            ctypes.c_uint32(k_spare),
        ],
    )
    # 2. Cold-boot fill into vram_w_packed on main stream (1 us instant return when num_fill == 0!)
    launch(
        fns["ep8_sm_copy_coalesced"],
        (228, 1, 1),
        (256, 1, 1),
        main_ptr,
        [
            ctypes.c_uint64(_ptr(host_w_packed)),
            ctypes.c_uint64(_ptr(vram_w_packed)),
            ctypes.c_uint64(pbase + EP8_PLAN_FILL_SRC_OFF * 4),
            ctypes.c_uint64(pbase + EP8_PLAN_FILL_DST_OFF * 4),
            ctypes.c_uint64(pbase + EP8_PLAN_NUM_FILL_OFF * 4),
            ctypes.c_uint64(u4_per_expert),
        ],
    )
    # 3. Fork high-priority aux stream and launch coalesced Half-A SM-copy (26.73 GB/s!)
    if half_a_cap > 0 and stage_cap > 0:
        copy_cu, copy_ext = get_ep8_copy_stream(dev)
        copy_ext.wait_stream(main_stream)
        launch(
            fns["ep8_sm_copy_coalesced"],
            (int(copy_ctas), 1, 1),
            (256, 1, 1),
            int(copy_cu),
            [
                ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(stage_buf)),
                ctypes.c_uint64(pbase + EP8_PLAN_STAGE_A_SRC_OFF * 4),
                ctypes.c_uint64(pbase + EP8_PLAN_STAGE_A_DST_OFF * 4),
                ctypes.c_uint64(pbase + EP8_PLAN_NUM_A_OFF * 4),
                ctypes.c_uint64(u4_per_expert),
            ],
        )


@_ergo_ep8_dyn_prefetch_plan_and_start_a_op.register_fake
def _fake_ergo_ep8_dyn_prefetch_plan_and_start_a_op(
    dep, global_to_local, active_slots, vram_w_packed, host_w_packed, expert_to_slot, slot_to_expert,
    slot_stamp, lru_clock, stage_buf, plan_buf, tok,
    num_global_experts, num_local_experts, max_slots, stage_cap, half_a_cap, copy_ctas, k_spare,
) -> None:
    return None


@torch.library.custom_op(
    "flare::ergo_ep8_dyn_prefetch_start_b",
    mutates_args=("dep", "stage_buf", "tok"),
)
def _ergo_ep8_dyn_prefetch_start_b_op(
    dep: torch.Tensor,
    host_w_packed: torch.Tensor,
    stage_buf: torch.Tensor,
    plan_buf: torch.Tensor,
    tok: torch.Tensor,
    u4_per_expert: int,
    copy_ctas: int,
) -> None:
    del tok
    dev = dep.device
    fns = load_ep8_functions(dev)
    main_stream = torch.cuda.current_stream(dev)
    copy_cu, copy_ext = get_ep8_copy_stream(dev)
    copy_ext.wait_stream(main_stream)
    pbase = _ptr(plan_buf)
    launch(
        fns["ep8_sm_copy_coalesced"],
        (int(copy_ctas), 1, 1),
        (256, 1, 1),
        int(copy_cu),
        [
            ctypes.c_uint64(_ptr(host_w_packed)),
            ctypes.c_uint64(_ptr(stage_buf)),
            ctypes.c_uint64(pbase + EP8_PLAN_STAGE_B_SRC_OFF * 4),
            ctypes.c_uint64(pbase + EP8_PLAN_STAGE_B_DST_OFF * 4),
            ctypes.c_uint64(pbase + EP8_PLAN_NUM_B_OFF * 4),
            ctypes.c_uint64(int(u4_per_expert)),
        ],
    )


@_ergo_ep8_dyn_prefetch_start_b_op.register_fake
def _fake_ergo_ep8_dyn_prefetch_start_b_op(
    dep, host_w_packed, stage_buf, plan_buf, tok, u4_per_expert, copy_ctas,
) -> None:
    return None


@torch.library.custom_op(
    "flare::ergo_ep8_prefill_pass",
    mutates_args=("out_bf16", "scratch"),
)
def _ergo_ep8_prefill_pass_op(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    w_packed: torch.Tensor,
    stage_w_packed: torch.Tensor | None,
    host_w_packed: torch.Tensor | None,
    active_slots: torch.Tensor | None,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    lut_e4m3: torch.Tensor,
    expert_out_norm: torch.Tensor,
    shared_partial: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    hidden: int,
    inter: int,
    mode: str,
    bm: int,
    eps: float,
) -> None:
    """Single-pass Engine A-v3 EP8 TFQ5 prefill + fused local RMSNorm finalize.

    Scratch layout (a_up aliases local_down_out — disjoint lifetimes, saves 256-512 MiB!):
      [0] d_counts       [E_local] i32
      [1] d_offsets      [E_local] i32
      [2] d_total_routes [1] i32
      [3] sorted_tok     [max_r] i32
      [4] sorted_ridx    [max_r] i32
      [5] route_to_pos   [T*top_k] i32
      [6] tasks          [max_tasks*4] i32
      [7] num_tasks      [1] i32
      [8] io_buf         [max_r, H] bf16 (aliased as a_up_f8 [max_r, H] u8 / a_up_f16 [max_r, H] f16 AND local_down_out!)
      [9] a_up_sc        [max_r, H/128] f32
     [10] act_rot        [max_r, I] u8 (fp8) or f16 (hybrid/fp16)
     [11] act_sc         [max_r, I/128] f32
    """
    dev = hidden_states.device
    fns = load_ep8_functions(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    max_r = int(scratch[3].shape[0])
    io_buf = scratch[8]
    sdict = {
        "d_counts": scratch[0],
        "d_offsets": scratch[1],
        "d_total_routes": scratch[2],
        "sorted_tok": scratch[3],
        "sorted_ridx": scratch[4],
        "route_to_pos": scratch[5],
        "tasks": scratch[6],
        "num_tasks": scratch[7],
        "a_up_f8": io_buf.view(torch.uint8).view(-1)[: max_r * hidden].view(max_r, hidden),
        "a_up_f16": io_buf.view(torch.float16),
        "a_up_sc": scratch[9],
        "act_rot_f8": scratch[10].view(torch.uint8),
        "act_rot_f16": scratch[10].view(torch.float16) if scratch[10].dtype == torch.float16 else scratch[10],
        "act_sc": scratch[11],
        "local_down_out": io_buf,
    }
    run_engine_a_bm256_prefill(
        fns,
        stream_ptr,
        mode=mode,
        bm=int(bm),
        hidden_states=hidden_states,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        valid_tokens=valid_tokens,
        global_to_local=global_to_local,
        vram_w_packed=w_packed,
        stage_w_packed=stage_w_packed,
        host_w_packed=host_w_packed,
        expert_to_slot=expert_to_slot,
        active_slots=active_slots,
        sc_up=sc_up,
        sc_dn=sc_dn,
        su_up=su_up,
        sv_up=sv_up,
        su_dn=su_dn,
        sv_dn=sv_dn,
        lut_fp16=lut_fp16,
        lut_e4m3=lut_e4m3,
        expert_out_norm=expert_out_norm,
        shared_partial=shared_partial,
        out_bf16=out_bf16,
        scratch=sdict,
        num_global_experts=int(num_global_experts),
        num_local_experts=int(num_local_experts),
        max_slots=int(max_slots),
        hidden=int(hidden),
        inter=int(inter),
        eps=float(eps),
        extra_scale=1.0,
    )


@_ergo_ep8_prefill_pass_op.register_fake
def _fake_ergo_ep8_prefill_pass_op(
    hidden_states, topk_ids, topk_weights, valid_tokens, global_to_local,
    expert_to_slot, w_packed, stage_w_packed, host_w_packed, active_slots, sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn,
    lut_fp16, lut_e4m3, expert_out_norm, shared_partial, out_bf16, scratch,
    num_global_experts, num_local_experts, max_slots, hidden, inter, mode, bm, eps,
) -> None:
    return None


@torch.library.custom_op("flare::ergo_ep8_prefill_single_pass", mutates_args=("out_bf16", "scratch"))
def _ergo_ep8_prefill_single_pass_op(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor,
    expert_to_slot: torch.Tensor,
    vram_w_packed: torch.Tensor,
    stage_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor | None,
    active_slots: torch.Tensor | None,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    lut_e4m3: torch.Tensor,
    expert_out_norm: torch.Tensor,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    hidden: int,
    inter: int,
    mode: str,
    bm: int,
    eps: float,
) -> None:
    """Elastic-safe single-pass 32-expert EP8 prefill: slot>=0 VRAM, slot<=-2 stage_buf, slot==-1 host_W."""
    dev = hidden_states.device
    fns = load_ep8_functions(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    max_r = int(scratch[3].shape[0])
    io_buf = scratch[8]
    sdict = {
        "d_counts": scratch[0],
        "d_offsets": scratch[1],
        "d_total_routes": scratch[2],
        "sorted_tok": scratch[3],
        "sorted_ridx": scratch[4],
        "route_to_pos": scratch[5],
        "tasks": scratch[6],
        "num_tasks": scratch[7],
        "a_up_f8": io_buf.view(torch.uint8).view(-1)[: max_r * hidden].view(max_r, hidden),
        "a_up_f16": io_buf.view(torch.float16),
        "a_up_sc": scratch[9],
        "act_rot_f8": scratch[10].view(torch.uint8),
        "act_rot_f16": scratch[10].view(torch.float16) if scratch[10].dtype == torch.float16 else scratch[10],
        "act_sc": scratch[11],
        "local_down_out": io_buf,
    }
    run_engine_a_bm256_prefill(
        fns,
        stream_ptr,
        mode=mode,
        bm=int(bm),
        hidden_states=hidden_states,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        valid_tokens=valid_tokens,
        global_to_local=global_to_local,
        vram_w_packed=vram_w_packed,
        stage_w_packed=stage_w_packed,
        host_w_packed=host_w_packed if host_w_packed is not None else stage_w_packed,
        expert_to_slot=expert_to_slot,
        active_slots=active_slots,
        sc_up=sc_up,
        sc_dn=sc_dn,
        su_up=su_up,
        sv_up=sv_up,
        su_dn=su_dn,
        sv_dn=sv_dn,
        lut_fp16=lut_fp16,
        lut_e4m3=lut_e4m3,
        expert_out_norm=expert_out_norm,
        shared_partial=None,
        out_bf16=out_bf16,
        scratch=sdict,
        num_global_experts=int(num_global_experts),
        num_local_experts=int(num_local_experts),
        max_slots=int(max_slots),
        hidden=int(hidden),
        inter=int(inter),
        eps=float(eps),
    )


@_ergo_ep8_prefill_single_pass_op.register_fake
def _fake_ergo_ep8_prefill_single_pass_op(
    hidden_states, topk_ids, topk_weights, valid_tokens,
    global_to_local, expert_to_slot, vram_w_packed, stage_w_packed, host_w_packed, active_slots,
    sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn,
    lut_fp16, lut_e4m3, expert_out_norm, out_bf16, scratch,
    num_global_experts, num_local_experts, max_slots, hidden, inter, mode, bm, eps,
) -> None:
    return None


@torch.library.custom_op("flare::ergo_ep8_prefill_accum_freq", mutates_args=("prefill_freq",))
def _ergo_ep8_prefill_accum_freq_op(
    topk_ids: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor,
    prefill_freq: torch.Tensor,
    num_global_experts: int,
    num_local_experts: int,
    reset_before_accum: int,
) -> None:
    dev = topk_ids.device
    fns = load_ep8_functions(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    max_tokens, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    launch(
        fns["ep8_prefill_accum_freq"],
        (1, 1, 1),
        (256, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(_ptr(topk_ids)),
            ctypes.c_uint64(_ptr(valid_tokens)),
            ctypes.c_uint64(_ptr(global_to_local)),
            ctypes.c_uint64(_ptr(prefill_freq)),
            ctypes.c_uint32(max_tokens),
            ctypes.c_uint32(top_k),
            ctypes.c_uint32(num_global_experts),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(reset_before_accum),
        ],
    )


@_ergo_ep8_prefill_accum_freq_op.register_fake
def _fake_ergo_ep8_prefill_accum_freq_op(
    topk_ids, valid_tokens, global_to_local, prefill_freq,
    num_global_experts, num_local_experts, reset_before_accum,
) -> None:
    return None


@torch.library.custom_op(
    "flare::ergo_ep8_prefill_d2d_install",
    mutates_args=(
        "vram_w_packed",
        "prefill_freq",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "freq_table",
        "last_seen",
        "slot_born",
        "lfu_meta",
        "scratch",
    ),
)
def _ergo_ep8_prefill_d2d_install_op(
    dep: torch.Tensor,
    active_slots: torch.Tensor | None,
    stage_all_e2s: torch.Tensor,
    stage_w_packed: torch.Tensor,
    vram_w_packed: torch.Tensor,
    prefill_freq: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    freq_table: torch.Tensor,
    last_seen: torch.Tensor,
    slot_born: torch.Tensor,
    lfu_meta: torch.Tensor,
    scratch: list[torch.Tensor],
    num_local_experts: int,
    max_slots: int,
    k_spare: int,
    d2d_seed_cap: int,
) -> None:
    """Zero-PCIe End-of-Prefill D2D working-set install (~900 GB/s GDDR6X, 0 B PCIe)."""
    dev = dep.device
    fns = load_ep8_functions(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    u4_per_expert = int(vram_w_packed.shape[1]) // 4
    launch(
        fns["ep8_prefill_d2d_install_plan"],
        (1, 1, 1),
        (64, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(_ptr(active_slots)),
            ctypes.c_uint64(_ptr(stage_all_e2s)),
            ctypes.c_uint64(_ptr(prefill_freq)),
            ctypes.c_uint64(_ptr(expert_to_slot)),
            ctypes.c_uint64(_ptr(slot_to_expert)),
            ctypes.c_uint64(_ptr(slot_stamp)),
            ctypes.c_uint64(_ptr(freq_table)),
            ctypes.c_uint64(_ptr(last_seen)),
            ctypes.c_uint64(_ptr(slot_born)),
            ctypes.c_uint64(_ptr(lfu_meta)),
            ctypes.c_uint64(_ptr(scratch[0])),
            ctypes.c_uint64(_ptr(scratch[1])),
            ctypes.c_uint64(_ptr(scratch[2])),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(max_slots),
            ctypes.c_uint32(k_spare),
            ctypes.c_uint32(d2d_seed_cap),
            ctypes.c_uint64(0),
        ],
    )
    launch(
        fns["ep8_prefill_d2d_copy"],
        (64, 1, 1),
        (256, 1, 1),
        stream_ptr,
        [
            ctypes.c_uint64(_ptr(stage_w_packed)),
            ctypes.c_uint64(_ptr(vram_w_packed)),
            ctypes.c_uint64(_ptr(scratch[0])),
            ctypes.c_uint64(_ptr(scratch[1])),
            ctypes.c_uint64(_ptr(scratch[2])),
            ctypes.c_uint64(u4_per_expert),
        ],
    )


@_ergo_ep8_prefill_d2d_install_op.register_fake
def _fake_ergo_ep8_prefill_d2d_install_op(
    dep, active_slots, stage_all_e2s, stage_w_packed, vram_w_packed,
    prefill_freq, expert_to_slot, slot_to_expert, slot_stamp, freq_table,
    last_seen, slot_born, lfu_meta, scratch, num_local_experts, max_slots,
    k_spare, d2d_seed_cap,
) -> None:
    return None


@torch.library.custom_op(
    "flare::ergo_ep8_prefill_pass2_start",
    mutates_args=("out_bf16", "scratch", "tok"),
)
def _ergo_ep8_prefill_pass2_start_op(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    w_packed: torch.Tensor,
    stage_w_packed: torch.Tensor | None,
    host_w_packed: torch.Tensor | None,
    active_slots: torch.Tensor | None,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    lut_e4m3: torch.Tensor,
    expert_out_norm: torch.Tensor,
    shared_partial: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    tok: torch.Tensor,
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    hidden: int,
    inter: int,
    mode: str,
    bm: int,
    eps: float,
) -> None:
    """Fork normal-priority pass2_stream from main stream and launch MoE Pass-2 compute."""
    del tok
    dev = hidden_states.device
    fns = load_ep8_functions(dev)
    main_stream = torch.cuda.current_stream(dev)
    pass2_cu, pass2_ext = get_ep8_pass2_stream(dev)
    pass2_ext.wait_stream(main_stream)
    max_r = int(scratch[3].shape[0])
    io_buf = scratch[8]
    sdict = {
        "d_counts": scratch[0],
        "d_offsets": scratch[1],
        "d_total_routes": scratch[2],
        "sorted_tok": scratch[3],
        "sorted_ridx": scratch[4],
        "route_to_pos": scratch[5],
        "tasks": scratch[6],
        "num_tasks": scratch[7],
        "a_up_f8": io_buf.view(torch.uint8).view(-1)[: max_r * hidden].view(max_r, hidden),
        "a_up_f16": io_buf.view(torch.float16),
        "a_up_sc": scratch[9],
        "act_rot_f8": scratch[10].view(torch.uint8),
        "act_rot_f16": scratch[10].view(torch.float16) if scratch[10].dtype == torch.float16 else scratch[10],
        "act_sc": scratch[11],
        "local_down_out": io_buf,
    }
    run_engine_a_bm256_prefill(
        fns,
        int(pass2_cu),
        mode=mode,
        bm=int(bm),
        hidden_states=hidden_states,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        valid_tokens=valid_tokens,
        global_to_local=global_to_local,
        vram_w_packed=w_packed,
        stage_w_packed=stage_w_packed,
        host_w_packed=host_w_packed,
        expert_to_slot=expert_to_slot,
        active_slots=active_slots,
        sc_up=sc_up,
        sc_dn=sc_dn,
        su_up=su_up,
        sv_up=sv_up,
        su_dn=su_dn,
        sv_dn=sv_dn,
        lut_fp16=lut_fp16,
        lut_e4m3=lut_e4m3,
        expert_out_norm=expert_out_norm,
        shared_partial=shared_partial,
        out_bf16=out_bf16,
        scratch=sdict,
        num_global_experts=int(num_global_experts),
        num_local_experts=int(num_local_experts),
        max_slots=int(max_slots),
        hidden=int(hidden),
        inter=int(inter),
        eps=float(eps),
        extra_scale=1.0,
    )


@_ergo_ep8_prefill_pass2_start_op.register_fake
def _fake_ergo_ep8_prefill_pass2_start_op(
    hidden_states, topk_ids, topk_weights, valid_tokens, global_to_local,
    expert_to_slot, w_packed, stage_w_packed, host_w_packed, active_slots, sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn,
    lut_fp16, lut_e4m3, expert_out_norm, shared_partial, out_bf16, scratch, tok,
    num_global_experts, num_local_experts, max_slots, hidden, inter, mode, bm, eps,
) -> None:
    return None


@torch.library.custom_op(
    "flare::ergo_ep8_prefill_pass2_join",
    mutates_args=("out_bf16", "scratch"),
)
def _ergo_ep8_prefill_pass2_join_op(
    out_bf16: torch.Tensor,
    dep: torch.Tensor,
    scratch: list[torch.Tensor],
    tok: torch.Tensor,
) -> None:
    """Join pass2_stream onto main stream after overlapped shared_reduce completes."""
    del dep, scratch, tok
    dev = out_bf16.device
    main_stream = torch.cuda.current_stream(dev)
    _, pass2_ext = get_ep8_pass2_stream(dev)
    main_stream.wait_stream(pass2_ext)


@_ergo_ep8_prefill_pass2_join_op.register_fake
def _fake_ergo_ep8_prefill_pass2_join_op(out_bf16, dep, scratch, tok) -> None:
    return None


@torch.library.custom_op(
    "flare::ergo_ep8_decode",
    mutates_args=("out_bf16", "scratch", "vram_w_packed", "expert_to_slot", "slot_to_expert", "slot_stamp", "lru_clock"),
)
def _ergo_ep8_decode_op(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor,
    active_slots: torch.Tensor | None,
    vram_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor | None,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    expert_out_norm: torch.Tensor,
    expert_to_slot: torch.Tensor | None,
    slot_to_expert: torch.Tensor | None,
    slot_stamp: torch.Tensor | None,
    lru_clock: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    static_hot: int,
    max_slots: int,
    hidden: int,
    inter: int,
    allow_evict: int,
    eps: float,
) -> None:
    """EP8 TFQ5 decode with optional dynamic D-slot cold-expert LRU + fused local RMSNorm finalize.

    Scratch layout:
      [0] d_counts       [E_local] i32
      [1] d_offsets      [E_local] i32
      [2] d_total_routes [1] i32
      [3] sorted_tok     [max_r] i32
      [4] sorted_ridx    [max_r] i32
      [5] route_to_pos   [T*top_k] i32
      [6] tasks          [max_tasks*4] i32
      [7] num_tasks      [1] i32
      [8] act_rot_f16    [max_r, I] f16
      [9] act_sc         [max_r, I/128] f32
     [10] local_down_out [max_r, H] bf16
     [11] sk_up          [ks_up, max_r, I] f32 or [1]
     [12] sk_dn          [ks_dn, max_r, H] f32 or [1]
     [13] miss_cold_idx  [E_local] i32
     [14] miss_dst_slot  [E_local] i32
     [15] num_misses     [1] i32
    """
    dev = hidden_states.device
    fns = load_ep8_functions(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    max_tokens, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])

    # Run dynamic D-slot decode LRU only when there are cold host experts AND D > 0 dynamic slots.
    if (
        host_w_packed is not None
        and expert_to_slot is not None
        and slot_to_expert is not None
        and slot_stamp is not None
        and lru_clock is not None
        and static_hot < num_local_experts
        and max_slots > static_hot
        and allow_evict > 0
    ):
        launch(
            fns["ep8_decode_lru_plan"],
            (1, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(topk_ids)),
                ctypes.c_uint64(_ptr(valid_tokens)),
                ctypes.c_uint64(_ptr(global_to_local)),
                ctypes.c_uint64(_ptr(active_slots)),
                ctypes.c_uint64(_ptr(expert_to_slot)),
                ctypes.c_uint64(_ptr(slot_to_expert)),
                ctypes.c_uint64(_ptr(slot_stamp)),
                ctypes.c_uint64(_ptr(lru_clock)),
                ctypes.c_uint64(_ptr(scratch[13])),
                ctypes.c_uint64(_ptr(scratch[14])),
                ctypes.c_uint64(_ptr(scratch[15])),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(num_global_experts),
                ctypes.c_uint32(num_local_experts),
                ctypes.c_uint32(static_hot),
                ctypes.c_uint32(max_slots),
                ctypes.c_int32(allow_evict),
                ctypes.c_uint64(0),
            ],
        )
        u4_per_expert = int(vram_w_packed.shape[1]) // 4
        launch(
            fns["ep8_decode_lru_gather"],
            (228, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(vram_w_packed)),
                ctypes.c_uint64(_ptr(scratch[13])),
                ctypes.c_uint64(_ptr(scratch[14])),
                ctypes.c_uint64(_ptr(scratch[15])),
                ctypes.c_uint64(u4_per_expert),
            ],
        )

    sdict = {
        "d_counts": scratch[0],
        "d_offsets": scratch[1],
        "d_total_routes": scratch[2],
        "sorted_tok": scratch[3],
        "sorted_ridx": scratch[4],
        "route_to_pos": scratch[5],
        "tasks": scratch[6],
        "num_tasks": scratch[7],
        "act_rot_f16": scratch[8],
        "act_sc": scratch[9],
        "local_down_out": scratch[10],
        "sk_up": scratch[11],
        "sk_dn": scratch[12],
    }
    sched = select_ep8_decode_schedule_safe(max_tokens, hidden, inter)
    run_ep8_decode(
        fns,
        stream_ptr,
        hidden_states=hidden_states,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        valid_tokens=valid_tokens,
        global_to_local=global_to_local,
        vram_w_packed=vram_w_packed,
        host_w_packed=host_w_packed,
        expert_to_slot=expert_to_slot,
        active_slots=active_slots,
        sc_up=sc_up,
        sc_dn=sc_dn,
        su_up=su_up,
        sv_up=sv_up,
        su_dn=su_dn,
        sv_dn=sv_dn,
        lut_fp16=lut_fp16,
        expert_out_norm=expert_out_norm,
        shared_partial=None,
        out_bf16=out_bf16,
        scratch=sdict,
        num_global_experts=int(num_global_experts),
        num_local_experts=int(num_local_experts),
        max_slots=int(max_slots),
        hidden=int(hidden),
        inter=int(inter),
        schedule=sched,
        eps=float(eps),
        extra_scale=1.0,
    )


@_ergo_ep8_decode_op.register_fake
def _fake_ergo_ep8_decode_op(
    hidden_states, topk_ids, topk_weights, valid_tokens, global_to_local, active_slots,
    vram_w_packed, host_w_packed, sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn,
    lut_fp16, expert_out_norm, expert_to_slot, slot_to_expert, slot_stamp, lru_clock,
    out_bf16, scratch, num_global_experts, num_local_experts, static_hot, max_slots,
    hidden, inter, allow_evict, eps,
) -> None:
    return None


@torch.library.custom_op(
    "flare::ergo_ep8_decode_parallax",
    mutates_args=(
        "vram_w_packed",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "freq_table",
        "last_seen",
        "slot_born",
        "cooldown",
        "lfu_meta",
        "layer_epoch",
        "out_bf16",
        "scratch",
    ),
)
def _ergo_ep8_decode_parallax_op(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    global_to_local: torch.Tensor,
    active_slots: torch.Tensor | None,
    vram_w_packed: torch.Tensor,
    host_w_packed: torch.Tensor,
    sc_up: torch.Tensor,
    sc_dn: torch.Tensor,
    su_up: torch.Tensor,
    sv_up: torch.Tensor,
    su_dn: torch.Tensor,
    sv_dn: torch.Tensor,
    lut_fp16: torch.Tensor,
    expert_out_norm: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    freq_table: torch.Tensor,
    last_seen: torch.Tensor,
    slot_born: torch.Tensor,
    cooldown: torch.Tensor,
    lfu_meta: torch.Tensor,
    layer_epoch: torch.Tensor,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    hidden: int,
    inter: int,
    k_spare: int,
    max_promote: int,
    reset_window: int,
    cooldown_steps: int,
    min_tenure: int,
    admit_threshold: int,
    eps: float,
) -> None:
    """Wave-7C/v7 Async Exact-32 TinyLFU decode with Dekker Epoch-RCU & strict H2D-vs-P2P isolation."""
    dev = hidden_states.device
    fns = load_ep8_functions(dev)
    main_stream = torch.cuda.current_stream(dev)
    main_ptr = int(main_stream.cuda_stream)
    max_tokens, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    u4_per_expert = int(vram_w_packed.shape[1]) // 4

    # 1. Exact-32 TinyLFU plan + Dekker Half 1 on main_stream (<2 us)
    launch(
        fns["ep8_parallax_lfu_plan"],
        (1, 1, 1),
        (256, 1, 1),
        main_ptr,
        [
            ctypes.c_uint64(_ptr(topk_ids)),
            ctypes.c_uint64(_ptr(valid_tokens)),
            ctypes.c_uint64(_ptr(global_to_local)),
            ctypes.c_uint64(_ptr(active_slots)),
            ctypes.c_uint64(_ptr(expert_to_slot)),
            ctypes.c_uint64(_ptr(slot_to_expert)),
            ctypes.c_uint64(_ptr(slot_stamp)),
            ctypes.c_uint64(_ptr(freq_table)),
            ctypes.c_uint64(_ptr(last_seen)),
            ctypes.c_uint64(_ptr(slot_born)),
            ctypes.c_uint64(_ptr(cooldown)),
            ctypes.c_uint64(_ptr(lfu_meta)),
            ctypes.c_uint64(_ptr(layer_epoch)),
            ctypes.c_uint64(_ptr(scratch[13])),  # promote_src
            ctypes.c_uint64(_ptr(scratch[14])),  # promote_dst
            ctypes.c_uint64(_ptr(scratch[16])),  # promote_vic_e
            ctypes.c_uint64(_ptr(scratch[17])),  # promote_vic_s
            ctypes.c_uint64(_ptr(scratch[15])),  # num_promote
            ctypes.c_uint32(max_tokens),
            ctypes.c_uint32(top_k),
            ctypes.c_uint32(num_global_experts),
            ctypes.c_uint32(num_local_experts),
            ctypes.c_uint32(max_slots),
            ctypes.c_uint32(k_spare),
            ctypes.c_uint32(max_promote),
            ctypes.c_uint32(reset_window),
            ctypes.c_uint32(cooldown_steps),
            ctypes.c_uint32(min_tenure),
            ctypes.c_uint32(admit_threshold),
            ctypes.c_uint64(0),
        ],
    )

    # 2. Fork high-priority copy_stream for async H2D into disjoint spare slot STRICTLY during MoE compute!
    copy_cu, copy_ext = get_ep8_copy_stream(dev)
    copy_ext.wait_stream(main_stream)
    mover_ctas = 4 if max_tokens <= 18 else (2 if max_tokens <= 72 else 1)
    if max_promote > 0:
        launch(
            fns["ep8_parallax_async_sm_copy_cs"],
            (mover_ctas, 1, 1),
            (256, 1, 1),
            int(copy_cu),
            [
                ctypes.c_uint64(_ptr(host_w_packed)),
                ctypes.c_uint64(_ptr(vram_w_packed)),
                ctypes.c_uint64(_ptr(scratch[13])),
                ctypes.c_uint64(_ptr(scratch[14])),
                ctypes.c_uint64(_ptr(scratch[15])),
                ctypes.c_uint64(u4_per_expert),
            ],
        )

    # 3. Execute MoE decode on main_stream (reads pre-swap resident slots + host_W misses; disjoint from spare!)
    sdict = {
        "d_counts": scratch[0],
        "d_offsets": scratch[1],
        "d_total_routes": scratch[2],
        "sorted_tok": scratch[3],
        "sorted_ridx": scratch[4],
        "route_to_pos": scratch[5],
        "tasks": scratch[6],
        "num_tasks": scratch[7],
        "act_rot_f16": scratch[8],
        "act_sc": scratch[9],
        "local_down_out": scratch[10],
        "sk_up": scratch[11],
        "sk_dn": scratch[12],
    }
    sched = select_ep8_decode_schedule_safe(max_tokens, hidden, inter)
    run_ep8_decode(
        fns,
        main_ptr,
        hidden_states=hidden_states,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        valid_tokens=valid_tokens,
        global_to_local=global_to_local,
        vram_w_packed=vram_w_packed,
        host_w_packed=host_w_packed,
        expert_to_slot=expert_to_slot,
        active_slots=active_slots,
        sc_up=sc_up,
        sc_dn=sc_dn,
        su_up=su_up,
        sv_up=sv_up,
        su_dn=su_dn,
        sv_dn=sv_dn,
        lut_fp16=lut_fp16,
        expert_out_norm=expert_out_norm,
        shared_partial=None,
        out_bf16=out_bf16,
        scratch=sdict,
        num_global_experts=int(num_global_experts),
        num_local_experts=int(num_local_experts),
        max_slots=int(max_slots),
        hidden=int(hidden),
        inter=int(inter),
        schedule=sched,
        eps=float(eps),
        extra_scale=1.0,
    )

    # 4. Dekker layer exit on main_stream -> copy_stream waits MoE done -> Dekker commit -> main_stream joins BEFORE P2P!
    launch(
        fns["ep8_parallax_layer_exit"],
        (1, 1, 1),
        (32, 1, 1),
        main_ptr,
        [ctypes.c_uint64(_ptr(layer_epoch))],
    )
    if max_promote > 0:
        copy_ext.wait_stream(main_stream)
        launch(
            fns["ep8_parallax_dekker_commit"],
            (1, 1, 1),
            (32, 1, 1),
            int(copy_cu),
            [
                ctypes.c_uint64(_ptr(active_slots)),
                ctypes.c_uint64(_ptr(expert_to_slot)),
                ctypes.c_uint64(_ptr(slot_to_expert)),
                ctypes.c_uint64(_ptr(slot_stamp)),
                ctypes.c_uint64(_ptr(last_seen)),
                ctypes.c_uint64(_ptr(slot_born)),
                ctypes.c_uint64(_ptr(cooldown)),
                ctypes.c_uint64(_ptr(lfu_meta)),
                ctypes.c_uint64(_ptr(layer_epoch)),
                ctypes.c_uint64(_ptr(scratch[13])),
                ctypes.c_uint64(_ptr(scratch[14])),
                ctypes.c_uint64(_ptr(scratch[16])),
                ctypes.c_uint64(_ptr(scratch[17])),
                ctypes.c_uint64(_ptr(scratch[15])),
                ctypes.c_uint32(num_local_experts),
                ctypes.c_uint32(max_slots),
            ],
        )
        main_stream.wait_stream(copy_ext)


@_ergo_ep8_decode_parallax_op.register_fake
def _fake_ergo_ep8_decode_parallax_op(
    hidden_states, topk_ids, topk_weights, valid_tokens, global_to_local, active_slots,
    vram_w_packed, host_w_packed, sc_up, sc_dn, su_up, sv_up, su_dn, sv_dn,
    lut_fp16, expert_out_norm, expert_to_slot, slot_to_expert, slot_stamp,
    freq_table, last_seen, slot_born, cooldown, lfu_meta, layer_epoch,
    out_bf16, scratch, num_global_experts, num_local_experts, max_slots,
    hidden, inter, k_spare, max_promote, reset_window, cooldown_steps,
    min_tenure, admit_threshold, eps,
) -> None:
    return None


class PreparedTfq5Ep8RoutedExperts:
    """Wave-5 EP8 routed-experts module (Engine A-v3 prefill + split-half CE overlap + dynamic decode LRU)."""

    def __init__(
        self,
        source: torch.Tensor,
        experts,
        expert_output_norm: torch.Tensor,
        ids: torch.Tensor,
        *,
        eps: float = ERGO_RMS_EPS,
    ):
        device = source.device
        # Eagerly load cubin and create dedicated non-pooled CE copy stream BEFORE graph capture.
        load_ep8_functions(device)
        get_ep8_copy_stream(device)
        self.experts = experts
        self.expert_output_norm = expert_output_norm
        self.device = device
        self.max_tokens = int(source.shape[0])
        self.top_k = int(ids.shape[1])
        self.eps = float(eps)
        self.use_prefill_engine = self.max_tokens > 256
        self.prefill_mode = resolve_ep8_prefill_mode()
        raw_bm = os.environ.get("FLARE_ERGO_EP8_PREFILL_BM", "").strip()
        if raw_bm in ("256", "320") and self.prefill_mode in ("fp8", "f16acc"):
            self.prefill_bm = int(raw_bm)
        elif self.prefill_mode in ("fp8", "f16acc") and self.max_tokens >= 2048:
            self.prefill_bm = 320
        else:
            self.prefill_bm = 256

        no_evict_min = int(os.environ.get("FLARE_ERGO_TFQ5_NO_EVICT_MIN_TOKENS", "96") or "96")
        if self.max_tokens >= no_evict_min and no_evict_min > 0:
            raw_pe = os.environ.get("FLARE_ERGO_TFQ5_PREFILL_EVICT", "2").strip()
            self.allow_evict = int(raw_pe) if raw_pe else 2
        else:
            self.allow_evict = 1
        from .tfq5_weights import is_ep8_d2d_install_enabled, is_ep8_parallax_lfu_enabled, resolve_ep8_k_spare

        self.parallax_lfu = bool(
            is_ep8_parallax_lfu_enabled()
            and int(experts.static_hot) == 0
            and experts.host_w_packed is not None
            and getattr(experts, "freq_table", None) is not None
        )
        self.d2d_install = bool(is_ep8_d2d_install_enabled() and self.parallax_lfu)
        self.k_spare = resolve_ep8_k_spare(int(experts.max_slots)) if self.parallax_lfu else 0
        self.lfu_max_promote = int(os.environ.get("FLARE_ERGO_EP8_LFU_MAX_PROMOTE", "1") or "1")
        self.lfu_reset_window = int(os.environ.get("FLARE_ERGO_EP8_LFU_RESET_WINDOW", "1024") or "1024")
        self.lfu_cooldown = int(os.environ.get("FLARE_ERGO_EP8_LFU_COOLDOWN", "4") or "4")
        self.lfu_min_tenure = int(os.environ.get("FLARE_ERGO_EP8_LFU_MIN_TENURE", "2") or "2")
        self.lfu_admit_threshold = int(os.environ.get("FLARE_ERGO_EP8_LFU_ADMIT_THRESHOLD", "2") or "2")
        self.d2d_seed_cap = int(os.environ.get("FLARE_ERGO_EP8_D2D_SEED_CAP", "16") or "16")
        self.plan = None

    def _alloc_prefill_scratch(self, num_local_experts: int) -> list[torch.Tensor]:
        ex = self.experts
        full_r = self.max_tokens * self.top_k
        cap_mult = int(os.environ.get("FLARE_ERGO_EP8_PREFILL_ROUTE_CAP_MULT", "4") or "0")
        if cap_mult > 0 and self.max_tokens >= 4096 and ex.num_global_experts >= 8 * max(1, num_local_experts):
            max_r = min(full_r, self.max_tokens * cap_mult + 512)
        else:
            max_r = full_r
        max_tasks = min(num_local_experts + max_r // self.prefill_bm, max_r)
        n_br_up = ex.inter // 128
        n_bc_up = ex.hidden // 128
        act_dtype = torch.uint8 if self.prefill_mode in ("fp8", "f16acc") else torch.float16
        return [
            torch.empty((num_local_experts,), dtype=torch.int32, device=self.device),
            torch.empty((num_local_experts,), dtype=torch.int32, device=self.device),
            torch.empty((1,), dtype=torch.int32, device=self.device),
            torch.empty((max_r,), dtype=torch.int32, device=self.device),
            torch.empty((max_r,), dtype=torch.int32, device=self.device),
            torch.empty((self.max_tokens * self.top_k,), dtype=torch.int32, device=self.device),
            torch.empty((max_tasks * 4,), dtype=torch.int32, device=self.device),
            torch.empty((1,), dtype=torch.int32, device=self.device),
            torch.empty((max_r, ex.hidden), dtype=torch.bfloat16, device=self.device),
            torch.empty((max_r, n_bc_up), dtype=torch.float32, device=self.device),
            torch.empty((max_r, ex.inter), dtype=act_dtype, device=self.device),
            torch.empty((max_r, n_br_up), dtype=torch.float32, device=self.device),
        ]

    def _alloc_decode_scratch(self) -> list[torch.Tensor]:
        ex = self.experts
        max_r = self.max_tokens * self.top_k
        max_tasks = min(ex.num_local_experts + max_r // 16, max_r)
        n_br_up = ex.inter // 128
        _, u_ks, _, d_ks = select_ep8_decode_schedule_safe(self.max_tokens, ex.hidden, ex.inter)
        return [
            torch.empty((ex.num_local_experts,), dtype=torch.int32, device=self.device),
            torch.empty((ex.num_local_experts,), dtype=torch.int32, device=self.device),
            torch.empty((1,), dtype=torch.int32, device=self.device),
            torch.empty((max_r,), dtype=torch.int32, device=self.device),
            torch.empty((max_r,), dtype=torch.int32, device=self.device),
            torch.empty((self.max_tokens * self.top_k,), dtype=torch.int32, device=self.device),
            torch.empty((max_tasks * 4,), dtype=torch.int32, device=self.device),
            torch.empty((1,), dtype=torch.int32, device=self.device),
            torch.empty((max_r, ex.inter), dtype=torch.float16, device=self.device),
            torch.empty((max_r, n_br_up), dtype=torch.float32, device=self.device),
            torch.empty((max_r, ex.hidden), dtype=torch.bfloat16, device=self.device),
            torch.empty((u_ks, max_r, ex.inter), dtype=torch.float32, device=self.device) if u_ks > 1 else torch.empty((1,), dtype=torch.float32, device=self.device),
            torch.empty((d_ks, max_r, ex.hidden), dtype=torch.float32, device=self.device) if d_ks > 1 else torch.empty((1,), dtype=torch.float32, device=self.device),
            torch.empty((ex.num_local_experts,), dtype=torch.int32, device=self.device),
            torch.empty((ex.num_local_experts,), dtype=torch.int32, device=self.device),
            torch.empty((1,), dtype=torch.int32, device=self.device),
            torch.empty((ex.num_local_experts,), dtype=torch.int32, device=self.device),
            torch.empty((ex.num_local_experts,), dtype=torch.int32, device=self.device),
        ]

    @property
    def is_dynamic_lru(self) -> bool:
        ex = self.experts
        return (
            int(ex.static_hot) == 0
            and int(ex.max_slots) < int(ex.num_local_experts)
            and ex.host_w_packed is not None
        )

    @property
    def has_cold_prefetch(self) -> bool:
        ex = self.experts
        if not self.use_prefill_engine or ex.host_w_packed is None:
            return False
        if int(ex.static_hot) == 0:
            return int(ex.max_slots) < int(ex.num_local_experts)
        return int(ex.cold_experts) > 0

    def _dyn_stage_cap(self, stage_buf: torch.Tensor | None = None) -> int:
        ex = self.experts
        need = min(int(ex.num_local_experts), int(ex.num_local_experts - ex.max_slots + self.k_spare))
        if stage_buf is not None:
            return min(need, int(stage_buf.shape[0]))
        return need

    def _dyn_half_a_cap(self, stage_buf: torch.Tensor | None = None) -> int:
        stage_cap = self._dyn_stage_cap(stage_buf)
        raw = os.environ.get("FLARE_ERGO_EP8_PREFILL_HALF_A", "").strip()
        if raw:
            return max(0, min(stage_cap, int(raw)))
        return min(stage_cap, max(1, (stage_cap * 3 + 5) // 10))

    def _dyn_copy_ctas(self) -> int:
        raw = os.environ.get("FLARE_ERGO_EP8_PREFILL_COPY_CTAS", "8").strip()
        return max(1, min(64, int(raw) if raw else 8))

    def start_dyn_prefetch_all(
        self,
        dep: torch.Tensor,
        stage_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plan dynamic LRU and H2D-copy ALL cold experts into stage_buf in Window A (zero P2P overlap)."""
        ex = self.experts
        stage_cap = self._dyn_stage_cap(stage_buf)
        plan_buf = torch.empty((EP8_PLAN_BUF_INTS,), dtype=torch.int32, device=self.device)
        tok = torch.empty((1,), dtype=torch.int32, device=self.device)
        _ergo_ep8_dyn_prefetch_plan_and_start_a_op(
            dep,
            ex.global_to_local,
            ex.active_slots,
            ex.vram_w_packed,
            ex.host_w_packed,
            ex.expert_to_slot,
            ex.slot_to_expert,
            ex.slot_stamp,
            ex.lru_clock,
            stage_buf,
            plan_buf,
            tok,
            ex.num_global_experts,
            ex.num_local_experts,
            ex.max_slots,
            stage_cap,
            stage_cap,
            self._dyn_copy_ctas(),
            self.k_spare,
        )
        return plan_buf, tok

    def accum_prefill_freq(
        self,
        ids: torch.Tensor,
        valid_tokens: torch.Tensor | None,
        *,
        reset: bool = False,
    ) -> None:
        if not self.d2d_install or self.experts.prefill_freq is None:
            return
        ex = self.experts
        _ergo_ep8_prefill_accum_freq_op(
            ids,
            valid_tokens,
            ex.global_to_local,
            ex.prefill_freq,
            ex.num_global_experts,
            ex.num_local_experts,
            1 if reset else 0,
        )

    def run_d2d_install(
        self,
        dep: torch.Tensor,
        *,
        stage_buf: torch.Tensor,
        dyn_plan_buf: torch.Tensor,
    ) -> None:
        if not self.d2d_install or self.experts.prefill_freq is None:
            return
        ex = self.experts
        E_l = int(ex.num_local_experts)
        stage_cap = self._dyn_stage_cap(stage_buf)
        stage_all_e2s = dyn_plan_buf[EP8_PLAN_ALL_E2S_OFF : EP8_PLAN_ALL_E2S_OFF + E_l]
        d2d_scratch = [
            torch.empty((E_l,), dtype=torch.int32, device=self.device),
            torch.empty((E_l,), dtype=torch.int32, device=self.device),
            torch.empty((1,), dtype=torch.int32, device=self.device),
        ]
        _ergo_ep8_prefill_d2d_install_op(
            dep,
            ex.active_slots,
            stage_all_e2s,
            stage_buf[:stage_cap],
            ex.vram_w_packed,
            ex.prefill_freq,
            ex.expert_to_slot,
            ex.slot_to_expert,
            ex.slot_stamp,
            ex.freq_table,
            ex.last_seen,
            ex.slot_born,
            ex.lfu_meta,
            d2d_scratch,
            E_l,
            int(ex.max_slots),
            int(self.k_spare),
            int(self.d2d_seed_cap),
        )

    def run_single_pass_all(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        valid_tokens: torch.Tensor | None,
        *,
        stage_buf: torch.Tensor,
        dyn_plan_buf: torch.Tensor,
        accum_freq: bool = False,
    ) -> torch.Tensor:
        """Elastic-safe single-pass 32-expert MoE: VRAM + stage_buf + host_w_packed overflow."""
        ex = self.experts
        E_l = int(ex.num_local_experts)
        E_g = int(ex.num_global_experts)
        S = int(ex.max_slots)
        stage_cap = self._dyn_stage_cap(stage_buf)
        all_e2s = dyn_plan_buf[EP8_PLAN_ALL_E2S_OFF : EP8_PLAN_ALL_E2S_OFF + E_l]
        if accum_freq:
            self.accum_prefill_freq(ids, valid_tokens, reset=False)
        out = torch.empty((self.max_tokens, ex.hidden), dtype=torch.bfloat16, device=self.device)
        scratch = self._alloc_prefill_scratch(E_l)
        _ergo_ep8_prefill_single_pass_op(
            hidden, ids, weights, valid_tokens, ex.global_to_local, all_e2s,
            ex.vram_w_packed, stage_buf[:stage_cap], ex.host_w_packed, ex.active_slots,
            ex.sc_up, ex.sc_dn, ex.su_up, ex.sv_up, ex.su_dn, ex.sv_dn,
            ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm, out, scratch,
            E_g, E_l, S, ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
        )
        return out

    def start_dyn_prefetch_a(
        self,
        dep: torch.Tensor,
        stage_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ex = self.experts
        stage_cap = self._dyn_stage_cap(stage_buf)
        half_a = self._dyn_half_a_cap(stage_buf)
        plan_buf = torch.empty((EP8_PLAN_BUF_INTS,), dtype=torch.int32, device=self.device)
        tok = torch.empty((1,), dtype=torch.int32, device=self.device)
        _ergo_ep8_dyn_prefetch_plan_and_start_a_op(
            dep,
            ex.global_to_local,
            ex.active_slots,
            ex.vram_w_packed,
            ex.host_w_packed,
            ex.expert_to_slot,
            ex.slot_to_expert,
            ex.slot_stamp,
            ex.lru_clock,
            stage_buf,
            plan_buf,
            tok,
            ex.num_global_experts,
            ex.num_local_experts,
            ex.max_slots,
            stage_cap,
            half_a,
            self._dyn_copy_ctas(),
            self.k_spare,
        )
        return plan_buf, tok

    def start_dyn_prefetch_b(
        self,
        dep: torch.Tensor,
        stage_buf: torch.Tensor,
        plan_buf: torch.Tensor,
    ) -> torch.Tensor:
        ex = self.experts
        tok = torch.empty((1,), dtype=torch.int32, device=self.device)
        u4_per_expert = int(ex.vram_w_packed.shape[1]) // 4
        _ergo_ep8_dyn_prefetch_start_b_op(
            dep,
            ex.host_w_packed,
            stage_buf,
            plan_buf,
            tok,
            u4_per_expert,
            self._dyn_copy_ctas(),
        )
        return tok

    def split_prefetch_ranges(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return ((off_a, bytes_a), (off_b, bytes_b)) splitting cold experts across Attn + Pass-1."""
        ex = self.experts
        cold = int(ex.cold_experts)
        if cold <= 0:
            return ((0, 0), (0, 0))
        slab_bytes = int(ex.vram_w_packed.shape[1]) * 4
        raw = os.environ.get("FLARE_ERGO_EP8_PREFILL_HALF_A", "").strip()
        half_a = max(0, min(cold, int(raw))) if raw else max(1, (cold * 3 + 5) // 10)
        half_b = cold - half_a
        return ((0, half_a * slab_bytes), (half_a * slab_bytes, half_b * slab_bytes))

    def run_pass1(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        valid_tokens: torch.Tensor | None = None,
        *,
        dyn_plan_buf: torch.Tensor | None = None,
        accum_freq: bool = False,
    ) -> torch.Tensor:
        ex = self.experts
        routed_hot = torch.empty((self.max_tokens, ex.hidden), dtype=torch.bfloat16, device=self.device)
        if self.is_dynamic_lru:
            if dyn_plan_buf is None:
                raise RuntimeError("EP8 dynamic LRU prefill requires dyn_plan_buf")
            if accum_freq:
                self.accum_prefill_freq(ids, valid_tokens, reset=False)
            E_l = int(ex.num_local_experts)
            E_g = int(ex.num_global_experts)
            S = int(ex.max_slots)
            pass1_g2l = dyn_plan_buf[:E_g]
            pass1_e2s = dyn_plan_buf[EP8_PLAN_PASS1_E2S_OFF : EP8_PLAN_PASS1_E2S_OFF + E_l]
            scratch_hot = self._alloc_prefill_scratch(E_l)
            _ergo_ep8_prefill_pass_op(
                hidden, ids, weights, valid_tokens, pass1_g2l, pass1_e2s,
                ex.vram_w_packed, None, ex.host_w_packed, ex.active_slots,
                ex.sc_up, ex.sc_dn, ex.su_up, ex.sv_up, ex.su_dn, ex.sv_dn,
                ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm, None, routed_hot, scratch_hot,
                E_g, E_l, S, ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
            )
            return routed_hot
        R = int(ex.static_hot)
        scratch_hot = self._alloc_prefill_scratch(R)
        _ergo_ep8_prefill_pass_op(
            hidden, ids, weights, valid_tokens, ex.g2l_resident, None,
            ex.vram_w_packed[:R], None, None, None,
            ex.sc_up[:R], ex.sc_dn[:R], ex.su_up[:R], ex.sv_up[:R], ex.su_dn[:R], ex.sv_dn[:R],
            ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm[:R], None, routed_hot, scratch_hot,
            ex.num_global_experts, R, R, ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
        )
        return routed_hot

    def run_pass2_sync(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        valid_tokens: torch.Tensor | None,
        routed_hot: torch.Tensor,
        *,
        stage_buf: torch.Tensor,
        dyn_plan_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run MoE Pass-2 synchronously on main_stream (overlaps high-priority ar_stream shared_reduce)."""
        ex = self.experts
        out = torch.empty((self.max_tokens, ex.hidden), dtype=torch.bfloat16, device=self.device)
        if self.is_dynamic_lru:
            if dyn_plan_buf is None:
                raise RuntimeError("EP8 dynamic LRU prefill requires dyn_plan_buf")
            E_l = int(ex.num_local_experts)
            E_g = int(ex.num_global_experts)
            S = int(ex.max_slots)
            stage_cap = self._dyn_stage_cap(stage_buf)
            pass2_g2l = dyn_plan_buf[256 : 256 + E_g]
            pass2_e2s = dyn_plan_buf[EP8_PLAN_PASS2_E2S_OFF : EP8_PLAN_PASS2_E2S_OFF + E_l]
            scratch_cold = self._alloc_prefill_scratch(E_l)
            # pass2_e2s uses slot <= -2 -> stage_buf AND slot == -1 -> host_w_packed (Elastic-safe!)
            _ergo_ep8_prefill_pass_op(
                hidden, ids, weights, valid_tokens, pass2_g2l, pass2_e2s,
                ex.vram_w_packed, stage_buf[:stage_cap], ex.host_w_packed, ex.active_slots,
                ex.sc_up, ex.sc_dn, ex.su_up, ex.sv_up, ex.su_dn, ex.sv_dn,
                ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm, routed_hot, out, scratch_cold,
                E_g, E_l, S, ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
            )
            return out
        R = int(ex.static_hot)
        C = int(ex.cold_experts)
        scratch_cold = self._alloc_prefill_scratch(C)
        _ergo_ep8_prefill_pass_op(
            hidden, ids, weights, valid_tokens, ex.g2l_cold, None,
            stage_buf[:C], None, None, None,
            ex.sc_up[R:], ex.sc_dn[R:], ex.su_up[R:], ex.sv_up[R:], ex.su_dn[R:], ex.sv_dn[R:],
            ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm[R:], routed_hot, out, scratch_cold,
            ex.num_global_experts, C, C, ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
        )
        return out

    def start_pass2(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        valid_tokens: torch.Tensor | None,
        routed_hot: torch.Tensor,
        *,
        stage_buf: torch.Tensor,
        dyn_plan_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        ex = self.experts
        out = torch.empty((self.max_tokens, ex.hidden), dtype=torch.bfloat16, device=self.device)
        tok = torch.empty((1,), dtype=torch.int8, device=self.device)
        if self.is_dynamic_lru:
            if dyn_plan_buf is None:
                raise RuntimeError("EP8 dynamic LRU prefill requires dyn_plan_buf")
            E_l = int(ex.num_local_experts)
            E_g = int(ex.num_global_experts)
            S = int(ex.max_slots)
            stage_cap = self._dyn_stage_cap(stage_buf)
            pass2_g2l = dyn_plan_buf[256 : 256 + E_g]
            pass2_e2s = dyn_plan_buf[EP8_PLAN_PASS2_E2S_OFF : EP8_PLAN_PASS2_E2S_OFF + E_l]
            scratch_cold = self._alloc_prefill_scratch(E_l)
            _ergo_ep8_prefill_pass2_start_op(
                hidden, ids, weights, valid_tokens, pass2_g2l, pass2_e2s,
                ex.vram_w_packed, stage_buf[:stage_cap], ex.host_w_packed, ex.active_slots,
                ex.sc_up, ex.sc_dn, ex.su_up, ex.sv_up, ex.su_dn, ex.sv_dn,
                ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm, routed_hot, out, scratch_cold, tok,
                E_g, E_l, S, ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
            )
            return out, scratch_cold, tok
        R = int(ex.static_hot)
        C = int(ex.cold_experts)
        scratch_cold = self._alloc_prefill_scratch(C)
        _ergo_ep8_prefill_pass2_start_op(
            hidden, ids, weights, valid_tokens, ex.g2l_cold, None,
            stage_buf[:C], None, None, None,
            ex.sc_up[R:], ex.sc_dn[R:], ex.su_up[R:], ex.sv_up[R:], ex.su_dn[R:], ex.sv_dn[R:],
            ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm[R:], routed_hot, out, scratch_cold, tok,
            ex.num_global_experts, C, C, ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
        )
        return out, scratch_cold, tok

    def join_pass2(
        self,
        out: torch.Tensor,
        dep: torch.Tensor,
        scratch_cold: list[torch.Tensor],
        tok: torch.Tensor,
    ) -> None:
        _ergo_ep8_prefill_pass2_join_op(out, dep, scratch_cold, tok)

    def __call__(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        valid_tokens: torch.Tensor | None = None,
        *,
        stage_buf: torch.Tensor | None = None,
        prefetch_tok_b: torch.Tensor | None = None,
        dyn_plan_buf: torch.Tensor | None = None,
        accum_freq: bool = False,
    ) -> torch.Tensor:
        ex = self.experts
        out = torch.empty((self.max_tokens, ex.hidden), dtype=torch.bfloat16, device=self.device)

        if not self.use_prefill_engine:
            scratch = self._alloc_decode_scratch()
            if self.parallax_lfu:
                # Non-polluting prefill / large-verify guard: disable decode promotions when allow_evict == 0
                eff_max_promote = self.lfu_max_promote if self.allow_evict > 0 else 0
                _ergo_ep8_decode_parallax_op(
                    hidden,
                    ids,
                    weights,
                    valid_tokens,
                    ex.global_to_local,
                    ex.active_slots,
                    ex.vram_w_packed,
                    ex.host_w_packed,
                    ex.sc_up,
                    ex.sc_dn,
                    ex.su_up,
                    ex.sv_up,
                    ex.su_dn,
                    ex.sv_dn,
                    ex.lut_fp16,
                    self.expert_output_norm,
                    ex.expert_to_slot,
                    ex.slot_to_expert,
                    ex.slot_stamp,
                    ex.freq_table,
                    ex.last_seen,
                    ex.slot_born,
                    ex.cooldown,
                    ex.lfu_meta,
                    ex.layer_epoch,
                    out,
                    scratch,
                    ex.num_global_experts,
                    ex.num_local_experts,
                    ex.max_slots,
                    ex.hidden,
                    ex.inter,
                    self.k_spare,
                    eff_max_promote,
                    self.lfu_reset_window,
                    self.lfu_cooldown,
                    self.lfu_min_tenure,
                    self.lfu_admit_threshold,
                    self.eps,
                )
                return out
            _ergo_ep8_decode_op(
                hidden,
                ids,
                weights,
                valid_tokens,
                ex.global_to_local,
                ex.active_slots,
                ex.vram_w_packed,
                ex.host_w_packed,
                ex.sc_up,
                ex.sc_dn,
                ex.su_up,
                ex.sv_up,
                ex.su_dn,
                ex.sv_dn,
                ex.lut_fp16,
                self.expert_output_norm,
                ex.expert_to_slot,
                ex.slot_to_expert,
                ex.slot_stamp,
                ex.lru_clock,
                out,
                scratch,
                ex.num_global_experts,
                ex.num_local_experts,
                ex.static_hot,
                ex.max_slots,
                ex.hidden,
                ex.inter,
                self.allow_evict,
                self.eps,
            )
            return out

        # Prefill path (T > 256):
        if ex.host_w_packed is None or (int(ex.static_hot) > 0 and ex.cold_experts == 0) or (
            int(ex.static_hot) == 0 and int(ex.max_slots) >= int(ex.num_local_experts)
        ):
            scratch = self._alloc_prefill_scratch(ex.num_local_experts)
            _ergo_ep8_prefill_pass_op(
                hidden, ids, weights, valid_tokens, ex.global_to_local, None,
                ex.vram_w_packed, None, None, None,
                ex.sc_up, ex.sc_dn, ex.su_up, ex.sv_up, ex.su_dn, ex.sv_dn,
                ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm, None, out, scratch,
                ex.num_global_experts, ex.num_local_experts, ex.num_local_experts,
                ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
            )
            return out

        if stage_buf is None:
            raise RuntimeError("EP8 prefill with cold experts requires stage_buf")

        if self.is_dynamic_lru:
            if dyn_plan_buf is None:
                raise RuntimeError("EP8 dynamic LRU prefill requires dyn_plan_buf")
            if accum_freq:
                self.accum_prefill_freq(ids, valid_tokens, reset=False)
            E_l = int(ex.num_local_experts)
            E_g = int(ex.num_global_experts)
            S = int(ex.max_slots)
            stage_cap = self._dyn_stage_cap(stage_buf)
            pass1_g2l = dyn_plan_buf[:E_g]
            pass2_g2l = dyn_plan_buf[256 : 256 + E_g]
            pass1_e2s = dyn_plan_buf[EP8_PLAN_PASS1_E2S_OFF : EP8_PLAN_PASS1_E2S_OFF + E_l]
            pass2_e2s = dyn_plan_buf[EP8_PLAN_PASS2_E2S_OFF : EP8_PLAN_PASS2_E2S_OFF + E_l]

            routed_hot = torch.empty((self.max_tokens, ex.hidden), dtype=torch.bfloat16, device=self.device)
            scratch_hot = self._alloc_prefill_scratch(E_l)
            _ergo_ep8_prefill_pass_op(
                hidden, ids, weights, valid_tokens, pass1_g2l, pass1_e2s,
                ex.vram_w_packed, None, ex.host_w_packed, ex.active_slots,
                ex.sc_up, ex.sc_dn, ex.su_up, ex.sv_up, ex.su_dn, ex.sv_dn,
                ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm, None, routed_hot, scratch_hot,
                E_g, E_l, S, ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
            )
            del scratch_hot

            if prefetch_tok_b is not None:
                ep8_ce_prefetch_join(routed_hot, prefetch_tok_b, stage_buf)

            scratch_cold = self._alloc_prefill_scratch(E_l)
            _ergo_ep8_prefill_pass_op(
                hidden, ids, weights, valid_tokens, pass2_g2l, pass2_e2s,
                ex.vram_w_packed, stage_buf[:stage_cap], ex.host_w_packed, ex.active_slots,
                ex.sc_up, ex.sc_dn, ex.su_up, ex.sv_up, ex.su_dn, ex.sv_dn,
                ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm, routed_hot, out, scratch_cold,
                E_g, E_l, S, ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
            )
            return out

        R = int(ex.static_hot)
        C = int(ex.cold_experts)
        routed_hot = torch.empty((self.max_tokens, ex.hidden), dtype=torch.bfloat16, device=self.device)
        scratch_hot = self._alloc_prefill_scratch(R)
        _ergo_ep8_prefill_pass_op(
            hidden, ids, weights, valid_tokens, ex.g2l_resident, None,
            ex.vram_w_packed[:R], None, None, None,
            ex.sc_up[:R], ex.sc_dn[:R], ex.su_up[:R], ex.sv_up[:R], ex.su_dn[:R], ex.sv_dn[:R],
            ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm[:R], None, routed_hot, scratch_hot,
            ex.num_global_experts, R, R, ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
        )
        del scratch_hot

        if prefetch_tok_b is not None:
            ep8_ce_prefetch_join(routed_hot, prefetch_tok_b, stage_buf)

        scratch_cold = self._alloc_prefill_scratch(C)
        _ergo_ep8_prefill_pass_op(
            hidden, ids, weights, valid_tokens, ex.g2l_cold, None,
            stage_buf[:C], None, None, None,
            ex.sc_up[R:], ex.sc_dn[R:], ex.su_up[R:], ex.sv_up[R:], ex.su_dn[R:], ex.sv_dn[R:],
            ex.lut_fp16, ex.lut_e4m3, self.expert_output_norm[R:], routed_hot, out, scratch_cold,
            ex.num_global_experts, C, C, ex.hidden, ex.inter, self.prefill_mode, self.prefill_bm, self.eps,
        )
        return out
