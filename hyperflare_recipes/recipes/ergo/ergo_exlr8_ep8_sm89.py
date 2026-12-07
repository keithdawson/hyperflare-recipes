# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM89 (RTX 4090 D / Ada) EXLR8-V2 (``mul1``) and ExLlamaV3 (``mcg``) EP8 MoE runner for Flare Ergo.

Supports both:
  1. **All-VRAM EXLR8-V2 (``mul1``, ``0x83DCD12D``):** 32/32 experts permanently in VRAM,
     shared int8 ``signs_in`` + ``up_su_block``, zero PCIe offload.
  2. **Dual-Tensor Elastic VMM v2 ExLlamaV3 (``mcg``, ``0xCBAC1FED``):** asymmetric
     ``up_proj = 2 bpw`` (8 MiB/slot) + ``down_proj = 3 bpw`` (12 MiB/slot), shared F16
     ``suh_in``, ``S = 29 <-> 12`` CUDA VMM bands, 3-tier weight resolution
     (VRAM ``w_up``/``w_dn`` + 180 MiB ``stage_buf`` + pinned ``MappedHost`` zero-copy),
     2-MB Ping-Pong / single-pass prefill staging (strict H2D-vs-P2P isolation),
     zero-PCIe end-of-prefill D2D working-set install, and Parallax ``k=1`` async TinyLFU
     decode promotion with Dekker Epoch-RCU commit.
"""

from __future__ import annotations

import ctypes
import os
from types import SimpleNamespace
from typing import Any

import torch

from ignition.preparation.persistent import persistent_copy

from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89 import (
    ERGO_RMS_EPS,
    ERGO_ROUTED_SCALE,
    Exlr8Ep8Workspace,
    PreparedExlr8Ep8RoutedExperts as _EagerPreparedExlr8Ep8RoutedExperts,
    build_shared_static_tasks,
    compile_exlr8_ep8_cubin,
    decode_tiles_gpu,
    default_prefill_r_cap,
    load_exlr8_ep8_functions,
    run_exlr8_ep8_moe,
    run_exlr8_shared_mlp,
    select_shared_plan as _upstream_select_shared_plan,
)
from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89.ergo_exlr8_ep8_sm89 import (
    max_tasks_bound,
    select_default_plan as _upstream_select_default_plan,
)
from .ergo_tfq5_ep8_sm89 import (
    EP8_PLAN_ALL_E2S_OFF,
    EP8_PLAN_BUF_INTS,
    EP8_PLAN_FILL_DST_OFF,
    EP8_PLAN_FILL_SRC_OFF,
    EP8_PLAN_NUM_A_OFF,
    EP8_PLAN_NUM_FILL_OFF,
    EP8_PLAN_STAGE_A_DST_OFF,
    EP8_PLAN_STAGE_A_SRC_OFF,
)

__all__ = [
    "ERGO_RMS_EPS",
    "ERGO_ROUTED_SCALE",
    "Exlr8Ep8Workspace",
    "PreparedExlr8Ep8RoutedExperts",
    "PreparedExlr8SharedMLP",
    "compile_exlr8_ep8_cubin",
    "decode_tiles_gpu",
    "is_exl3_ep8_d2d_install_enabled",
    "is_exl3_ep8_parallax_lfu_enabled",
    "load_exlr8_ep8_functions",
    "resolve_exl3_ep8_k_spare",
    "resolve_exlr8_plan",
    "resolve_exlr8_prefill_acc",
    "run_exlr8_ep8_moe",
]


def _ptr(t: torch.Tensor | None) -> int:
    return 0 if t is None else int(t.data_ptr())


def resolve_exlr8_prefill_acc() -> str:
    """Return EXLR8/EXL3 prefill accumulator mode (default: ``f32acc`` for numerical safety)."""
    raw = os.environ.get("FLARE_ERGO_EXLR8_PREFILL_ACC", "f32acc").strip().lower()
    if raw in ("f16", "f16acc", "fp16"):
        return "f16acc"
    return "f32acc"


def resolve_exlr8_plan(
    max_tokens: int,
    bits: int,
    *,
    bits_up: int | None = None,
    bits_dn: int | None = None,
    codebook: str = "mul1",
) -> dict[str, Any]:
    """Select SM89 EXLR8/EXL3 EP8 execution schedule, defaulting prefill to ``f32acc``."""
    plan = dict(
        _upstream_select_default_plan(
            max_tokens,
            bits,
            bits_up=bits_up,
            bits_dn=bits_dn,
            codebook=codebook,
        )
    )
    if plan["mode"] in ("prefill_f16acc", "prefill_f32acc"):
        acc = resolve_exlr8_prefill_acc()
        plan["mode"] = "prefill_f32acc" if acc == "f32acc" else "prefill_f16acc"
    return plan


def is_exl3_ep8_parallax_lfu_enabled() -> bool:
    """Default ON for dual-tensor Elastic VMM v2 EXL3 EP8 decode."""
    raw = os.environ.get("FLARE_ERGO_EP8_PARALLAX_LFU", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def is_exl3_ep8_d2d_install_enabled() -> bool:
    """Zero-PCIe end-of-prefill D2D working-set install (default ON when Parallax LFU on)."""
    raw = os.environ.get("FLARE_ERGO_EP8_D2D_INSTALL", "").strip().lower()
    if raw == "":
        return is_exl3_ep8_parallax_lfu_enabled()
    return raw not in ("0", "false", "no", "off")


def resolve_cpu_moe_promote_cfg(max_promote: int, admit_threshold: int) -> tuple[int, int]:
    """M1: Cap decode H2D promotions & lengthen admit threshold when hybrid CPU-MoE is active.

    Cold misses are already computed in parallel on dual-socket EPYC (~55 us/expert), so
    paging missed experts over the shared 52 GB/s PCIe uplink every step causes needless
    contention. Defaults: max_promote capped to 1, admit_threshold floor raised to 8.
    """
    raw_mp = os.environ.get("FLARE_ERGO_CPU_MOE_MAX_PROMOTE", "1").strip()
    mp_cap = max(0, int(raw_mp)) if raw_mp else 1
    raw_ad = os.environ.get("FLARE_ERGO_CPU_MOE_ADMIT_THRESHOLD", "8").strip()
    ad_floor = max(1, int(raw_ad)) if raw_ad else 8
    return min(int(max_promote), mp_cap), max(int(admit_threshold), ad_floor)


def resolve_exl3_ep8_k_spare(max_slots: int) -> int:
    """Rotating spare slots reserved inside [0..eff_slots-1] for decode promotion (default 0 = M-05 single-copy)."""
    if not is_exl3_ep8_parallax_lfu_enabled() or max_slots < 2:
        return 0
    raw = os.environ.get("FLARE_ERGO_EP8_K_SPARE", "0").strip()
    val = int(raw) if raw else 0
    return max(0, min(val, max_slots - 1))


def _resolve_cpu_moe_overflow_cfg() -> tuple[int, float, float, float, float, float]:
    """Resolve Improvement 2 overflow parameters (default OFF, conservative fallback costs)."""
    raw_en = os.environ.get("FLARE_ERGO_CPU_MOE_OVERFLOW", "0").strip().lower()
    enabled = raw_en not in ("", "0", "false", "no", "off")
    raw_max = os.environ.get("FLARE_ERGO_CPU_MOE_OVERFLOW_MAX", "4").strip()
    ovf_max = max(0, min(16, int(raw_max) if raw_max else 4)) if enabled else 0

    def _env_f(name: str, default: float) -> float:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        val = float(raw)
        return val if val >= 0.0 else default

    return (
        ovf_max,
        _env_f("FLARE_ERGO_CPU_MOE_A_GPU", 20.2),
        _env_f("FLARE_ERGO_CPU_MOE_B_GPU", 1.2),
        _env_f("FLARE_ERGO_CPU_MOE_A_CPU", 60.0),
        _env_f("FLARE_ERGO_CPU_MOE_B_CPU", 2.5),
        _env_f("FLARE_ERGO_CPU_MOE_SYNC_US", 20.0),
    )


def _split_dual_stage_buf(
    stage_buf: torch.Tensor,
    up_bytes: int,
    dn_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Carve contiguous dual-tensor ``[stage_cap, up_bytes]`` and ``[stage_cap, dn_bytes]`` views."""
    slot_bytes = up_bytes + dn_bytes
    stage_cap = int(stage_buf.nbytes) // slot_bytes
    if stage_cap <= 0:
        raise ValueError(
            f"ep8_stage_buf ({stage_buf.nbytes} B) smaller than one dual slot ({slot_bytes} B)"
        )
    flat = stage_buf.view(torch.uint8).reshape(-1)
    up_end = stage_cap * up_bytes
    dn_end = up_end + stage_cap * dn_bytes
    stage_up = flat[:up_end].view(stage_cap, up_bytes)
    stage_dn = flat[up_end:dn_end].view(stage_cap, dn_bytes)
    return stage_up, stage_dn, stage_cap


def _wrap_exlr8_ws(
    scratch: list[torch.Tensor],
    *,
    max_tokens: int,
    top_k: int,
    hidden: int,
    inter: int,
    max_ksplit: int,
    fp8_only: bool,
) -> SimpleNamespace:
    return SimpleNamespace(
        max_tokens=max_tokens,
        top_k=top_k,
        hidden=hidden,
        inter=inter,
        max_ksplit=max_ksplit,
        fp8_only=fp8_only,
        r_cap=int(scratch[0].shape[0]),
        sorted_ridx=scratch[0],
        route_to_pos=scratch[1],
        tasks=scratch[2],
        num_tasks=scratch[3],
        num_local_routes=scratch[4],
        x_rot_buf=scratch[5],
        x_sc=scratch[6],
        act_rot_buf=scratch[7],
        act_sc=scratch[8],
        down_out_bf16=scratch[9],
        sk_buf=scratch[10] if (max_ksplit > 1 and max_tokens <= 128) else None,
        overflow_cnt=scratch[11] if len(scratch) > 11 else None,
        out_bf16=None,
    )


# ---------------------------------------------------------------------------
# Custom Op 1: All-VRAM EXLR8-V2 (mul1) — 100% preserved back-compat signature
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exlr8_ep8_moe",
    mutates_args=("out_bf16", "scratch"),
)
def _ergo_exlr8_ep8_moe_op(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    signs_in: torch.Tensor,
    up_su_block: torch.Tensor,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    svh_dn: torch.Tensor,
    out_norm: torch.Tensor,
    global_to_local: torch.Tensor,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    bits: int,
    eps: float,
    extra_scale: float,
    exec_mode: str,
    bm: int,
    br: int,
    ksplit_up: int,
    ksplit_dn: int,
    quant_cap: float,
) -> None:
    max_tokens = int(hidden.shape[0])
    max_ksplit = max(int(ksplit_up), int(ksplit_dn), 1)
    fp8_only = exec_mode != "dec_fp16" and max_tokens > 128
    ws = _wrap_exlr8_ws(
        scratch,
        max_tokens=max_tokens,
        top_k=int(topk_ids.shape[1]),
        hidden=int(hidden.shape[1]),
        inter=int(svh_up.shape[1]),
        max_ksplit=max_ksplit,
        fp8_only=fp8_only,
    )
    run_exlr8_ep8_moe(
        hidden,
        topk_ids,
        topk_weights,
        w_up=w_up,
        w_dn=w_dn,
        signs_in=signs_in,
        up_su_block=up_su_block,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=global_to_local,
        bits=int(bits),
        workspace=ws,
        valid_tokens=valid_tokens,
        out_bf16=out_bf16,
        eps=float(eps),
        extra_scale=float(extra_scale),
        mode=str(exec_mode),
        bm=int(bm),
        br=int(br),
        ksplit_up=int(ksplit_up),
        ksplit_dn=int(ksplit_dn),
        quant_cap=float(quant_cap),
    )


@_ergo_exlr8_ep8_moe_op.register_fake
def _fake_ergo_exlr8_ep8_moe_op(
    hidden,
    topk_ids,
    topk_weights,
    valid_tokens,
    w_up,
    w_dn,
    signs_in,
    up_su_block,
    svh_up,
    suh_dn,
    svh_dn,
    out_norm,
    global_to_local,
    out_bf16,
    scratch,
    bits,
    eps,
    extra_scale,
    exec_mode,
    bm,
    br,
    ksplit_up,
    ksplit_dn,
    quant_cap,
) -> None:
    return None


# ---------------------------------------------------------------------------
# Custom Op 2: Dual-Tensor Elastic EP8 Prefill Dynamic Plan + Async H2D Stage
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exlr8_ep8_dyn_prefetch_all",
    mutates_args=(
        "dep",
        "w_up",
        "w_dn",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "lru_clock",
        "stage_buf",
        "plan_buf",
        "tok",
    ),
)
def _ergo_exlr8_ep8_dyn_prefetch_all_op(
    dep: torch.Tensor,
    global_to_local: torch.Tensor,
    active_slots: torch.Tensor | None,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    host_w_up: torch.Tensor,
    host_w_dn: torch.Tensor,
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
    up_bytes: int,
    dn_bytes: int,
    stage_cap: int,
    copy_ctas: int,
    k_spare: int,
) -> None:
    del tok
    from .ergo_tfq5_ep8_sm89 import get_ep8_copy_stream, launch as launch_ep8, load_ep8_functions

    dev = dep.device
    fns = load_ep8_functions(dev)
    main_stream = torch.cuda.current_stream(dev)
    main_ptr = int(main_stream.cuda_stream)
    pbase = _ptr(plan_buf)
    u4_up = int(up_bytes) // 16
    u4_dn = int(dn_bytes) // 16

    # 1. Elastic-aware cold-boot/grow fill plan + single-pass all_e2s + stage_a list
    launch_ep8(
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
            ctypes.c_uint32(stage_cap),
            ctypes.c_uint32(k_spare),
        ],
    )
    # 2. Cold-boot / Elastic-grow fill into VRAM w_up & w_dn (~1 us no-op when num_fill == 0)
    for host_t, vram_t, u4 in ((host_w_up, w_up, u4_up), (host_w_dn, w_dn, u4_dn)):
        launch_ep8(
            fns["ep8_sm_copy_coalesced"],
            (228, 1, 1),
            (256, 1, 1),
            main_ptr,
            [
                ctypes.c_uint64(_ptr(host_t)),
                ctypes.c_uint64(_ptr(vram_t)),
                ctypes.c_uint64(pbase + EP8_PLAN_FILL_SRC_OFF * 4),
                ctypes.c_uint64(pbase + EP8_PLAN_FILL_DST_OFF * 4),
                ctypes.c_uint64(pbase + EP8_PLAN_NUM_FILL_OFF * 4),
                ctypes.c_uint64(u4),
            ],
        )
    # 3. Fork high-priority copy_stream to stage cold experts into dual-view stage_buf
    if stage_cap > 0:
        stage_up, stage_dn, eff_cap = _split_dual_stage_buf(stage_buf, int(up_bytes), int(dn_bytes))
        if eff_cap < stage_cap:
            raise RuntimeError(f"stage_buf capacity {eff_cap} < stage_cap {stage_cap}")
        copy_cu, copy_ext = get_ep8_copy_stream(dev)
        copy_ext.wait_stream(main_stream)
        for host_t, stage_t, u4 in ((host_w_up, stage_up, u4_up), (host_w_dn, stage_dn, u4_dn)):
            launch_ep8(
                fns["ep8_sm_copy_coalesced"],
                (int(copy_ctas), 1, 1),
                (256, 1, 1),
                int(copy_cu),
                [
                    ctypes.c_uint64(_ptr(host_t)),
                    ctypes.c_uint64(_ptr(stage_t)),
                    ctypes.c_uint64(pbase + EP8_PLAN_STAGE_A_SRC_OFF * 4),
                    ctypes.c_uint64(pbase + EP8_PLAN_STAGE_A_DST_OFF * 4),
                    ctypes.c_uint64(pbase + EP8_PLAN_NUM_A_OFF * 4),
                    ctypes.c_uint64(u4),
                ],
            )


@_ergo_exlr8_ep8_dyn_prefetch_all_op.register_fake
def _fake_ergo_exlr8_ep8_dyn_prefetch_all_op(
    dep,
    global_to_local,
    active_slots,
    w_up,
    w_dn,
    host_w_up,
    host_w_dn,
    expert_to_slot,
    slot_to_expert,
    slot_stamp,
    lru_clock,
    stage_buf,
    plan_buf,
    tok,
    num_global_experts,
    num_local_experts,
    max_slots,
    up_bytes,
    dn_bytes,
    stage_cap,
    copy_ctas,
    k_spare,
) -> None:
    return None


# ---------------------------------------------------------------------------
# Custom Op 3: Dual-Tensor Elastic EP8 Single-Pass 3-Tier MoE (VRAM + Stage + Host)
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exlr8_ep8_prefill_single_pass",
    mutates_args=("out_bf16", "scratch"),
)
def _ergo_exlr8_ep8_prefill_single_pass_op(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    stage_buf: torch.Tensor,
    host_w_up: torch.Tensor,
    host_w_dn: torch.Tensor,
    signs_in: torch.Tensor | None,
    up_su_block: torch.Tensor | None,
    suh_in: torch.Tensor | None,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    svh_dn: torch.Tensor,
    out_norm: torch.Tensor,
    global_to_local: torch.Tensor,
    all_e2s: torch.Tensor,
    active_slots: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    bits_up: int,
    bits_dn: int,
    codebook: str,
    max_slots: int,
    up_bytes: int,
    dn_bytes: int,
    eps: float,
    extra_scale: float,
    exec_mode: str,
    bm: int,
    br: int,
    ksplit_up: int,
    ksplit_dn: int,
    quant_cap: float,
) -> None:
    max_tokens = int(hidden.shape[0])
    max_ksplit = max(int(ksplit_up), int(ksplit_dn), 1)
    fp8_only = exec_mode != "dec_fp16" and max_tokens > 128
    ws = _wrap_exlr8_ws(
        scratch,
        max_tokens=max_tokens,
        top_k=int(topk_ids.shape[1]),
        hidden=int(hidden.shape[1]),
        inter=int(svh_up.shape[1]),
        max_ksplit=max_ksplit,
        fp8_only=fp8_only,
    )
    stage_up, stage_dn, _ = _split_dual_stage_buf(stage_buf, int(up_bytes), int(dn_bytes))
    run_exlr8_ep8_moe(
        hidden,
        topk_ids,
        topk_weights,
        w_up=w_up,
        w_dn=w_dn,
        w_up_stage=stage_up,
        w_dn_stage=stage_dn,
        w_up_host=host_w_up,
        w_dn_host=host_w_dn,
        expert_to_slot=all_e2s,
        active_slots=active_slots,
        max_slots=int(max_slots),
        signs_in=signs_in,
        up_su_block=up_su_block,
        suh_in=suh_in,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=global_to_local,
        bits=int(bits_up),
        bits_up=int(bits_up),
        bits_dn=int(bits_dn),
        codebook=str(codebook),
        workspace=ws,
        valid_tokens=valid_tokens,
        out_bf16=out_bf16,
        eps=float(eps),
        extra_scale=float(extra_scale),
        mode=str(exec_mode),
        bm=int(bm),
        br=int(br),
        ksplit_up=int(ksplit_up),
        ksplit_dn=int(ksplit_dn),
        quant_cap=float(quant_cap),
    )


@_ergo_exlr8_ep8_prefill_single_pass_op.register_fake
def _fake_ergo_exlr8_ep8_prefill_single_pass_op(
    hidden,
    topk_ids,
    topk_weights,
    valid_tokens,
    w_up,
    w_dn,
    stage_buf,
    host_w_up,
    host_w_dn,
    signs_in,
    up_su_block,
    suh_in,
    svh_up,
    suh_dn,
    svh_dn,
    out_norm,
    global_to_local,
    all_e2s,
    active_slots,
    out_bf16,
    scratch,
    bits_up,
    bits_dn,
    codebook,
    max_slots,
    up_bytes,
    dn_bytes,
    eps,
    extra_scale,
    exec_mode,
    bm,
    br,
    ksplit_up,
    ksplit_dn,
    quant_cap,
) -> None:
    return None


# ---------------------------------------------------------------------------
# Custom Op 4: Zero-PCIe End-of-Prefill Dual-Tensor D2D Working-Set Install
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exlr8_ep8_prefill_d2d_install",
    mutates_args=(
        "w_up",
        "w_dn",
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
def _ergo_exlr8_ep8_prefill_d2d_install_op(
    dep: torch.Tensor,
    active_slots: torch.Tensor | None,
    stage_all_e2s: torch.Tensor,
    stage_buf: torch.Tensor,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    prefill_freq: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    freq_table: torch.Tensor,
    last_seen: torch.Tensor,
    slot_born: torch.Tensor,
    lfu_meta: torch.Tensor,
    pinned_mask: torch.Tensor | None,
    scratch: list[torch.Tensor],
    num_local_experts: int,
    max_slots: int,
    up_bytes: int,
    dn_bytes: int,
    k_spare: int,
    d2d_seed_cap: int,
) -> None:
    from .ergo_tfq5_ep8_sm89 import launch as launch_ep8, load_ep8_functions

    dev = dep.device
    fns = load_ep8_functions(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    stage_up, stage_dn, _ = _split_dual_stage_buf(stage_buf, int(up_bytes), int(dn_bytes))
    u4_up = int(up_bytes) // 16
    u4_dn = int(dn_bytes) // 16

    launch_ep8(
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
            ctypes.c_uint64(_ptr(pinned_mask)),
        ],
    )
    for stage_t, vram_t, u4 in ((stage_up, w_up, u4_up), (stage_dn, w_dn, u4_dn)):
        launch_ep8(
            fns["ep8_prefill_d2d_copy"],
            (64, 1, 1),
            (256, 1, 1),
            stream_ptr,
            [
                ctypes.c_uint64(_ptr(stage_t)),
                ctypes.c_uint64(_ptr(vram_t)),
                ctypes.c_uint64(_ptr(scratch[0])),
                ctypes.c_uint64(_ptr(scratch[1])),
                ctypes.c_uint64(_ptr(scratch[2])),
                ctypes.c_uint64(u4),
            ],
        )


@_ergo_exlr8_ep8_prefill_d2d_install_op.register_fake
def _fake_ergo_exlr8_ep8_prefill_d2d_install_op(
    dep,
    active_slots,
    stage_all_e2s,
    stage_buf,
    w_up,
    w_dn,
    prefill_freq,
    expert_to_slot,
    slot_to_expert,
    slot_stamp,
    freq_table,
    last_seen,
    slot_born,
    lfu_meta,
    pinned_mask,
    scratch,
    num_local_experts,
    max_slots,
    up_bytes,
    dn_bytes,
    k_spare,
    d2d_seed_cap,
) -> None:
    return None


# ---------------------------------------------------------------------------
# Custom Op 5: Dual-Tensor Elastic EP8 Parallax k=1 Async TinyLFU Decode
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exlr8_ep8_decode_parallax",
    mutates_args=(
        "w_up",
        "w_dn",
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
        "lfu_scratch",
        "cpu_scratch",
    ),
)
def _ergo_exlr8_ep8_decode_parallax_op(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    host_w_up: torch.Tensor,
    host_w_dn: torch.Tensor,
    signs_in: torch.Tensor | None,
    up_su_block: torch.Tensor | None,
    suh_in: torch.Tensor | None,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    svh_dn: torch.Tensor,
    out_norm: torch.Tensor,
    global_to_local: torch.Tensor,
    active_slots: torch.Tensor | None,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    freq_table: torch.Tensor,
    last_seen: torch.Tensor,
    slot_born: torch.Tensor,
    cooldown: torch.Tensor,
    lfu_meta: torch.Tensor,
    layer_epoch: torch.Tensor,
    pinned_mask: torch.Tensor | None,
    sensitivity_row: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    lfu_scratch: list[torch.Tensor],
    cpu_scratch: list[torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    max_slots: int,
    up_bytes: int,
    dn_bytes: int,
    bits_up: int,
    bits_dn: int,
    codebook: str,
    k_spare: int,
    max_promote: int,
    reset_window: int,
    cooldown_steps: int,
    min_tenure: int,
    admit_threshold: int,
    eps: float,
    extra_scale: float,
    exec_mode: str,
    bm: int,
    br: int,
    ksplit_up: int,
    ksplit_dn: int,
    quant_cap: float,
    layer_idx: int,
    ep_rank: int,
    overflow_max: int,
    a_gpu: float,
    b_gpu: float,
    a_cpu: float,
    b_cpu: float,
    sync_us: float,
) -> None:
    """Async Exact-32 TinyLFU dual-tensor decode with Dekker Epoch-RCU & strict H2D-vs-P2P isolation."""
    from .ergo_tfq5_ep8_sm89 import get_ep8_copy_stream, launch as launch_ep8, load_ep8_functions

    dev = hidden.device
    fns = load_ep8_functions(dev)
    main_stream = torch.cuda.current_stream(dev)
    main_ptr = int(main_stream.cuda_stream)
    max_tokens, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    u4_up = int(up_bytes) // 16
    u4_dn = int(dn_bytes) // 16

    # lfu_scratch: [0] promote_src, [1] promote_dst, [2] num_promote, [3] promote_vic_e, [4] promote_vic_s
    single_copy = int(k_spare) == 0
    if single_copy:
        # M-05: k_spare=0 single-copy synchronous promotion on main_stream BEFORE MoE compute!
        # Evicts unhit victim (s_counts[ve]==0), copies 20 MiB ONCE, commits expert_to_slot[best_e]=dst_slot,
        # so run_exlr8_ep8_moe reads best_e at 930 GB/s GDDR6X (0 copy_stream, 0 Dekker, -189 kernels/step!).
        launch_ep8(
            fns["ep8_singlecopy_lfu_plan"],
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
                ctypes.c_uint64(_ptr(lfu_scratch[0])),
                ctypes.c_uint64(_ptr(lfu_scratch[1])),
                ctypes.c_uint64(_ptr(lfu_scratch[2])),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(num_global_experts),
                ctypes.c_uint32(num_local_experts),
                ctypes.c_uint32(max_slots),
                ctypes.c_uint32(max_promote),
                ctypes.c_uint32(reset_window),
                ctypes.c_uint32(cooldown_steps),
                ctypes.c_uint32(min_tenure),
                ctypes.c_uint32(admit_threshold),
                ctypes.c_uint64(_ptr(pinned_mask)),
            ],
        )
        if max_promote > 0:
            for host_t, vram_t, u4 in ((host_w_up, w_up, u4_up), (host_w_dn, w_dn, u4_dn)):
                launch_ep8(
                    fns["ep8_sm_copy_coalesced"],
                    (16, 1, 1),
                    (256, 1, 1),
                    main_ptr,
                    [
                        ctypes.c_uint64(_ptr(host_t)),
                        ctypes.c_uint64(_ptr(vram_t)),
                        ctypes.c_uint64(_ptr(lfu_scratch[0])),
                        ctypes.c_uint64(_ptr(lfu_scratch[1])),
                        ctypes.c_uint64(_ptr(lfu_scratch[2])),
                        ctypes.c_uint64(u4),
                    ],
                )
    else:
        # Legacy k_spare >= 1 async Parallax LFU + Dekker Epoch-RCU (A/B fallback only)
        launch_ep8(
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
                ctypes.c_uint64(_ptr(lfu_scratch[0])),
                ctypes.c_uint64(_ptr(lfu_scratch[1])),
                ctypes.c_uint64(_ptr(lfu_scratch[3])),
                ctypes.c_uint64(_ptr(lfu_scratch[4])),
                ctypes.c_uint64(_ptr(lfu_scratch[2])),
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
                ctypes.c_uint64(_ptr(pinned_mask)),
            ],
        )
        copy_cu, copy_ext = get_ep8_copy_stream(dev)
        copy_ext.wait_stream(main_stream)
        mover_ctas = 4 if max_tokens <= 18 else (2 if max_tokens <= 72 else 1)
        if max_promote > 0:
            for host_t, vram_t, u4 in ((host_w_up, w_up, u4_up), (host_w_dn, w_dn, u4_dn)):
                launch_ep8(
                    fns["ep8_parallax_async_sm_copy_cs"],
                    (mover_ctas, 1, 1),
                    (256, 1, 1),
                    int(copy_cu),
                    [
                        ctypes.c_uint64(_ptr(host_t)),
                        ctypes.c_uint64(_ptr(vram_t)),
                        ctypes.c_uint64(_ptr(lfu_scratch[0])),
                        ctypes.c_uint64(_ptr(lfu_scratch[1])),
                        ctypes.c_uint64(_ptr(lfu_scratch[2])),
                        ctypes.c_uint64(u4),
                    ],
                )

    # 3. Execute MoE decode on main_stream (reads pre-swap resident slots + host_w zero-copy misses)
    max_ksplit = max(int(ksplit_up), int(ksplit_dn), 1)
    fp8_only = exec_mode != "dec_fp16" and max_tokens > 128
    ws = _wrap_exlr8_ws(
        scratch,
        max_tokens=max_tokens,
        top_k=top_k,
        hidden=int(hidden.shape[1]),
        inter=int(svh_up.shape[1]),
        max_ksplit=max_ksplit,
        fp8_only=fp8_only,
    )
    cpu_mailbox = cpu_scratch[0] if len(cpu_scratch) >= 4 else None
    cpu_seq_dev = cpu_scratch[1] if len(cpu_scratch) >= 4 else None
    cpu_cold_meta = cpu_scratch[2] if len(cpu_scratch) >= 4 else None
    cpu_cold_tok_ids = cpu_scratch[3] if len(cpu_scratch) >= 4 else None
    route_log_counts = cpu_scratch[4] if len(cpu_scratch) >= 5 else None
    hot_masks_table = cpu_scratch[5] if len(cpu_scratch) >= 6 else None
    run_exlr8_ep8_moe(
        hidden,
        topk_ids,
        topk_weights,
        w_up=w_up,
        w_dn=w_dn,
        w_up_host=host_w_up,
        w_dn_host=host_w_dn,
        expert_to_slot=expert_to_slot,
        active_slots=active_slots,
        max_slots=int(max_slots),
        signs_in=signs_in,
        up_su_block=up_su_block,
        suh_in=suh_in,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=global_to_local,
        bits=int(bits_up),
        bits_up=int(bits_up),
        bits_dn=int(bits_dn),
        codebook=str(codebook),
        workspace=ws,
        valid_tokens=valid_tokens,
        out_bf16=out_bf16,
        eps=float(eps),
        extra_scale=float(extra_scale),
        mode=str(exec_mode),
        bm=int(bm),
        br=int(br),
        ksplit_up=int(ksplit_up),
        ksplit_dn=int(ksplit_dn),
        quant_cap=float(quant_cap),
        cpu_mailbox=cpu_mailbox,
        cpu_seq_dev=cpu_seq_dev,
        cpu_cold_meta=cpu_cold_meta,
        cpu_cold_tok_ids=cpu_cold_tok_ids,
        layer_idx=int(layer_idx),
        ep_rank=int(ep_rank),
        route_log_counts=route_log_counts,
        sensitivity_row=sensitivity_row,
        hot_masks_table=hot_masks_table,
        overflow_max=int(overflow_max),
        a_gpu=float(a_gpu),
        b_gpu=float(b_gpu),
        a_cpu=float(a_cpu),
        b_cpu=float(b_cpu),
        sync_us=float(sync_us),
    )

    # 4. Legacy k_spare >= 1 Dekker layer exit & commit (skipped in M-05 single_copy mode!)
    if not single_copy:
        launch_ep8(
            fns["ep8_parallax_layer_exit"],
            (1, 1, 1),
            (32, 1, 1),
            main_ptr,
            [ctypes.c_uint64(_ptr(layer_epoch))],
        )
        if max_promote > 0:
            copy_ext.wait_stream(main_stream)
            launch_ep8(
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
                    ctypes.c_uint64(_ptr(lfu_scratch[0])),
                    ctypes.c_uint64(_ptr(lfu_scratch[1])),
                    ctypes.c_uint64(_ptr(lfu_scratch[3])),
                    ctypes.c_uint64(_ptr(lfu_scratch[4])),
                    ctypes.c_uint64(_ptr(lfu_scratch[2])),
                    ctypes.c_uint32(num_local_experts),
                    ctypes.c_uint32(max_slots),
                ],
            )
            main_stream.wait_stream(copy_ext)


@_ergo_exlr8_ep8_decode_parallax_op.register_fake
def _fake_ergo_exlr8_ep8_decode_parallax_op(
    hidden,
    topk_ids,
    topk_weights,
    valid_tokens,
    w_up,
    w_dn,
    host_w_up,
    host_w_dn,
    signs_in,
    up_su_block,
    suh_in,
    svh_up,
    suh_dn,
    svh_dn,
    out_norm,
    global_to_local,
    active_slots,
    expert_to_slot,
    slot_to_expert,
    slot_stamp,
    freq_table,
    last_seen,
    slot_born,
    cooldown,
    lfu_meta,
    layer_epoch,
    pinned_mask,
    sensitivity_row,
    out_bf16,
    scratch,
    lfu_scratch,
    cpu_scratch,
    num_global_experts,
    num_local_experts,
    max_slots,
    up_bytes,
    dn_bytes,
    bits_up,
    bits_dn,
    codebook,
    k_spare,
    max_promote,
    reset_window,
    cooldown_steps,
    min_tenure,
    admit_threshold,
    eps,
    extra_scale,
    exec_mode,
    bm,
    br,
    ksplit_up,
    ksplit_dn,
    quant_cap,
    layer_idx,
    ep_rank,
    overflow_max,
    a_gpu,
    b_gpu,
    a_cpu,
    b_cpu,
    sync_us,
) -> None:
    return None


# ---------------------------------------------------------------------------
# Custom Op 6: Sync Decode LRU Fallback (when FLARE_ERGO_EP8_PARALLAX_LFU=0)
# ---------------------------------------------------------------------------
@torch.library.custom_op(
    "flare::ergo_exlr8_ep8_decode_lru",
    mutates_args=(
        "w_up",
        "w_dn",
        "expert_to_slot",
        "slot_to_expert",
        "slot_stamp",
        "lru_clock",
        "out_bf16",
        "scratch",
        "lru_scratch",
        "cpu_scratch",
    ),
)
def _ergo_exlr8_ep8_decode_lru_op(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_tokens: torch.Tensor | None,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    host_w_up: torch.Tensor,
    host_w_dn: torch.Tensor,
    signs_in: torch.Tensor | None,
    up_su_block: torch.Tensor | None,
    suh_in: torch.Tensor | None,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    svh_dn: torch.Tensor,
    out_norm: torch.Tensor,
    global_to_local: torch.Tensor,
    active_slots: torch.Tensor | None,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_stamp: torch.Tensor,
    lru_clock: torch.Tensor,
    pinned_mask: torch.Tensor | None,
    sensitivity_row: torch.Tensor | None,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    lru_scratch: list[torch.Tensor],
    cpu_scratch: list[torch.Tensor],
    num_global_experts: int,
    num_local_experts: int,
    static_hot: int,
    max_slots: int,
    up_bytes: int,
    dn_bytes: int,
    bits_up: int,
    bits_dn: int,
    codebook: str,
    allow_evict: int,
    eps: float,
    extra_scale: float,
    exec_mode: str,
    bm: int,
    br: int,
    ksplit_up: int,
    ksplit_dn: int,
    quant_cap: float,
    layer_idx: int,
    ep_rank: int,
    overflow_max: int,
    a_gpu: float,
    b_gpu: float,
    a_cpu: float,
    b_cpu: float,
    sync_us: float,
) -> None:
    from .ergo_tfq5_ep8_sm89 import launch as launch_ep8, load_ep8_functions

    dev = hidden.device
    fns = load_ep8_functions(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    max_tokens, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])

    if allow_evict > 0 and static_hot < num_local_experts and max_slots > static_hot:
        launch_ep8(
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
                ctypes.c_uint64(_ptr(lru_scratch[0])),
                ctypes.c_uint64(_ptr(lru_scratch[1])),
                ctypes.c_uint64(_ptr(lru_scratch[2])),
                ctypes.c_uint32(max_tokens),
                ctypes.c_uint32(top_k),
                ctypes.c_uint32(num_global_experts),
                ctypes.c_uint32(num_local_experts),
                ctypes.c_uint32(static_hot),
                ctypes.c_uint32(max_slots),
                ctypes.c_int32(allow_evict),
                ctypes.c_uint64(_ptr(pinned_mask)),
            ],
        )
        u4_up = int(up_bytes) // 16
        u4_dn = int(dn_bytes) // 16
        for host_t, vram_t, u4 in ((host_w_up, w_up, u4_up), (host_w_dn, w_dn, u4_dn)):
            launch_ep8(
                fns["ep8_decode_lru_gather"],
                (228, 1, 1),
                (256, 1, 1),
                stream_ptr,
                [
                    ctypes.c_uint64(_ptr(host_t)),
                    ctypes.c_uint64(_ptr(vram_t)),
                    ctypes.c_uint64(_ptr(lru_scratch[0])),
                    ctypes.c_uint64(_ptr(lru_scratch[1])),
                    ctypes.c_uint64(_ptr(lru_scratch[2])),
                    ctypes.c_uint64(u4),
                ],
            )

    max_ksplit = max(int(ksplit_up), int(ksplit_dn), 1)
    fp8_only = exec_mode != "dec_fp16" and max_tokens > 128
    ws = _wrap_exlr8_ws(
        scratch,
        max_tokens=max_tokens,
        top_k=top_k,
        hidden=int(hidden.shape[1]),
        inter=int(svh_up.shape[1]),
        max_ksplit=max_ksplit,
        fp8_only=fp8_only,
    )
    cpu_mailbox = cpu_scratch[0] if len(cpu_scratch) >= 4 else None
    cpu_seq_dev = cpu_scratch[1] if len(cpu_scratch) >= 4 else None
    cpu_cold_meta = cpu_scratch[2] if len(cpu_scratch) >= 4 else None
    cpu_cold_tok_ids = cpu_scratch[3] if len(cpu_scratch) >= 4 else None
    route_log_counts = cpu_scratch[4] if len(cpu_scratch) >= 5 else None
    hot_masks_table = cpu_scratch[5] if len(cpu_scratch) >= 6 else None
    run_exlr8_ep8_moe(
        hidden,
        topk_ids,
        topk_weights,
        w_up=w_up,
        w_dn=w_dn,
        w_up_host=host_w_up,
        w_dn_host=host_w_dn,
        expert_to_slot=expert_to_slot,
        active_slots=active_slots,
        max_slots=int(max_slots),
        signs_in=signs_in,
        up_su_block=up_su_block,
        suh_in=suh_in,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=global_to_local,
        bits=int(bits_up),
        bits_up=int(bits_up),
        bits_dn=int(bits_dn),
        codebook=str(codebook),
        workspace=ws,
        valid_tokens=valid_tokens,
        out_bf16=out_bf16,
        eps=float(eps),
        extra_scale=float(extra_scale),
        mode=str(exec_mode),
        bm=int(bm),
        br=int(br),
        ksplit_up=int(ksplit_up),
        ksplit_dn=int(ksplit_dn),
        quant_cap=float(quant_cap),
        cpu_mailbox=cpu_mailbox,
        cpu_seq_dev=cpu_seq_dev,
        cpu_cold_meta=cpu_cold_meta,
        cpu_cold_tok_ids=cpu_cold_tok_ids,
        layer_idx=int(layer_idx),
        ep_rank=int(ep_rank),
        route_log_counts=route_log_counts,
        sensitivity_row=sensitivity_row,
        hot_masks_table=hot_masks_table,
        overflow_max=int(overflow_max),
        a_gpu=float(a_gpu),
        b_gpu=float(b_gpu),
        a_cpu=float(a_cpu),
        b_cpu=float(b_cpu),
        sync_us=float(sync_us),
    )


@_ergo_exlr8_ep8_decode_lru_op.register_fake
def _fake_ergo_exlr8_ep8_decode_lru_op(
    hidden,
    topk_ids,
    topk_weights,
    valid_tokens,
    w_up,
    w_dn,
    host_w_up,
    host_w_dn,
    signs_in,
    up_su_block,
    suh_in,
    svh_up,
    suh_dn,
    svh_dn,
    out_norm,
    global_to_local,
    active_slots,
    expert_to_slot,
    slot_to_expert,
    slot_stamp,
    lru_clock,
    pinned_mask,
    sensitivity_row,
    out_bf16,
    scratch,
    lru_scratch,
    cpu_scratch,
    num_global_experts,
    num_local_experts,
    static_hot,
    max_slots,
    up_bytes,
    dn_bytes,
    bits_up,
    bits_dn,
    codebook,
    allow_evict,
    eps,
    extra_scale,
    exec_mode,
    bm,
    br,
    ksplit_up,
    ksplit_dn,
    quant_cap,
    layer_idx,
    ep_rank,
    overflow_max,
    a_gpu,
    b_gpu,
    a_cpu,
    b_cpu,
    sync_us,
) -> None:
    return None


class PreparedExlr8Ep8RoutedExperts:
    """Torch-compile- and CUDA-graph-safe EXLR8 (``mul1``) & EXL3 (``mcg``) EP8 routed-experts module.

    Supports both All-VRAM ``mul1`` (32/32 experts in VRAM) and Dual-Tensor Elastic VMM v2
    ``mcg`` (``S = 29 <-> 12``, 3-tier VRAM + stage_buf + MappedHost zero-copy, 2-MB/single-pass
    prefill staging, zero-PCIe D2D install, and Parallax ``k=1`` async TinyLFU decode).
    """

    def __init__(
        self,
        source: torch.Tensor,
        experts,
        expert_output_norm: torch.Tensor | None,
        ids: torch.Tensor,
        *,
        eps: float = ERGO_RMS_EPS,
        extra_scale: float = 1.0,
        mode: str = "auto",
        bm: int | None = None,
        br: int | None = None,
        ksplit_up: int | None = None,
        ksplit_dn: int | None = None,
        quant_cap: float = 64.0,
    ) -> None:
        if not bool(getattr(experts, "is_ep8", False)):
            raise ValueError("PreparedExlr8Ep8RoutedExperts requires full-EP weights (is_ep8=True, e_local <= 64)")
        self.experts = experts
        self.is_elastic_ep8 = bool(
            not bool(getattr(experts, "is_all_resident", True))
            and getattr(experts, "host_w_up", None) is not None
            and getattr(experts, "host_w_dn", None) is not None
            and getattr(experts, "expert_to_slot", None) is not None
        )
        if not self.is_elastic_ep8 and not bool(getattr(experts, "is_all_resident", False)):
            raise ValueError("PreparedExlr8Ep8RoutedExperts requires All-VRAM or dual-tensor Elastic weights")

        self.out_norm = experts.out_norm if expert_output_norm is None else expert_output_norm
        if self.out_norm is None:
            raise ValueError("PreparedExlr8Ep8RoutedExperts requires EP-sharded expert_output_norm [32, 8192] F32")
        self.eps = float(eps)
        self.extra_scale = float(extra_scale)
        self.quant_cap = float(quant_cap)

        self.max_tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.top_k = int(ids.shape[1])
        self.bits_up = int(experts.effective_bits_up)
        self.bits_dn = int(experts.effective_bits_dn)
        self.bits = self.bits_up if self.bits_up == self.bits_dn else self.bits_up
        self.codebook = str(getattr(experts, "codebook", "mul1"))
        self.e_local = int(experts.num_local_experts)
        self.max_slots = int(experts.max_slots)
        self.up_bytes = int(experts.up_slot_bytes)
        self.dn_bytes = int(experts.down_slot_bytes)
        self.inter = int(experts.svh_up.shape[1])
        self.device = source.device

        # Eagerly load SM89 cubins and aux copy_stream BEFORE CUDA Graph capture!
        load_exlr8_ep8_functions(self.device)
        if self.is_elastic_ep8:
            from .ergo_tfq5_ep8_sm89 import get_ep8_copy_stream, load_ep8_functions

            load_ep8_functions(self.device)
            get_ep8_copy_stream(self.device)

        plan = resolve_exlr8_plan(
            self.max_tokens,
            self.bits_up,
            bits_up=self.bits_up,
            bits_dn=self.bits_dn,
            codebook=self.codebook,
        )
        self.eff_mode = str(plan["mode"] if mode == "auto" else mode)
        self.eff_bm = int(plan["bm"] if bm is None else bm)
        self.eff_br = int(plan["br"] if br is None else br)
        self.eff_ksplit_up = int(plan["ksplit_up"] if ksplit_up is None else ksplit_up)
        self.eff_ksplit_dn = int(plan["ksplit_dn"] if ksplit_dn is None else ksplit_dn)

        if self.eff_mode in ("dec_fp16", "dec_fp8"):
            self.eff_bm = 16
        elif self.eff_mode in ("prefill_f16acc", "prefill_f32acc"):
            self.eff_ksplit_up = 1
            self.eff_ksplit_dn = 1
        else:
            raise ValueError(f"unsupported EXLR8/EXL3 EP8 mode {self.eff_mode!r}")

        self.max_ksplit = max(self.eff_ksplit_up, self.eff_ksplit_dn, 1)
        self.fp8_only_ws = self.eff_mode != "dec_fp16" and self.max_tokens > 128
        self.r_cap = default_prefill_r_cap(
            self.max_tokens,
            self.top_k,
            e_local=self.e_local,
            num_global=int(experts.num_global_experts),
        )
        self.max_tasks = max_tasks_bound(self.max_tokens, self.top_k, self.e_local, self.eff_bm, r_cap=self.r_cap)

        # Parallax TinyLFU & zero-PCIe D2D working-set install settings (Elastic mode only)
        self.parallax_lfu = bool(
            self.is_elastic_ep8
            and is_exl3_ep8_parallax_lfu_enabled()
            and int(getattr(experts, "static_hot", 0)) == 0
            and getattr(experts, "freq_table", None) is not None
        )
        self.d2d_install = bool(is_exl3_ep8_d2d_install_enabled() and self.parallax_lfu)
        self.k_spare = resolve_exl3_ep8_k_spare(self.max_slots) if self.parallax_lfu else 0
        self.lfu_max_promote = int(os.environ.get("FLARE_ERGO_EP8_LFU_MAX_PROMOTE", "1") or "1")
        self.lfu_reset_window = int(os.environ.get("FLARE_ERGO_EP8_LFU_RESET_WINDOW", "1024") or "1024")
        self.lfu_cooldown = int(os.environ.get("FLARE_ERGO_EP8_LFU_COOLDOWN", "4") or "4")
        self.lfu_min_tenure = int(os.environ.get("FLARE_ERGO_EP8_LFU_MIN_TENURE", "2") or "2")
        self.lfu_admit_threshold = int(os.environ.get("FLARE_ERGO_EP8_LFU_ADMIT_THRESHOLD", "2") or "2")
        self.d2d_seed_cap = int(os.environ.get("FLARE_ERGO_EP8_D2D_SEED_CAP", "16") or "16")
        (
            self.cpu_overflow_max,
            self.cpu_a_gpu,
            self.cpu_b_gpu,
            self.cpu_a_cpu,
            self.cpu_b_cpu,
            self.cpu_sync_us,
        ) = _resolve_cpu_moe_overflow_cfg()
        self.moe_layer_idx = max(0, int(getattr(experts, "layer_index", 1)) - 1)

        no_evict_min = int(os.environ.get("FLARE_ERGO_TFQ5_NO_EVICT_MIN_TOKENS", "96") or "96")
        if self.max_tokens >= no_evict_min and no_evict_min > 0:
            raw_pe = os.environ.get("FLARE_ERGO_TFQ5_PREFILL_EVICT", "2").strip()
            self.allow_evict = int(raw_pe) if raw_pe else 2
        else:
            self.allow_evict = 1
        self.plan = None

    @property
    def is_dynamic_lru(self) -> bool:
        return self.is_elastic_ep8

    @property
    def has_cold_prefetch(self) -> bool:
        return self.is_elastic_ep8 and self.max_slots < self.e_local

    def _dyn_stage_cap(self, stage_buf: torch.Tensor) -> int:
        slot_bytes = self.up_bytes + self.dn_bytes
        buf_cap = int(stage_buf.nbytes) // slot_bytes
        return max(0, min(self.e_local, buf_cap))

    def _dyn_copy_ctas(self) -> int:
        raw = os.environ.get("FLARE_ERGO_EP8_PREFILL_COPY_CTAS", "8").strip()
        return max(1, min(64, int(raw) if raw else 8))

    def _alloc_scratch(self, device: torch.device) -> list[torch.Tensor]:
        n_bc_h = self.hidden // 128
        n_bc_i = self.inter // 128
        rot_dtype = torch.uint8 if self.fp8_only_ws else torch.int16
        if self.max_ksplit > 1 and self.max_tokens <= 128:
            sk_buf = torch.empty(
                (self.r_cap * self.max_ksplit, max(self.hidden, self.inter)),
                dtype=torch.float32,
                device=device,
            )
        else:
            sk_buf = torch.empty((1,), dtype=torch.float32, device=device)
        return [
            torch.empty((self.r_cap,), dtype=torch.int32, device=device),
            torch.empty((self.max_tokens * self.top_k,), dtype=torch.int32, device=device),
            torch.empty((self.max_tasks, 4), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((self.max_tokens, self.hidden), dtype=rot_dtype, device=device),
            torch.empty((self.max_tokens, n_bc_h), dtype=torch.float32, device=device),
            torch.empty((self.r_cap, self.inter), dtype=rot_dtype, device=device),
            torch.empty((self.r_cap, n_bc_i), dtype=torch.float32, device=device),
            torch.empty((self.r_cap, self.hidden), dtype=torch.bfloat16, device=device),
            sk_buf,
            torch.empty((1,), dtype=torch.int32, device=device),
        ]

    def _alloc_lfu_scratch(self, device: torch.device) -> list[torch.Tensor]:
        return [
            torch.empty((self.e_local,), dtype=torch.int32, device=device),
            torch.empty((self.e_local,), dtype=torch.int32, device=device),
            torch.empty((1,), dtype=torch.int32, device=device),
            torch.empty((self.e_local,), dtype=torch.int32, device=device),
            torch.empty((self.e_local,), dtype=torch.int32, device=device),
        ]

    def start_dyn_prefetch_all(
        self,
        dep: torch.Tensor,
        stage_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plan dynamic LRU and H2D-copy all staged cold experts into dual-view ``stage_buf``."""
        ex = self.experts
        stage_cap = self._dyn_stage_cap(stage_buf)
        plan_buf = torch.empty((EP8_PLAN_BUF_INTS,), dtype=torch.int32, device=dep.device)
        tok = torch.empty((1,), dtype=torch.int32, device=dep.device)
        _ergo_exlr8_ep8_dyn_prefetch_all_op(
            dep,
            ex.global_to_local,
            ex.active_slots,
            ex.w_up,
            ex.w_dn,
            ex.host_w_up,
            ex.host_w_dn,
            ex.expert_to_slot,
            ex.slot_to_expert,
            ex.slot_stamp,
            ex.lru_clock,
            stage_buf,
            plan_buf,
            tok,
            int(ex.num_global_experts),
            self.e_local,
            self.max_slots,
            self.up_bytes,
            self.dn_bytes,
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
        from .ergo_tfq5_ep8_sm89 import _ergo_ep8_prefill_accum_freq_op

        ex = self.experts
        _ergo_ep8_prefill_accum_freq_op(
            ids,
            valid_tokens,
            ex.global_to_local,
            ex.prefill_freq,
            int(ex.num_global_experts),
            self.e_local,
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
        stage_all_e2s = dyn_plan_buf[EP8_PLAN_ALL_E2S_OFF : EP8_PLAN_ALL_E2S_OFF + self.e_local]
        d2d_scratch = [
            torch.empty((self.e_local,), dtype=torch.int32, device=dep.device),
            torch.empty((self.e_local,), dtype=torch.int32, device=dep.device),
            torch.empty((1,), dtype=torch.int32, device=dep.device),
        ]
        _ergo_exlr8_ep8_prefill_d2d_install_op(
            dep,
            ex.active_slots,
            stage_all_e2s,
            stage_buf,
            ex.w_up,
            ex.w_dn,
            ex.prefill_freq,
            ex.expert_to_slot,
            ex.slot_to_expert,
            ex.slot_stamp,
            ex.freq_table,
            ex.last_seen,
            ex.slot_born,
            ex.lfu_meta,
            getattr(ex, "pinned_mask", None),
            d2d_scratch,
            self.e_local,
            self.max_slots,
            self.up_bytes,
            self.dn_bytes,
            int(self.k_spare),
            int(self.d2d_seed_cap),
        )

    def run_single_pass_all(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        valid_tokens: torch.Tensor | None = None,
        *,
        stage_buf: torch.Tensor,
        dyn_plan_buf: torch.Tensor,
        accum_freq: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Elastic-safe single-pass full-EP MoE: VRAM + dual-view stage_buf + host zero-copy."""
        ex = self.experts
        all_e2s = dyn_plan_buf[EP8_PLAN_ALL_E2S_OFF : EP8_PLAN_ALL_E2S_OFF + self.e_local]
        if accum_freq:
            self.accum_prefill_freq(ids, valid_tokens, reset=False)
        out_bf16 = out if out is not None else torch.empty((self.max_tokens, self.hidden), dtype=torch.bfloat16, device=hidden.device)
        scratch = self._alloc_scratch(hidden.device)
        _ergo_exlr8_ep8_prefill_single_pass_op(
            hidden,
            ids,
            weights,
            valid_tokens,
            ex.w_up,
            ex.w_dn,
            stage_buf,
            ex.host_w_up,
            ex.host_w_dn,
            ex.signs_in,
            ex.up_su_block,
            ex.suh_in,
            ex.svh_up,
            ex.suh_dn,
            ex.svh_dn,
            self.out_norm,
            ex.global_to_local,
            all_e2s,
            ex.active_slots,
            out_bf16,
            scratch,
            self.bits_up,
            self.bits_dn,
            self.codebook,
            self.max_slots,
            self.up_bytes,
            self.dn_bytes,
            self.eps,
            self.extra_scale,
            self.eff_mode,
            self.eff_bm,
            self.eff_br,
            self.eff_ksplit_up,
            self.eff_ksplit_dn,
            self.quant_cap,
        )
        return out_bf16

    def __call__(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        valid_tokens: torch.Tensor | None = None,
        *,
        live_tokens: torch.Tensor | None = None,
        stage_buf: torch.Tensor | None = None,
        dyn_plan_buf: torch.Tensor | None = None,
        accum_freq: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vt = valid_tokens if valid_tokens is not None else live_tokens
        ex = self.experts

        if self.is_elastic_ep8:
            if stage_buf is not None and dyn_plan_buf is not None:
                return self.run_single_pass_all(
                    hidden,
                    ids,
                    weights,
                    vt,
                    stage_buf=stage_buf,
                    dyn_plan_buf=dyn_plan_buf,
                    accum_freq=accum_freq,
                    out=out,
                )
            out_bf16 = out if out is not None else torch.empty((self.max_tokens, self.hidden), dtype=torch.bfloat16, device=hidden.device)
            scratch = self._alloc_scratch(hidden.device)
            pinned_mask = getattr(ex, "pinned_mask", None)
            sensitivity_row = getattr(ex, "sensitivity_row", None)
            # Decode-only CPU hybrid mailbox binding (T <= 128; prefill always stays GPU-only!).
            cpu_scratch: list[torch.Tensor] = []
            if (
                self.max_tokens <= 128
                and self.eff_mode in ("dec_fp16", "dec_fp8")
                and getattr(ex, "cpu_mailbox", None) is not None
                and getattr(ex, "cpu_seq_dev", None) is not None
                and getattr(ex, "cpu_cold_meta", None) is not None
                and getattr(ex, "cpu_cold_tok_ids", None) is not None
            ):
                cpu_scratch = [ex.cpu_mailbox, ex.cpu_seq_dev, ex.cpu_cold_meta, ex.cpu_cold_tok_ids]
                if getattr(ex, "route_log_counts", None) is not None:
                    cpu_scratch.append(ex.route_log_counts)
                    if getattr(ex, "cpu_hot_masks", None) is not None:
                        cpu_scratch.append(ex.cpu_hot_masks)
            if self.parallax_lfu:
                lfu_scratch = self._alloc_lfu_scratch(hidden.device)
                eff_max_promote = int(self.lfu_max_promote)
                eff_admit = int(self.lfu_admit_threshold)
                if cpu_scratch:
                    eff_max_promote, eff_admit = resolve_cpu_moe_promote_cfg(eff_max_promote, eff_admit)
                _ergo_exlr8_ep8_decode_parallax_op(
                    hidden,
                    ids,
                    weights,
                    vt,
                    ex.w_up,
                    ex.w_dn,
                    ex.host_w_up,
                    ex.host_w_dn,
                    ex.signs_in,
                    ex.up_su_block,
                    ex.suh_in,
                    ex.svh_up,
                    ex.suh_dn,
                    ex.svh_dn,
                    self.out_norm,
                    ex.global_to_local,
                    ex.active_slots,
                    ex.expert_to_slot,
                    ex.slot_to_expert,
                    ex.slot_stamp,
                    ex.freq_table,
                    ex.last_seen,
                    ex.slot_born,
                    ex.cooldown,
                    ex.lfu_meta,
                    ex.layer_epoch,
                    pinned_mask,
                    sensitivity_row,
                    out_bf16,
                    scratch,
                    lfu_scratch,
                    cpu_scratch,
                    int(ex.num_global_experts),
                    self.e_local,
                    self.max_slots,
                    self.up_bytes,
                    self.dn_bytes,
                    self.bits_up,
                    self.bits_dn,
                    self.codebook,
                    int(self.k_spare),
                    eff_max_promote,
                    int(self.lfu_reset_window),
                    int(self.lfu_cooldown),
                    int(self.lfu_min_tenure),
                    eff_admit,
                    self.eps,
                    self.extra_scale,
                    self.eff_mode,
                    self.eff_bm,
                    self.eff_br,
                    self.eff_ksplit_up,
                    self.eff_ksplit_dn,
                    self.quant_cap,
                    int(self.moe_layer_idx),
                    int(getattr(ex, "ep_rank", 0)),
                    int(self.cpu_overflow_max),
                    float(self.cpu_a_gpu),
                    float(self.cpu_b_gpu),
                    float(self.cpu_a_cpu),
                    float(self.cpu_b_cpu),
                    float(self.cpu_sync_us),
                )
                return out_bf16
            lru_scratch = [
                torch.empty((self.e_local,), dtype=torch.int32, device=hidden.device),
                torch.empty((self.e_local,), dtype=torch.int32, device=hidden.device),
                torch.empty((1,), dtype=torch.int32, device=hidden.device),
            ]
            _ergo_exlr8_ep8_decode_lru_op(
                hidden,
                ids,
                weights,
                vt,
                ex.w_up,
                ex.w_dn,
                ex.host_w_up,
                ex.host_w_dn,
                ex.signs_in,
                ex.up_su_block,
                ex.suh_in,
                ex.svh_up,
                ex.suh_dn,
                ex.svh_dn,
                self.out_norm,
                ex.global_to_local,
                ex.active_slots,
                ex.expert_to_slot,
                ex.slot_to_expert,
                ex.slot_stamp,
                ex.lru_clock,
                pinned_mask,
                sensitivity_row,
                out_bf16,
                scratch,
                lru_scratch,
                cpu_scratch,
                int(ex.num_global_experts),
                self.e_local,
                int(getattr(ex, "static_hot", 0)),
                self.max_slots,
                self.up_bytes,
                self.dn_bytes,
                self.bits_up,
                self.bits_dn,
                self.codebook,
                int(self.allow_evict),
                self.eps,
                self.extra_scale,
                self.eff_mode,
                self.eff_bm,
                self.eff_br,
                self.eff_ksplit_up,
                self.eff_ksplit_dn,
                self.quant_cap,
                int(self.moe_layer_idx),
                int(getattr(ex, "ep_rank", 0)),
                int(self.cpu_overflow_max),
                float(self.cpu_a_gpu),
                float(self.cpu_b_gpu),
                float(self.cpu_a_cpu),
                float(self.cpu_b_cpu),
                float(self.cpu_sync_us),
            )
            return out_bf16

        # All-VRAM EXLR8-V2 (mul1) path
        out_bf16 = out if out is not None else torch.empty((self.max_tokens, self.hidden), dtype=torch.bfloat16, device=hidden.device)
        scratch = self._alloc_scratch(hidden.device)
        _ergo_exlr8_ep8_moe_op(
            hidden,
            ids,
            weights,
            vt,
            ex.w_up,
            ex.w_dn,
            ex.signs_in,
            ex.up_su_block,
            ex.svh_up,
            ex.suh_dn,
            ex.svh_dn,
            self.out_norm,
            ex.global_to_local,
            out_bf16,
            scratch,
            self.bits,
            self.eps,
            self.extra_scale,
            self.eff_mode,
            self.eff_bm,
            self.eff_br,
            self.eff_ksplit_up,
            self.eff_ksplit_dn,
            self.quant_cap,
        )
        return out_bf16


@torch.library.custom_op(
    "flare::ergo_exlr8_shared_mlp",
    mutates_args=("out_bf16", "scratch"),
)
def _ergo_exlr8_shared_mlp_op(
    hidden: torch.Tensor,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    signs_in: torch.Tensor,
    up_su_block: torch.Tensor,
    svh_up: torch.Tensor,
    suh_dn: torch.Tensor,
    svh_dn: torch.Tensor,
    sorted_ridx: torch.Tensor,
    tasks: torch.Tensor,
    num_tasks: torch.Tensor,
    out_bf16: torch.Tensor,
    scratch: list[torch.Tensor],
    bits: int,
    exec_mode: str,
    bm: int,
    br: int,
    ksplit_up: int,
    ksplit_dn: int,
    quant_cap: float,
) -> None:
    run_exlr8_shared_mlp(
        hidden,
        w_up=w_up,
        w_dn=w_dn,
        signs_in=signs_in,
        up_su_block=up_su_block,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        sorted_ridx=sorted_ridx,
        tasks=tasks,
        num_tasks=num_tasks,
        x_rot_buf=scratch[0],
        x_sc=scratch[1],
        act_rot_buf=scratch[2],
        act_sc=scratch[3],
        sk_buf=None if scratch[4].numel() <= 1 else scratch[4],
        out_bf16=out_bf16,
        bits=int(bits),
        mode=str(exec_mode),
        bm=int(bm),
        br=int(br),
        ksplit_up=int(ksplit_up),
        ksplit_dn=int(ksplit_dn),
        quant_cap=float(quant_cap),
    )


@_ergo_exlr8_shared_mlp_op.register_fake
def _fake_ergo_exlr8_shared_mlp_op(
    hidden,
    w_up,
    w_dn,
    signs_in,
    up_su_block,
    svh_up,
    suh_dn,
    svh_dn,
    sorted_ridx,
    tasks,
    num_tasks,
    out_bf16,
    scratch,
    bits,
    exec_mode,
    bm,
    br,
    ksplit_up,
    ksplit_dn,
    quant_cap,
) -> None:
    return None


class PreparedExlr8SharedMLP:
    """Native single-expert K3/K4 mul1 shared MLP runner (reclaims +629.7 MiB/GPU, zero double-quant)."""

    def __init__(self, source: torch.Tensor, shared_weights: Any, *, mode: str = "auto") -> None:
        self.shared = shared_weights
        self.max_tokens = int(source.shape[0])
        self.hidden = int(source.shape[1])
        self.inter = int(shared_weights.local_inter)
        self.bits = int(shared_weights.bits)
        self.device = source.device
        load_exlr8_ep8_functions(self.device)

        plan = dict(_upstream_select_shared_plan(self.max_tokens, self.bits))
        if plan["mode"] in ("prefill_f16acc", "prefill_f32acc"):
            acc = resolve_exlr8_prefill_acc()
            plan["mode"] = "prefill_f32acc" if acc == "f32acc" else "prefill_f16acc"
        self.eff_mode = str(plan["mode"] if mode == "auto" else mode)
        self.eff_bm = int(plan["bm"])
        self.eff_br = int(plan["br"])
        self.eff_ksplit_up = int(plan["ksplit_up"])
        self.eff_ksplit_dn = int(plan["ksplit_dn"])
        self.quant_cap = float(plan["quant_cap"])
        self.max_ksplit = max(self.eff_ksplit_up, self.eff_ksplit_dn, 1)
        self.fp8_only_ws = self.eff_mode != "dec_fp16"

        # Zero-copy 2D views matching [E_local=1, ...] kernel layout
        self.w_up = shared_weights.up_packed_tiles.view(torch.uint8).reshape(1, -1)
        self.w_dn = shared_weights.down_packed_tiles.view(torch.uint8).reshape(1, -1)
        self.signs_in = shared_weights.signs_in
        self.up_su_block = shared_weights.up_su_block.reshape(1, -1)
        self.svh_up = shared_weights.up_svh.reshape(1, -1)
        self.suh_dn = shared_weights.down_suh.reshape(1, -1)
        self.svh_dn = shared_weights.materialize_down_sv().reshape(1, -1)

        sr, tsk, nt = build_shared_static_tasks(self.max_tokens, self.eff_bm, self.device)
        self.sorted_ridx = persistent_copy(sr)
        self.tasks = persistent_copy(tsk)
        self.num_tasks = persistent_copy(nt)

    def functional(self, session=None):
        return self

    def _alloc_scratch(self, device: torch.device) -> list[torch.Tensor]:
        n_bc_h = self.hidden // 128
        n_bc_i = self.inter // 128
        rot_dtype = torch.uint8 if self.fp8_only_ws else torch.int16
        if self.max_ksplit > 1 and self.eff_mode in ("dec_fp16", "dec_fp8"):
            sk_cols = max(self.eff_ksplit_up * self.inter, self.eff_ksplit_dn * self.hidden)
            sk_buf = torch.empty((self.max_tokens, sk_cols), dtype=torch.float32, device=device)
        else:
            sk_buf = torch.empty((1,), dtype=torch.float32, device=device)
        return [
            torch.empty((self.max_tokens, self.hidden), dtype=rot_dtype, device=device),
            torch.empty((self.max_tokens, n_bc_h), dtype=torch.float32, device=device),
            torch.empty((self.max_tokens, self.inter), dtype=rot_dtype, device=device),
            torch.empty((self.max_tokens, n_bc_i), dtype=torch.float32, device=device),
            sk_buf,
        ]

    def __call__(self, hidden: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        out_bf16 = (
            out
            if out is not None
            else torch.empty((self.max_tokens, self.hidden), dtype=torch.bfloat16, device=hidden.device)
        )
        scratch = self._alloc_scratch(hidden.device)
        _ergo_exlr8_shared_mlp_op(
            hidden,
            self.w_up,
            self.w_dn,
            self.signs_in,
            self.up_su_block,
            self.svh_up,
            self.suh_dn,
            self.svh_dn,
            self.sorted_ridx,
            self.tasks,
            self.num_tasks,
            out_bf16,
            scratch,
            self.bits,
            self.eff_mode,
            self.eff_bm,
            self.eff_br,
            self.eff_ksplit_up,
            self.eff_ksplit_dn,
            self.quant_cap,
        )
        return out_bf16
