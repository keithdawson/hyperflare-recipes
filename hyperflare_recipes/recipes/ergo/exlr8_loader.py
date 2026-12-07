# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""EXLR8 v4 manifest parser and EP8 / EP2xTP4 / TP8 all-VRAM loader for Amazon-FMR/Ergo.

Supports ``kindlingai/amazon-ergo-exlr8-k2-k3-k4`` (uniform K2, uniform K3, per-layer K2/K3
hybrid via ``k3_layers`` / ``FLARE_ERGO_EXLR8_K3_LAYERS``, and arbitrary mixed ``exlr8-v4-manifest``
JSON files) using the ``mul1`` (``0x83DCD12D``, FP8 E4M3) trellis codebook:

- **Default Target Geometry:** ``EP8`` ALL-VRAM (``ep_size=8, tp_size=1``,
  ``32`` full experts/rank, ``local_inter=4096``, ``is_all_resident=True``, ``0`` PCIe cold
  offload, ``0`` ``route_reduce``, ``0`` ``ep8_stage_buf``):
    * Pure K2: ``32 * 16 MiB * 63L = 31.50 GiB/GPU`` routed + Row-FP8 shared/dense/head +
      MappedHost BF16 embedding + Row-FP8 ``Ergo-dspark`` -> ``~0.99M`` all-hot GPU KV + 256G Selene DRAM.
    * Per-layer K2/K3 hybrid (e.g. ``k3_layers="1-4,60-63"``): ``+256 MiB/GPU`` per K3 layer,
      staying 100% VRAM-resident with ``512k+`` all-hot GPU KV.
- **Secondary Topologies:** ``EP2xTP4`` (``128`` local experts, ``1024`` inter, ``4 MiB/slot`` @ K2)
  and ``TP8`` (``256`` experts, ``512`` inter, ``2 MiB/slot`` @ K2), plus optional Elastic VMM v2
  shrink (``initial_active_slots == num_local_experts``) if ``FLARE_ERGO_EXLR8_ELASTIC_MIN_SLOTS`` is set.
- **Shared Experts (Day-1 Row-FP8):**
    * Primary self-contained path: dequantizes ``shared.trellis.{up,down}.mul1`` from ``.k3`` (or ``.k4``)
      to rank-local BF16 -> packs into ``RowFP8Weight`` (reusing battle-tested ``PreparedRowFP8Relu2MLP``).
    * Optional exact-BF16 path: ``FLARE_ERGO_EXLR8_SHARED_BF16_FROM=/path/to/Ergo-TFQ-Balanced``
      reads untouched BF16 ``shared_{up,down}_proj`` -> packs into ``RowFP8Weight``.
    * Native ``Exlr8SharedExpertWeights`` + ``to_b12x_trellis_linear_{up,down}()`` also retained.

Loader <-> kernel (``ergo_exlr8_ep8_sm89.cu``) per-layer ``EP8`` tensor contract:
  * ``w_up``:    uint8 ``[32, 32 * half_bytes]`` (contiguous ``8 MiB/exp`` @ K2, ``12 MiB/exp`` @ K3),
                 zero-copy int16 view ``up_packed_tiles`` ``[32, 32, 512, 8, 16*bits]`` (``up_order="grouped"``)
  * ``w_dn``:    uint8 ``[32, 32 * half_bytes]`` (contiguous ``8 MiB/exp`` @ K2, ``12 MiB/exp`` @ K3),
                 zero-copy int16 view ``down_packed_tiles`` ``[32, 32, 64, 8, 8, 16*bits]`` (``down_order="item128"``)
  * ``signs_in`` / ``signs_out``:         int8 ``[8192]`` (layer-shared)
  * ``up_su_block`` / ``down_sv_block``:  float16 ``[32, 64]`` (factored 128-block scales)
  * ``suh_up``:  float16 ``[32, 8192]``   (materialized ``signs_in * repeat(up_su_block, 128)``)
  * ``svh_up``:  float16 ``[32, 4096]``   (intermediate channel scales/signs)
  * ``suh_dn``:  float16 ``[32, 4096]``   (intermediate channel scales/signs)
  * ``svh_dn``:  float16 ``[32, 8192]``   (materialized ``signs_out * repeat(down_sv_block, 128)``)
  * ``out_norm``: float32 ``[32, 8192]``  (EP8-sharded ``expert_output_norm.scale``)
  * ``global_to_local``: int32 ``[256]``  (``-1`` remote, ``0..31`` local)
  * ``bits``: ``2`` or ``3`` (uniform/per-layer hybrid), ``mul1_codebook = 0x83DCD12D``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ignition.preparation.persistent import (
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .residual import residual_coefficients
from .tfq5_weights import ep2tp4_topology

EXLR8_MANIFEST_FORMAT = "exlr8-v4-manifest"
EXLR8_MUL1_CODEBOOK_NAME = "mul1"
EXLR8_MUL1_CODEBOOK_ID = 0x83DCD12D
EXL3_MCG_CODEBOOK_NAME = "mcg"
EXL3_MCG_CODEBOOK_ID = 0xCBAC1FED
EXLR8_HADAMARD_BLOCK = 128
EXLR8_TILE_DIM = 16
EXLR8_UP_ORDER = "grouped"
EXLR8_DOWN_ORDER = "item128"
EXLR8_DEFAULT_MANIFEST = "manifests/exlr8-manifest-k2.json"
CUDA_VMM_GRANULARITY_BYTES = 2 << 20


def half_payload_bytes(hidden_size: int, bits: int) -> int:
    """Byte size of one 128-channel EXLR8 trellis half (128 x hidden_size at ``bits`` bpw)."""
    if hidden_size <= 0 or hidden_size % EXLR8_HADAMARD_BLOCK != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 128, got {hidden_size}")
    if bits not in (2, 3, 4):
        raise ValueError(f"EXLR8 mul1 supports K2/K3/K4, got bits={bits}")
    return (hidden_size * EXLR8_HADAMARD_BLOCK * bits) // 8


def parse_layer_set_spec(raw: str | set[int] | list[int] | tuple[int, ...] | None) -> frozenset[int]:
    """Parse layer spec like ``'1-4,60-63'`` or ``{1, 2, 63}`` into a frozenset of layer indices."""
    if raw is None:
        return frozenset()
    if isinstance(raw, (set, frozenset, list, tuple)):
        return frozenset(int(x) for x in raw)
    text = str(raw).strip()
    if not text or text.lower() in ("none", "off", "0"):
        return frozenset()
    out: set[int] = set()
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            if b < a:
                raise ValueError(f"invalid descending layer range {tok!r}")
            out.update(range(a, b + 1))
        else:
            out.add(int(tok))
    return frozenset(out)


def is_exl3_mcg_snapshot(snapshot: str | Path) -> bool:
    """Return True if ``snapshot`` is a Mia-AiLab ExLlamaV3 v1.2.0 ``mcg`` Ergo checkpoint."""
    root = Path(snapshot)
    if not root.is_dir():
        return False
    cfg_path = root / "config.json"
    if not cfg_path.is_file() or not (root / "model-experts-01.safetensors").is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(cfg, dict) or cfg.get("model_type") != "ergo":
        return False
    quant = cfg.get("quantization_config")
    return (
        isinstance(quant, dict)
        and quant.get("quant_method") == "exl3"
        and str(quant.get("codebook", "")).strip().lower() == EXL3_MCG_CODEBOOK_NAME
    )


def load_ergo_pin_file(path: str | Path) -> tuple[dict[str, Any], str]:
    """Load an Improvement 3 work-domain pin JSON file and return ``(parsed_dict, sha256_hex)``."""
    p = Path(path)
    raw = p.read_bytes()
    sha256_hex = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("layers"), dict):
        raise ValueError(f"invalid Ergo pin file {p}: expected JSON object with 'layers' dict")
    return data, sha256_hex


def load_ergo_sensitivity_table(
    path: str | Path, *, num_layers: int = 63, num_experts: int = 256
) -> tuple[np.ndarray, str]:
    """Load an Improvement 2.6 ``[num_layers, num_experts]`` float32 sensitivity table."""
    p = Path(path)
    raw = p.read_bytes()
    sha256_hex = hashlib.sha256(raw).hexdigest()
    expected_bytes = num_layers * num_experts * 4
    if len(raw) == expected_bytes and not raw.startswith((b"{", b"[")):
        arr = np.frombuffer(raw, dtype=np.float32).reshape(num_layers, num_experts).copy()
        arr = np.where(np.isfinite(arr) & (arr >= 0.0), arr, 0.0).astype(np.float32)
        return arr, sha256_hex
    data = json.loads(raw.decode("utf-8"))
    arr = np.zeros((num_layers, num_experts), dtype=np.float32)
    if isinstance(data, dict) and isinstance(data.get("layers"), dict):
        layers = data["layers"]
        for li in range(num_layers):
            row = layers.get(str(li + 1))
            if isinstance(row, list):
                n = min(num_experts, len(row))
                vals = np.asarray(row[:n], dtype=np.float32)
                arr[li, :n] = np.where(np.isfinite(vals) & (vals >= 0.0), vals, 0.0)
        return arr, sha256_hex
    rows = data.get("table") if isinstance(data, dict) else data
    if isinstance(rows, list):
        for li in range(min(num_layers, len(rows))):
            row = rows[li]
            if isinstance(row, list):
                n = min(num_experts, len(row))
                vals = np.asarray(row[:n], dtype=np.float32)
                arr[li, :n] = np.where(np.isfinite(vals) & (vals >= 0.0), vals, 0.0)
        return arr, sha256_hex
    raise ValueError(f"invalid Ergo sensitivity file {p}: expected 63x256 raw f32 or JSON layers/table")


def resolve_exl3_pin_layout(
    *,
    pin_data: dict[str, Any] | None,
    layer_index: int,
    ep_rank: int,
    e_local: int,
    max_slots: int,
    min_slots: int | None,
    fallback_counts: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Compute initial ``(slot_to_expert, expert_to_slot, pinned_mask_u64, freq_seed_i16)`` for one layer/rank.

    When ``pin_data`` is ``None``, returns exact stock index-order placement (``0..max_slots-1``),
    ``pinned_mask_u64 = 0``, and zero ``freq_seed``. When ``pin_data`` is provided:
      * Maps global expert IDs to this rank's contiguous slice ``[ep_rank*e_local .. (ep_rank+1)*e_local)``.
      * Places top ``pin_count = min_slots`` local experts into slots ``0 .. pin_count-1`` (protected
        from both TinyLFU eviction via ``pinned_mask_u64`` and Elastic VMM upper-band shrink).
      * Fills any shortfall from ``fallback_counts`` (Hugh's general counts) then ascending local ID.
      * Places the next ``max_slots - pin_count`` ranked experts into slots ``pin_count .. max_slots-1``.
      * Seeds ``freq_table`` scaled into ``[1..64]`` so TinyLFU starts warm and periodic halving adapts.
    """
    if pin_data is None:
        s2e = np.arange(max_slots, dtype=np.int32)
        e2s = np.full((e_local,), -1, dtype=np.int32)
        e2s[:max_slots] = s2e
        return s2e, e2s, 0, np.zeros((e_local,), dtype=np.int16)

    base_ge = ep_rank * e_local
    end_ge = base_ge + e_local
    entries = (pin_data.get("layers") or {}).get(str(layer_index), [])
    ranked: list[tuple[int, float]] = []
    seen = [False] * e_local
    for idx, item in enumerate(entries):
        if isinstance(item, dict):
            ge = int(item["expert"])
            cnt = max(0.0, float(item.get("count", max(1, len(entries) - idx))))
        else:
            ge = int(item)
            cnt = float(max(1, len(entries) - idx))
        if base_ge <= ge < end_ge:
            le = ge - base_ge
            if not seen[le]:
                seen[le] = True
                ranked.append((le, cnt))

    # Optional fallback from Hugh's general counts if rank list has fewer than e_local entries.
    if len(ranked) < e_local and fallback_counts is not None:
        counts_all = fallback_counts.get("counts_all")
        if isinstance(counts_all, list) and 0 <= (layer_index - 1) < len(counts_all):
            fb_row = counts_all[layer_index - 1]
        else:
            layers_map = fallback_counts.get("layers") or (counts_all if isinstance(counts_all, dict) else {})
            fb_row = layers_map.get(str(layer_index)) or layers_map.get(f"layer_{layer_index}")
        if isinstance(fb_row, list) and len(fb_row) >= end_ge:
            fb_local = [
                (le, max(0.0, float(fb_row[base_ge + le])))
                for le in range(e_local)
                if not seen[le]
            ]
            fb_local.sort(key=lambda pair: (-pair[1], pair[0]))
            for le, cnt in fb_local:
                seen[le] = True
                ranked.append((le, cnt * 0.01))

    for le in range(e_local):
        if not seen[le]:
            ranked.append((le, 0.0))

    s2e = np.full((max_slots,), -1, dtype=np.int32)
    e2s = np.full((e_local,), -1, dtype=np.int32)
    for slot, (le, _cnt) in enumerate(ranked[:max_slots]):
        s2e[slot] = le
        e2s[le] = slot

    pin_count = min(int(min_slots) if min_slots is not None else 0, max_slots, e_local, 64)
    pinned_mask_u64 = ((1 << pin_count) - 1) if pin_count > 0 else 0

    freq_seed = np.zeros((e_local,), dtype=np.int16)
    max_score = max((cnt for _le, cnt in ranked), default=0.0)
    if max_score > 0.0:
        for le, cnt in ranked:
            if cnt > 0.0:
                scaled = int(round((cnt / max_score) * 63.0)) + 1
                freq_seed[le] = min(64, max(1, scaled))
    else:
        for pos, (le, _cnt) in enumerate(ranked[:max_slots]):
            freq_seed[le] = max(1, 64 - pos)
    return s2e, e2s, pinned_mask_u64, freq_seed


def resolve_exl3_elastic_slots(
    *,
    num_local_experts: int = 32,
    up_slot_bytes: int = 8 << 20,
    down_slot_bytes: int = 12 << 20,
) -> tuple[int, int]:
    """Resolve ``(max_slots, elastic_min_slots)`` for Mia-AiLab EXL3 EP8 Elastic VMM v2.

    Defaults to ``S = 29 <-> 12`` (``band_quantum = 1``, exact 2 MiB VMM alignment on
    ``8 MiB`` up + ``12 MiB`` down = ``20 MiB/slot``). Override via
    ``FLARE_ERGO_EXL3_HOT_SLOTS`` and ``FLARE_ERGO_EXL3_MIN_SLOTS``.
    """
    raw_hot = (
        os.environ.get("FLARE_ERGO_EXL3_HOT_SLOTS", "").strip()
        or os.environ.get("FLARE_ERGO_EP8_MAX_SLOTS", "").strip()
    )
    raw_min = (
        os.environ.get("FLARE_ERGO_EXL3_MIN_SLOTS", "").strip()
        or os.environ.get("FLARE_ERGO_EP8_MIN_SLOTS", "").strip()
    )
    default_hot = (
        min(num_local_experts, 30)
        if num_local_experts <= 32
        else min(num_local_experts, max(30, num_local_experts - 6))
    )
    max_slots = int(raw_hot) if raw_hot else default_hot
    default_min = (
        min(max_slots - 1, 12)
        if num_local_experts <= 32
        else min(max_slots - 1, max(12, (num_local_experts * 3) // 8))
    )
    min_slots = int(raw_min) if raw_min else default_min
    if not (0 < max_slots <= num_local_experts):
        raise ValueError(f"FLARE_ERGO_EXL3_HOT_SLOTS={max_slots} must be in (0, {num_local_experts}]")
    if not (0 < min_slots < max_slots):
        raise ValueError(f"FLARE_ERGO_EXL3_MIN_SLOTS={min_slots} must be in (0, {max_slots})")
    for label, sb in (("w_up", up_slot_bytes), ("w_dn", down_slot_bytes)):
        if (min_slots * sb) % CUDA_VMM_GRANULARITY_BYTES != 0:
            raise ValueError(f"EXL3 elastic {label} base bytes ({min_slots * sb}) must be 2 MiB-aligned")
        if sb % CUDA_VMM_GRANULARITY_BYTES != 0:
            raise ValueError(f"EXL3 elastic {label} band_quantum=1 bytes ({sb}) must be 2 MiB-aligned")
    return max_slots, min_slots


def resolve_exl3_stage_slots(
    *, num_local_experts: int = 32, max_slots: int = 30, min_slots: int = 12
) -> int:
    """Number of 20 MiB cold-expert slots in dynamic prefill ``stage_buf`` (E-11: 21 slots = 420 MiB in graph_pool)."""
    raw = os.environ.get("FLARE_ERGO_EXL3_STAGE_SLOTS", "").strip()
    default_slots = min(num_local_experts, max(21, num_local_experts - min_slots + 1))
    val = int(raw) if raw else default_slots
    return max(1, min(num_local_experts, val))


def is_exlr8_snapshot(snapshot: str | Path) -> bool:
    """Return True if ``snapshot`` is a KindlingAI EXLR8 v4 Ergo checkpoint directory."""
    root = Path(snapshot)
    if not root.is_dir():
        return False
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        return False
    if not (root / "dense" / "exlr8-vocab.safetensors").is_file():
        return False
    manifests_dir = root / "manifests"
    experts_dir = root / "experts"
    if not manifests_dir.is_dir() or not experts_dir.is_dir():
        return False
    if not any(manifests_dir.glob("exlr8-manifest-*.json")):
        return False
    if not any(experts_dir.glob("exlr8-layer-*.index.safetensors")):
        return False
    try:
        cfg = json.loads(cfg_path.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(cfg, dict) and cfg.get("model_type") == "ergo"


def resolve_exlr8_manifest_path(
    snapshot: str | Path,
    manifest: str | Path | None = None,
) -> Path:
    """Resolve an EXLR8 manifest path from argument, ``FLARE_ERGO_EXLR8_MANIFEST``, or default K2."""
    root = Path(snapshot)
    raw = str(manifest).strip() if manifest is not None else os.environ.get("FLARE_ERGO_EXLR8_MANIFEST", "").strip()
    if not raw:
        candidate = root / EXLR8_DEFAULT_MANIFEST
        if candidate.is_file():
            return candidate
        found = sorted((root / "manifests").glob("exlr8-manifest-*.json"))
        if not found:
            raise FileNotFoundError(f"no EXLR8 manifest found under {root / 'manifests'}")
        return found[0]
    shorthand = raw.lower()
    if shorthand in ("k2", "k3", "k4", "2", "3", "4"):
        tag = shorthand if shorthand.startswith("k") else f"k{shorthand}"
        candidate = root / "manifests" / f"exlr8-manifest-{tag}.json"
        if not candidate.is_file():
            raise FileNotFoundError(f"EXLR8 manifest {candidate} not found")
        return candidate
    p = Path(raw)
    if p.is_file():
        return p
    for rel in (root / raw, root / "manifests" / raw):
        if rel.is_file():
            return rel
    raise FileNotFoundError(f"EXLR8 manifest {raw!r} not found under {root}")


@dataclass(frozen=True)
class Exlr8LayerSpec:
    """Per-layer bitwidth plan parsed from an ``exlr8-v4-manifest``."""

    layer_index: int
    up_bits: tuple[tuple[int, ...], ...]
    down_bits: tuple[tuple[int, ...], ...]
    shared_up_bits: tuple[int, ...]
    shared_down_bits: tuple[int, ...]

    @property
    def uniform_routed_bits(self) -> int | None:
        widths = self.required_routed_widths
        return next(iter(widths)) if len(widths) == 1 else None

    @property
    def uniform_shared_bits(self) -> int | None:
        widths = self.required_shared_widths
        return next(iter(widths)) if len(widths) == 1 else None

    @property
    def required_routed_widths(self) -> frozenset[int]:
        out: set[int] = set()
        for row in self.up_bits:
            out.update(row)
        for row in self.down_bits:
            out.update(row)
        return frozenset(out)

    @property
    def required_shared_widths(self) -> frozenset[int]:
        return frozenset(self.shared_up_bits) | frozenset(self.shared_down_bits)

    def routed_bytes(self, hidden_size: int) -> int:
        total = 0
        for row in self.up_bits:
            for b in row:
                total += half_payload_bytes(hidden_size, b)
        for row in self.down_bits:
            for b in row:
                total += half_payload_bytes(hidden_size, b)
        return total

    def shared_bytes(self, hidden_size: int) -> int:
        return sum(half_payload_bytes(hidden_size, b) for b in self.shared_up_bits) + sum(
            half_payload_bytes(hidden_size, b) for b in self.shared_down_bits
        )


@dataclass(frozen=True)
class Exlr8Manifest:
    """Parsed and validated ``exlr8-v4-manifest`` with on-disk shard verification and K2/K3 hybrid support."""

    snapshot: Path
    manifest_path: Path
    format: str
    model: str
    name: str
    version: str
    set_id: str
    rule: str
    source: str
    hidden_size: int
    moe_intermediate_size: int
    shared_intermediate_size: int
    nh: int
    shared_nh: int
    num_experts: int
    layers: dict[int, Exlr8LayerSpec]
    available_widths: frozenset[int]
    k3_layers: frozenset[int] = frozenset()
    shared_bits_fallback_from: int | None = None

    @property
    def layer_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self.layers.keys()))

    @property
    def uniform_routed_bits(self) -> int | None:
        widths: set[int] = set()
        for spec in self.layers.values():
            widths.update(spec.required_routed_widths)
        return next(iter(widths)) if len(widths) == 1 else None

    @property
    def uniform_shared_bits(self) -> int | None:
        widths: set[int] = set()
        for spec in self.layers.values():
            widths.update(spec.required_shared_widths)
        return next(iter(widths)) if len(widths) == 1 else None

    def layer_bits(self, layer_index: int) -> int | None:
        return self.layers[layer_index].uniform_routed_bits

    @property
    def total_routed_bytes(self) -> int:
        return sum(spec.routed_bytes(self.hidden_size) for spec in self.layers.values())

    @property
    def total_shared_bytes(self) -> int:
        return sum(spec.shared_bytes(self.hidden_size) for spec in self.layers.values())

    def per_gpu_routed_bytes(self, world_size: int = 8) -> int:
        return self.total_routed_bytes // world_size

    def per_gpu_shared_bytes(self, world_size: int = 8) -> int:
        return self.total_shared_bytes // world_size

    def per_gpu_side_bytes(
        self, *, world_size: int = 8, ep_size: int = 8, materialize_side_vecs: bool = True
    ) -> int:
        e_local = self.num_experts // ep_size
        tp_size = world_size // ep_size
        local_inter = self.moe_intermediate_size // tp_size
        hidden_blocks = self.hidden_size // EXLR8_HADAMARD_BLOCK
        per_layer = (
            2 * self.hidden_size  # signs.in + signs.out (int8)
            + e_local * (2 * hidden_blocks + 2 * local_inter) * 2  # F16 su_block/svh/suh/sv_block
            + e_local * self.hidden_size * 4  # EP-sharded F32 expert_output_norm.scale
        )
        if materialize_side_vecs:
            per_layer += e_local * 2 * self.hidden_size * 2  # materialized suh_up + svh_dn (FP16)
        return len(self.layers) * per_layer

    def layer_index_path(self, layer_index: int) -> Path:
        return self.snapshot / "experts" / f"exlr8-layer-{layer_index:03d}.index.safetensors"

    def layer_trellis_path(self, layer_index: int, bits: int) -> Path:
        return self.snapshot / "experts" / f"exlr8-layer-{layer_index:03d}.k{bits}.safetensors"


def _normalize_half_bits(entry: Any, *, nh: int, where: str) -> tuple[int, ...]:
    if isinstance(entry, int):
        if entry not in (2, 3, 4):
            raise ValueError(f"{where}: unsupported bitwidth {entry!r}")
        return (int(entry),) * nh
    if isinstance(entry, list) and len(entry) == nh and all(isinstance(v, int) and v in (2, 3, 4) for v in entry):
        return tuple(int(v) for v in entry)
    raise ValueError(f"{where}: expected int or list[{nh}] of {{2,3,4}}, got {type(entry).__name__}")


def _available_widths_on_disk(snapshot: Path, layer_indices: list[int]) -> frozenset[int]:
    experts_dir = snapshot / "experts"
    avail: set[int] = set()
    for bits in (2, 3, 4):
        if layer_indices and all(
            (experts_dir / f"exlr8-layer-{idx:03d}.k{bits}.safetensors").is_file() for idx in layer_indices
        ):
            avail.add(bits)
    return frozenset(avail)


def parse_exlr8_manifest(
    snapshot: str | Path,
    manifest: str | Path | None = None,
    *,
    k3_layers: str | set[int] | list[int] | tuple[int, ...] | None = None,
    shared_bits_override: int | None = None,
    allow_shared_fallback: bool = True,
    validate_files: bool = True,
) -> Exlr8Manifest:
    """Parse and validate an ``exlr8-v4-manifest`` JSON file (uniform K2/K3/K4, per-layer K2/K3 hybrid, or custom mixed).

    * ``k3_layers`` (or ``FLARE_ERGO_EXLR8_K3_LAYERS``, e.g. ``"1-4,60-63"``): promotes those MoE
      layers' routed experts to K3 while keeping remaining layers at the manifest's base width.
    * When a published manifest requests ``shared = K4`` and ``.k4.safetensors`` is absent on disk
      while ``.k3.safetensors`` is present, honors ``shared_bits_override`` /
      ``FLARE_ERGO_EXLR8_SHARED_BITS`` or falls back cleanly to K3 shared experts if
      ``allow_shared_fallback=True``.
    """
    root = Path(snapshot).expanduser().resolve()
    manifest_path = resolve_exlr8_manifest_path(root, manifest)
    data = json.loads(manifest_path.read_text())
    if not isinstance(data, dict) or data.get("format") != EXLR8_MANIFEST_FORMAT:
        raise ValueError(f"{manifest_path}: expected format={EXLR8_MANIFEST_FORMAT!r}, got {data.get('format')!r}")
    if data.get("model") != "ErgoForCausalLM":
        raise ValueError(f"{manifest_path}: expected model='ErgoForCausalLM', got {data.get('model')!r}")

    hidden_size = int(data["hidden_size"])
    moe_inter = int(data["moe_intermediate_size"])
    shared_inter = int(data["shared_intermediate_size"])
    nh = int(data["nh"])
    shared_nh = int(data["shared_nh"])
    num_experts = int(data["num_experts"])
    if nh * EXLR8_HADAMARD_BLOCK != moe_inter:
        raise ValueError(f"{manifest_path}: nh={nh} * 128 != moe_intermediate_size={moe_inter}")
    if shared_nh * EXLR8_HADAMARD_BLOCK != shared_inter:
        raise ValueError(f"{manifest_path}: shared_nh={shared_nh} * 128 != shared_intermediate_size={shared_inter}")

    raw_layers = data.get("layers")
    if not isinstance(raw_layers, dict) or not raw_layers:
        raise ValueError(f"{manifest_path}: missing non-empty 'layers' object")

    layer_indices = sorted(int(k) for k in raw_layers.keys())
    layer_set = set(layer_indices)
    avail_widths = _available_widths_on_disk(root, layer_indices)

    raw_k3 = k3_layers if k3_layers is not None else os.environ.get("FLARE_ERGO_EXLR8_K3_LAYERS", "")
    promoted_k3 = parse_layer_set_spec(raw_k3)
    bad_k3 = promoted_k3 - layer_set
    if bad_k3:
        raise ValueError(f"EXLR8 k3_layers {sorted(bad_k3)} are outside manifest MoE layers {layer_indices[0]}..{layer_indices[-1]}")

    env_shared = os.environ.get("FLARE_ERGO_EXLR8_SHARED_BITS", "").strip()
    if shared_bits_override is None and env_shared:
        shared_bits_override = int(env_shared)
    if shared_bits_override is not None and shared_bits_override not in (3, 4):
        raise ValueError(f"EXLR8 shared_bits_override must be 3 or 4, got {shared_bits_override}")

    fallback_from: int | None = None
    layers: dict[int, Exlr8LayerSpec] = {}
    actual_k3_layers: set[int] = set()
    for layer_idx in layer_indices:
        raw_l = raw_layers[str(layer_idx)]
        raw_up = raw_l["up"]
        raw_dn = raw_l["down"]
        if not isinstance(raw_up, list) or len(raw_up) != num_experts:
            raise ValueError(f"{manifest_path}: layer {layer_idx} up must have {num_experts} expert entries")
        if not isinstance(raw_dn, list) or len(raw_dn) != num_experts:
            raise ValueError(f"{manifest_path}: layer {layer_idx} down must have {num_experts} expert entries")
        if layer_idx in promoted_k3:
            up_bits = ((3,) * nh,) * num_experts
            dn_bits = ((3,) * nh,) * num_experts
        else:
            up_bits = tuple(_normalize_half_bits(raw_up[e], nh=nh, where=f"L{layer_idx}.up[{e}]") for e in range(num_experts))
            dn_bits = tuple(_normalize_half_bits(raw_dn[e], nh=nh, where=f"L{layer_idx}.down[{e}]") for e in range(num_experts))

        raw_sh = raw_l["shared"]
        sh_up = _normalize_half_bits(raw_sh["up"], nh=shared_nh, where=f"L{layer_idx}.shared.up")
        sh_dn = _normalize_half_bits(raw_sh["down"], nh=shared_nh, where=f"L{layer_idx}.shared.down")

        if shared_bits_override is not None:
            sh_up = (shared_bits_override,) * shared_nh
            sh_dn = (shared_bits_override,) * shared_nh
        elif validate_files and allow_shared_fallback:
            req_sh = set(sh_up) | set(sh_dn)
            missing_sh = req_sh - set(avail_widths)
            if missing_sh == {4} and 3 in avail_widths:
                fallback_from = 4
                sh_up = tuple(3 if b == 4 else b for b in sh_up)
                sh_dn = tuple(3 if b == 4 else b for b in sh_dn)

        spec = Exlr8LayerSpec(
            layer_index=layer_idx,
            up_bits=up_bits,
            down_bits=dn_bits,
            shared_up_bits=sh_up,
            shared_down_bits=sh_dn,
        )
        if spec.uniform_routed_bits == 3:
            actual_k3_layers.add(layer_idx)
        if validate_files:
            idx_p = root / "experts" / f"exlr8-layer-{layer_idx:03d}.index.safetensors"
            if not idx_p.is_file():
                raise FileNotFoundError(f"missing EXLR8 index file: {idx_p}")
            for bits in sorted(spec.required_routed_widths | spec.required_shared_widths):
                tp = root / "experts" / f"exlr8-layer-{layer_idx:03d}.k{bits}.safetensors"
                if not tp.is_file():
                    raise FileNotFoundError(
                        f"EXLR8 manifest {manifest_path.name} requires k{bits} for layer {layer_idx}, "
                        f"but {tp} is missing on disk (available widths: {sorted(avail_widths)})"
                    )
        layers[layer_idx] = spec

    return Exlr8Manifest(
        snapshot=root,
        manifest_path=manifest_path,
        format=str(data["format"]),
        model=str(data["model"]),
        name=str(data.get("name", manifest_path.stem)),
        version=str(data.get("version", "")),
        set_id=str(data.get("set_id", "")),
        rule=str(data.get("rule", "")),
        source=str(data.get("source", "")),
        hidden_size=hidden_size,
        moe_intermediate_size=moe_inter,
        shared_intermediate_size=shared_inter,
        nh=nh,
        shared_nh=shared_nh,
        num_experts=num_experts,
        layers=layers,
        available_widths=avail_widths,
        k3_layers=frozenset(actual_k3_layers),
        shared_bits_fallback_from=fallback_from,
    )


def resolve_exlr8_topology(
    world_size: int,
    num_experts: int,
    *,
    topology: str | None = None,
) -> tuple[str, int, int]:
    """Return ``(mode, ep_size, tp_size)`` for EXLR8 routed expert sharding.

    Defaults to **``EP8`` ALL-VRAM** (``ep_size=8, tp_size=1``, ``32`` full experts/rank,
    ``0`` ``route_reduce``, ``0`` cold offload) at ``world_size == 8`` when ``num_experts % 8 == 0``.
    Override via ``FLARE_ERGO_EXLR8_TOPOLOGY=ep8|ep2tp4|tp8``.
    """
    raw = (topology if topology is not None else os.environ.get("FLARE_ERGO_EXLR8_TOPOLOGY", "")).strip().lower()
    if not raw:
        if world_size == 8 and num_experts % 8 == 0:
            return ("ep8", 8, 1)
        if world_size == 4 and num_experts % 4 == 0:
            return ("ep", 4, 1)
        if world_size == 8 and num_experts % 2 == 0:
            return ("ep2tp4", 2, 4)
        return ("tp", 1, world_size)
    if raw in ("ep8", "ep4", "ep"):
        if num_experts % world_size != 0:
            raise ValueError(f"EP{world_size} requires num_experts divisible by world_size={world_size}, got E={num_experts}")
        return ("ep8" if world_size == 8 else "ep", world_size, 1)
    if raw in ("ep2tp4", "ep2_tp4", "ep2xtp4"):
        if world_size != 8 or num_experts % 2 != 0:
            raise ValueError(f"EP2xTP4 requires world_size=8 and even num_experts, got world={world_size}, E={num_experts}")
        return ("ep2tp4", 2, 4)
    if raw in ("tp", "tp8", "pure_tp"):
        return ("tp", 1, world_size)
    raise ValueError(f"unsupported FLARE_ERGO_EXLR8_TOPOLOGY={raw!r}; expected 'ep8', 'ep2tp4', or 'tp8'")


def exlr8_local_halves(
    *,
    expert_idx: int,
    layer_index: int,
    nh: int,
    tp_rank: int,
    tp_size: int,
    sharding_mode: str = "contiguous",
) -> tuple[int, ...]:
    """Return the 128-channel half indices owned by ``tp_rank`` for one expert."""
    if nh % tp_size != 0:
        raise ValueError(f"nh={nh} must be divisible by tp_size={tp_size}")
    if tp_size == 1:
        return tuple(range(nh))
    if sharding_mode == "contiguous":
        per = nh // tp_size
        return tuple(range(tp_rank * per, (tp_rank + 1) * per))
    if sharding_mode == "cyclic":
        return tuple(h for h in range(nh) if (nh * expert_idx + h + layer_index) % tp_size == tp_rank)
    raise ValueError(f"unsupported sharding_mode={sharding_mode!r}; expected 'contiguous' or 'cyclic'")


def resolve_exlr8_elastic_min_slots(
    *,
    num_local_experts: int,
    up_slot_bytes: int,
    down_slot_bytes: int,
    topology_mode: str,
) -> int | None:
    """Resolve optional Elastic VMM v2 minimum slots for EXLR8 (default None = 100% all-VRAM zero-offload)."""
    raw = os.environ.get("FLARE_ERGO_EXLR8_ELASTIC_MIN_SLOTS", "").strip()
    if not raw or raw.lower() in ("0", "none", "off", "false"):
        return None
    min_slots = int(raw)
    band_quantum = 1 if topology_mode in ("ep8", "ep") else (4 if topology_mode == "ep2tp4" else 8)
    if not (0 < min_slots < num_local_experts):
        raise ValueError(
            f"FLARE_ERGO_EXLR8_ELASTIC_MIN_SLOTS={min_slots} must be in (0, {num_local_experts})"
        )
    if (num_local_experts - min_slots) % band_quantum != 0:
        raise ValueError(
            f"EXLR8 elastic (num_local_experts={num_local_experts} - min_slots={min_slots}) "
            f"must be divisible by band quantum {band_quantum}"
        )
    for label, sb in (("w_up", up_slot_bytes), ("w_dn", down_slot_bytes)):
        if (min_slots * sb) % CUDA_VMM_GRANULARITY_BYTES != 0:
            raise ValueError(f"EXLR8 elastic {label} base bytes ({min_slots * sb}) must be 2 MiB-aligned")
        if (band_quantum * sb) % CUDA_VMM_GRANULARITY_BYTES != 0:
            raise ValueError(f"EXLR8 elastic {label} band bytes ({band_quantum * sb}) must be 2 MiB-aligned")
    return min_slots


def _alloc_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    *,
    persistent: bool = True,
    zeros: bool = False,
) -> torch.Tensor:
    if device.type == "cuda" and persistent:
        return persistent_zeros(shape, dtype=dtype, device=device) if zeros else persistent_empty(shape, dtype=dtype, device=device)
    return torch.zeros(shape, dtype=dtype, device=device) if zeros else torch.empty(shape, dtype=dtype, device=device)


def _copy_tensor(tensor: torch.Tensor, device: torch.device, *, persistent: bool = True) -> torch.Tensor:
    t = tensor.contiguous().to(device=device)
    if device.type == "cuda" and persistent:
        t = persistent_copy(t)
        record_numeric_tensor(t)
    return t


def repack_half_to_b12x_tiles(
    half_tiles_i16: torch.Tensor,
    *,
    projection: str,
    hidden_size: int,
    bits: int,
) -> torch.Tensor:
    """Losslessly convert native EXLR8 half tiles to standard b12x ``[K16, N16, 16*bits]`` int16."""
    h16 = hidden_size // EXLR8_TILE_DIM
    h128 = hidden_size // EXLR8_HADAMARD_BLOCK
    words = 16 * bits
    local_halves = int(half_tiles_i16.shape[0])
    if projection == "up":
        t = half_tiles_i16.reshape(local_halves, h16, 8, words)
        return t.permute(1, 0, 2, 3).reshape(h16, local_halves * 8, words).contiguous()
    if projection == "down":
        t = half_tiles_i16.reshape(local_halves, h128, 8, 8, words)
        return t.permute(0, 2, 1, 3, 4).reshape(local_halves * 8, h16, words).contiguous()
    raise ValueError(f"projection must be 'up' or 'down', got {projection!r}")


@dataclass(frozen=True)
class Exlr8TrellisLinearView:
    """Standard b12x-compatible linear weight contract for SM89 ``mul1`` ``trellis_linear``."""

    packed_tiles: torch.Tensor  # int16 [K16, N16, 16*bits]
    su: torch.Tensor  # float16 [K]
    sv: torch.Tensor  # float16 [N]
    bits: int
    mul1_codebook: int
    in_features: int
    out_features: int
    codebook: str = EXLR8_MUL1_CODEBOOK_NAME


@weight_container((
    "up_packed_tiles",
    "down_packed_tiles",
    "signs_in",
    "up_su_block",
    "up_svh",
    "down_suh",
    "svh_dn",
    "signs_out",
    "down_sv_block",
))
@dataclass(frozen=True)
class Exlr8SharedExpertWeights:
    """Rank-local EXLR8 ``mul1`` trellis shared expert (TP-sharded across ``world_size``)."""

    layer_index: int
    hidden: int
    shared_inter: int
    local_inter: int
    local_halves: int
    bits: int
    up_packed_tiles: torch.Tensor  # int16 [local_halves, H//16, 8, 16*bits] (grouped)
    down_packed_tiles: torch.Tensor  # int16 [local_halves, H//128, 8, 8, 16*bits] (item128)
    signs_in: torch.Tensor  # int8 [H]
    up_su_block: torch.Tensor  # float16 [H//128]
    up_svh: torch.Tensor  # float16 [local_inter]
    down_suh: torch.Tensor  # float16 [local_inter]
    svh_dn: torch.Tensor  # float16 [H] materialized signs_out * down_sv_block
    half_indices: tuple[int, ...]
    signs_out: torch.Tensor | None = None
    down_sv_block: torch.Tensor | None = None
    codebook: str = EXLR8_MUL1_CODEBOOK_NAME
    mul1_codebook: int = EXLR8_MUL1_CODEBOOK_ID
    up_order: str = EXLR8_UP_ORDER
    down_order: str = EXLR8_DOWN_ORDER

    def materialize_up_su(self) -> torch.Tensor:
        return (self.signs_in.to(torch.float16) * self.up_su_block.repeat_interleave(EXLR8_HADAMARD_BLOCK)).contiguous()

    def materialize_down_sv(self) -> torch.Tensor:
        if self.svh_dn is not None:
            return self.svh_dn
        return (self.signs_out.to(torch.float16) * self.down_sv_block.repeat_interleave(EXLR8_HADAMARD_BLOCK)).contiguous()

    def to_b12x_trellis_linear_up(self) -> Exlr8TrellisLinearView:
        return Exlr8TrellisLinearView(
            packed_tiles=repack_half_to_b12x_tiles(
                self.up_packed_tiles, projection="up", hidden_size=self.hidden, bits=self.bits
            ),
            su=self.materialize_up_su(),
            sv=self.up_svh,
            bits=self.bits,
            mul1_codebook=self.mul1_codebook,
            in_features=self.hidden,
            out_features=self.local_inter,
        )

    def to_b12x_trellis_linear_down(self) -> Exlr8TrellisLinearView:
        return Exlr8TrellisLinearView(
            packed_tiles=repack_half_to_b12x_tiles(
                self.down_packed_tiles, projection="down", hidden_size=self.hidden, bits=self.bits
            ),
            su=self.down_suh,
            sv=self.materialize_down_sv(),
            bits=self.bits,
            mul1_codebook=self.mul1_codebook,
            in_features=self.local_inter,
            out_features=self.hidden,
        )


@weight_container((
    "w_up",
    "w_dn",
    "host_w_up",
    "host_w_dn",
    "up_bits",
    "down_bits",
    "up_offsets",
    "down_offsets",
    "signs_in",
    "signs_out",
    "up_su_block",
    "down_sv_block",
    "suh_in",
    "suh_up",
    "svh_up",
    "suh_dn",
    "svh_dn",
    "out_norm",
    "global_to_local",
    "expert_to_slot",
    "slot_to_expert",
    "slot_stamp",
    "active_slots",
    "lru_clock",
    "freq_table",
    "last_seen",
    "slot_born",
    "cooldown",
    "lfu_meta",
    "layer_epoch",
    "prefill_freq",
    "pinned_mask",
))
@dataclass(frozen=True)
class Exlr8RoutedExpertsWeights:
    """Rank-local EXLR8 ``mul1`` routed experts — 100% ALL-VRAM ``EP8`` by default (zero PCIe offload).

    Matches the ``ergo_exlr8_ep8_sm89.cu`` kernel interface directly:
      * ``w_up``: contiguous ``uint8 [E_local, up_slot_bytes]`` (``[32, 8 MiB]`` @ K2, ``[32, 12 MiB]`` @ K3)
        for uniform/per-layer-hybrid layers, or flat ``uint8`` arena for intra-layer mixed manifests.
      * ``w_dn``: contiguous ``uint8 [E_local, down_slot_bytes]`` (``[32, 8 MiB]`` @ K2, ``[32, 12 MiB]`` @ K3)
        for uniform/per-layer-hybrid layers, or flat ``uint8`` arena for intra-layer mixed manifests.
      * ``suh_up`` (FP16 ``[E_local, 8192]``), ``svh_up`` (FP16 ``[E_local, local_inter]``),
        ``suh_dn`` (FP16 ``[E_local, local_inter]``), ``svh_dn`` (FP16 ``[E_local, 8192]``),
        plus compact factored ``signs_in``/``signs_out`` (int8 ``[8192]``) and
        ``up_su_block``/``down_sv_block`` (FP16 ``[E_local, 64]``).
      * ``out_norm``: EP-sharded ``expert_output_norm.scale`` (FP32 ``[E_local, 8192]``, ``63 MiB/GPU`` @ EP8).
    """

    layer_index: int
    num_global_experts: int
    num_local_experts: int
    max_slots: int
    hidden: int
    inter: int
    local_inter: int
    local_halves: int
    topology_mode: str  # "ep8" | "ep2tp4" | "tp"
    ep_size: int
    tp_size: int
    ep_rank: int
    tp_rank: int
    local_experts: tuple[int, ...]
    half_indices: tuple[tuple[int, ...], ...]
    bits: int | None
    up_slot_bytes: int
    down_slot_bytes: int
    w_up: torch.Tensor  # uint8 [max_slots, up_slot_bytes] (uniform) or flat uint8 (mixed)
    w_dn: torch.Tensor  # uint8 [max_slots, down_slot_bytes] (uniform) or flat uint8 (mixed)
    up_bits: torch.Tensor | None  # uint8 [E_local, local_halves]
    down_bits: torch.Tensor | None  # uint8 [E_local, local_halves]
    up_offsets: torch.Tensor | None  # int64 [E_local, local_halves]
    down_offsets: torch.Tensor | None  # int64 [E_local, local_halves]
    signs_in: torch.Tensor | None  # int8 [H] (EXLR8 mul1)
    signs_out: torch.Tensor | None  # int8 [H] (EXLR8 mul1)
    up_su_block: torch.Tensor | None  # float16 [E_local, H//128] (EXLR8 mul1)
    down_sv_block: torch.Tensor | None  # float16 [E_local, H//128] (EXLR8 mul1)
    suh_up: torch.Tensor | None  # float16 [E_local, H] (EXLR8 mul1)
    svh_up: torch.Tensor  # float16 [E_local, local_inter]
    suh_dn: torch.Tensor  # float16 [E_local, local_inter]
    svh_dn: torch.Tensor  # float16 [E_local, H]
    out_norm: torch.Tensor | None  # float32 [E_local, H] (EP-sharded expert_output_norm.scale)
    global_to_local: torch.Tensor  # int32 [num_global_experts]
    sharding_mode: str = "contiguous"
    codebook: str = EXLR8_MUL1_CODEBOOK_NAME
    mul1_codebook: int = EXLR8_MUL1_CODEBOOK_ID
    up_order: str = EXLR8_UP_ORDER
    down_order: str = EXLR8_DOWN_ORDER
    bits_up: int | None = None
    bits_dn: int | None = None
    suh_in: torch.Tensor | None = None  # float16 [H] (Mia-AiLab EXL3 shared per-layer up_proj.suh)
    static_hot: int = 0
    elastic_min_slots: int | None = None
    host_w_up: torch.Tensor | None = None
    host_w_dn: torch.Tensor | None = None
    expert_to_slot: torch.Tensor | None = None
    slot_to_expert: torch.Tensor | None = None
    slot_stamp: torch.Tensor | None = None
    active_slots: torch.Tensor | None = None
    lru_clock: torch.Tensor | None = None
    freq_table: torch.Tensor | None = None
    last_seen: torch.Tensor | None = None
    slot_born: torch.Tensor | None = None
    cooldown: torch.Tensor | None = None
    lfu_meta: torch.Tensor | None = None
    layer_epoch: torch.Tensor | None = None
    prefill_freq: torch.Tensor | None = None
    pinned_mask: torch.Tensor | None = None  # int64[1] bitmask of pinned slots [0..min_slots-1]
    initial_slot_to_expert: tuple[int, ...] | None = None
    initial_freq_seed: tuple[int, ...] | None = None
    # Shared Pandora hybrid CPU-MoE & Improvement 2/3 runtime buffers (non-owned views)
    cpu_mailbox: torch.Tensor | None = None
    cpu_hot_masks: torch.Tensor | None = None
    cpu_seq_dev: torch.Tensor | None = None
    cpu_cold_meta: torch.Tensor | None = None
    cpu_cold_tok_ids: torch.Tensor | None = None
    route_log_counts: torch.Tensor | None = None
    sensitivity_row: torch.Tensor | None = None

    @property
    def slot_bytes(self) -> int:
        return self.up_slot_bytes + self.down_slot_bytes

    @property
    def effective_bits_up(self) -> int:
        if self.bits_up is not None:
            return int(self.bits_up)
        if self.bits is not None:
            return int(self.bits)
        raise ValueError("mixed layer has no uniform bits_up")

    @property
    def effective_bits_dn(self) -> int:
        if self.bits_dn is not None:
            return int(self.bits_dn)
        if self.bits is not None:
            return int(self.bits)
        raise ValueError("mixed layer has no uniform bits_dn")

    @property
    def cold_experts(self) -> int:
        return max(0, int(self.num_local_experts) - int(self.static_hot))

    @property
    def is_uniform(self) -> bool:
        return self.bits is not None or (self.bits_up is not None and self.bits_dn is not None)

    @property
    def is_full_ep(self) -> bool:
        """True for full expert-parallel sharding (tp_size == 1, ep_size > 1, e_local <= 64), e.g. EP4 or EP8."""
        return self.ep_size > 1 and self.tp_size == 1 and self.num_local_experts <= 64

    @property
    def is_ep8(self) -> bool:
        """True for full expert-parallel EXLR8/EXL3 (EP8 or EP4, tp_size == 1, e_local <= 64)."""
        return self.is_full_ep

    @property
    def is_ep2tp4(self) -> bool:
        return self.ep_size == 2 and self.tp_size == 4

    @property
    def is_all_resident(self) -> bool:
        """True when all local experts reside permanently in VRAM with zero PCIe cold offload."""
        return (
            self.host_w_up is None
            and self.host_w_dn is None
            and self.elastic_min_slots is None
            and self.max_slots == self.num_local_experts
        )

    @property
    def is_zero_offload(self) -> bool:
        return self.is_all_resident

    # Back-compat aliases for side vectors and Elastic VMM v2 dual-tensor contract
    @property
    def up_svh(self) -> torch.Tensor:
        return self.svh_up

    @property
    def down_suh(self) -> torch.Tensor:
        return self.suh_dn

    @property
    def vram_w13(self) -> torch.Tensor:
        return self.w_up

    @property
    def vram_w2(self) -> torch.Tensor:
        return self.w_dn

    @property
    def host_w13(self) -> torch.Tensor | None:
        return self.host_w_up

    @property
    def host_w2(self) -> torch.Tensor | None:
        return self.host_w_dn

    @property
    def up_packed_tiles(self) -> torch.Tensor:
        if self.bits is None:
            raise ValueError("up_packed_tiles requires uniform layer bitwidth; use up_offsets/up_bits for mixed layers")
        h16 = self.hidden // EXLR8_TILE_DIM
        return self.w_up.view(torch.int16).reshape(self.max_slots, self.local_halves, h16, 8, 16 * self.bits)

    @property
    def down_packed_tiles(self) -> torch.Tensor:
        if self.bits is None:
            raise ValueError("down_packed_tiles requires uniform layer bitwidth; use down_offsets/down_bits for mixed layers")
        h128 = self.hidden // EXLR8_HADAMARD_BLOCK
        return self.w_dn.view(torch.int16).reshape(self.max_slots, self.local_halves, h128, 8, 8, 16 * self.bits)

    def materialize_up_su(self, local_expert: int) -> torch.Tensor:
        if self.suh_up is not None:
            return self.suh_up[local_expert]
        return (
            self.signs_in.to(torch.float16)
            * self.up_su_block[local_expert].repeat_interleave(EXLR8_HADAMARD_BLOCK)
        ).contiguous()

    def materialize_down_sv(self, local_expert: int) -> torch.Tensor:
        return self.svh_dn[local_expert]

    def repack_expert_to_b12x_tiles(self, local_expert: int) -> tuple[Exlr8TrellisLinearView, Exlr8TrellisLinearView]:
        if self.bits is None:
            raise ValueError("repack_expert_to_b12x_tiles requires uniform layer bitwidth")
        up_view = Exlr8TrellisLinearView(
            packed_tiles=repack_half_to_b12x_tiles(
                self.up_packed_tiles[local_expert], projection="up", hidden_size=self.hidden, bits=self.bits
            ),
            su=self.materialize_up_su(local_expert),
            sv=self.svh_up[local_expert],
            bits=self.bits,
            mul1_codebook=self.mul1_codebook,
            in_features=self.hidden,
            out_features=self.local_inter,
        )
        dn_view = Exlr8TrellisLinearView(
            packed_tiles=repack_half_to_b12x_tiles(
                self.down_packed_tiles[local_expert], projection="down", hidden_size=self.hidden, bits=self.bits
            ),
            su=self.suh_dn[local_expert],
            sv=self.svh_dn[local_expert],
            bits=self.bits,
            mul1_codebook=self.mul1_codebook,
            in_features=self.local_inter,
            out_features=self.hidden,
        )
        return up_view, dn_view

    def reset_lru_for_export(self) -> None:
        if self.elastic_min_slots is None or self.expert_to_slot is None:
            return
        dev = self.w_up.device
        self.expert_to_slot.fill_(-1)
        if self.initial_slot_to_expert is not None and len(self.initial_slot_to_expert) == self.max_slots:
            s2e_t = torch.tensor(self.initial_slot_to_expert, dtype=torch.int32, device=dev)
            e2s_np = np.full((self.num_local_experts,), -1, dtype=np.int32)
            for slot, le in enumerate(self.initial_slot_to_expert):
                if 0 <= le < self.num_local_experts:
                    e2s_np[le] = slot
            self.expert_to_slot.copy_(torch.from_numpy(e2s_np).to(device=dev))
            self.slot_to_expert.copy_(s2e_t)
        else:
            idx = torch.arange(self.max_slots, dtype=torch.int32, device=dev)
            self.expert_to_slot[: self.max_slots].copy_(idx)
            self.slot_to_expert.copy_(idx)
        self.slot_stamp.fill_(1)
        self.active_slots.fill_(self.max_slots)
        if self.lru_clock is not None:
            self.lru_clock.fill_(1)
        for t in (
            self.freq_table,
            self.last_seen,
            self.slot_born,
            self.cooldown,
            self.lfu_meta,
            self.layer_epoch,
            self.prefill_freq,
        ):
            if t is not None:
                t.zero_()
        if (
            self.freq_table is not None
            and self.initial_freq_seed is not None
            and len(self.initial_freq_seed) == self.num_local_experts
        ):
            self.freq_table.copy_(torch.tensor(self.initial_freq_seed, dtype=torch.int16, device=dev))

    def decode_lru_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        if self.host_w_up is None or self.host_w_dn is None:
            return ()
        return (
            (int(self.w_up.data_ptr()), int(self.w_up.nbytes)),
            (int(self.w_dn.data_ptr()), int(self.w_dn.nbytes)),
        )


def _pread_exact(fd: int, offset: int, length: int) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    pos = offset
    while remaining > 0:
        buf = os.pread(fd, remaining, pos)
        if not buf:
            raise EOFError(f"unexpected EOF reading {length} bytes at offset {offset}")
        chunks.append(buf)
        pos += len(buf)
        remaining -= len(buf)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


# ---------------------------------------------------------------------------
# Reference mul1 (0x83DCD12D) E4M3 dequantizer (CPU & CUDA, used for shared RowFP8 + tests)
# ---------------------------------------------------------------------------

_MUL1_LUT_CACHE: dict[str, torch.Tensor] = {}
_HAD128_CACHE: dict[str, torch.Tensor] = {}
_DECODE_TBL_CACHE: dict[tuple[int, str], tuple[torch.Tensor, ...]] = {}


def build_mul1_e4m3_lut(device: torch.device | str = "cpu") -> torch.Tensor:
    """Build (and cache) the exact 65536-entry EXLR8 ``mul1`` (``0x83DCD12D``) FP8 E4M3 table."""
    dev = torch.device(device)
    key = str(dev)
    cached = _MUL1_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    states = torch.arange(65536, dtype=torch.int64, device=dev)
    product = (states * EXLR8_MUL1_CODEBOOK_ID) & 0xFFFFFFFF
    byte_sum = (
        (product & 0xFF)
        + ((product >> 8) & 0xFF)
        + ((product >> 16) & 0xFF)
        + ((product >> 24) & 0xFF)
    )
    accumulator = (byte_sum + 0x6400).to(torch.int16).view(torch.float16)
    inv = torch.tensor(0x1EEE, dtype=torch.int16, device=dev).view(torch.float16)
    bias = torch.tensor(0xC931 - 0x10000, dtype=torch.int16, device=dev).view(torch.float16)
    reconstructed = (accumulator.double() * inv.double() + bias.double()).to(torch.float16)
    lut = reconstructed.to(torch.float8_e4m3fn).to(torch.float32)
    _MUL1_LUT_CACHE[key] = lut
    return lut


def build_mul1_e4m3_lut_cpu() -> torch.Tensor:
    return build_mul1_e4m3_lut("cpu")


def _hadamard(device: torch.device | str = "cpu", n: int = EXLR8_HADAMARD_BLOCK) -> torch.Tensor:
    dev = torch.device(device)
    key = f"{dev}:{n}"
    cached = _HAD128_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    out = (h / (n ** 0.5)).to(device=dev, dtype=torch.float32)
    _HAD128_CACHE[key] = out
    return out


def _decode_tables(bits: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    dev = torch.device(device)
    key = (bits, str(dev))
    cached = _DECODE_TBL_CACHE.get(key)
    if cached is not None:
        return cached
    width = 8 * bits
    fw, lw, sh, rows, cols = [], [], [], [], []
    for lane in range(32):
        row0 = (lane % 4) * 2
        row_list = (row0, row0 + 1, row0 + 8, row0 + 9)
        col0 = lane // 8
        col1 = col0 + 4
        parity = (lane >> 2) & 1
        for weight in range(8):
            end_bit = (lane * 8 + weight + 257) * bits
            start_bit = end_bit - 16
            fw.append((start_bit // 32) % width)
            lw.append(((end_bit - 1) // 32) % width)
            sh.append((end_bit - 1) // 32 * 32 + 32 - end_bit)
            rows.append(row_list[weight % 4])
            cols.append(2 * (col0 if weight < 4 else col1) + parity)
    tbl = (
        torch.tensor(fw, dtype=torch.long, device=dev),
        torch.tensor(lw, dtype=torch.long, device=dev),
        torch.tensor(sh, dtype=torch.int64, device=dev),
        torch.tensor(rows, dtype=torch.long, device=dev),
        torch.tensor(cols, dtype=torch.long, device=dev),
    )
    _DECODE_TBL_CACHE[key] = tbl
    return tbl


def dequantize_exlr8_halves(
    halves_tiles_i16: torch.Tensor,
    *,
    projection: str,
    bits: int,
    su: torch.Tensor,
    sv: torch.Tensor,
    hidden_size: int = 8192,
) -> torch.Tensor:
    """Dequantize ``H_loc`` 128-channel EXLR8 ``mul1`` halves on CPU or CUDA.

    Returns:
      * ``projection="up"``:   ``[hidden_size, H_loc * 128]`` float32 (matching Ergo ``[in, out]``)
      * ``projection="down"``: ``[H_loc * 128, hidden_size]`` float32 (matching Ergo ``[in, out]``)
    """
    dev = halves_tiles_i16.device
    n_halves = int(halves_tiles_i16.shape[0])
    lut = build_mul1_e4m3_lut(dev)
    fw_t, lw_t, sh_t, rows_t, cols_t = _decode_tables(bits, dev)
    h128 = _hadamard(dev, EXLR8_HADAMARD_BLOCK)

    raw_u8 = halves_tiles_i16.contiguous().view(torch.uint8).reshape(-1, 32 * bits)
    n_tiles = raw_u8.shape[0]
    words = raw_u8.view(torch.int32).reshape(n_tiles, 8 * bits).to(torch.int64) & 0xFFFFFFFF
    win = (((words[:, fw_t] << 32) | words[:, lw_t]) >> sh_t.unsqueeze(0)) & 0xFFFF
    tiles = torch.empty((n_tiles, 16, 16), dtype=torch.float32, device=dev)
    tiles[:, rows_t, cols_t] = lut[win]

    n_blocks = hidden_size // EXLR8_HADAMARD_BLOCK
    local_inter = n_halves * EXLR8_HADAMARD_BLOCK
    if projection == "up":
        wq = tiles.reshape(n_halves, hidden_size // 16, 8, 16, 16).permute(1, 3, 0, 2, 4).reshape(hidden_size, local_inter)
        w1 = torch.einsum("ij,bjk->bik", h128, wq.reshape(n_blocks, 128, local_inter)).reshape(hidden_size, local_inter)
        w2 = torch.einsum("ikj,jl->ikl", w1.reshape(hidden_size, n_halves, 128), h128).reshape(hidden_size, local_inter)
        return w2 * su.to(device=dev, dtype=torch.float32)[:, None] * sv.to(device=dev, dtype=torch.float32)[None, :]
    if projection == "down":
        wq = tiles.reshape(n_halves, n_blocks, 8, 8, 16, 16).permute(0, 2, 4, 1, 3, 5).reshape(local_inter, hidden_size)
        w1 = torch.einsum("ij,bjk->bik", h128, wq.reshape(n_halves, 128, hidden_size)).reshape(local_inter, hidden_size)
        w2 = torch.einsum("ikj,jl->ikl", w1.reshape(local_inter, n_blocks, 128), h128).reshape(local_inter, hidden_size)
        return w2 * su.to(device=dev, dtype=torch.float32)[:, None] * sv.to(device=dev, dtype=torch.float32)[None, :]
    raise ValueError(f"projection must be 'up' or 'down', got {projection!r}")


def dequantize_exlr8_half_cpu(
    half_tiles_i16: torch.Tensor,
    *,
    projection: str,
    bits: int,
    su: torch.Tensor,
    sv: torch.Tensor,
    hidden_size: int = 8192,
    lut: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference CPU dequantizer for one 128-channel EXLR8 ``mul1`` half."""
    del lut
    return dequantize_exlr8_halves(
        half_tiles_i16.to("cpu").unsqueeze(0),
        projection=projection,
        bits=bits,
        su=su.to("cpu"),
        sv=sv.to("cpu"),
        hidden_size=hidden_size,
    )


def load_exlr8_shared_expert(
    snapshot: str | Path,
    manifest: Exlr8Manifest,
    layer_index: int,
    *,
    shard,
    device: torch.device | str,
    sharding_mode: str = "contiguous",
) -> Exlr8SharedExpertWeights:
    """Load rank-local TP-sharded EXLR8 ``mul1`` trellis shared expert for one MoE layer."""
    from safetensors import safe_open

    dev = torch.device(device)
    spec = manifest.layers[layer_index]
    bits = spec.uniform_shared_bits
    if bits is None:
        raise ValueError(f"layer {layer_index}: shared expert requires uniform bitwidth across halves")

    halves = exlr8_local_halves(
        expert_idx=manifest.num_experts,
        layer_index=layer_index,
        nh=manifest.shared_nh,
        tp_rank=shard.rank,
        tp_size=shard.world_size,
        sharding_mode=sharding_mode,
    )
    local_halves = len(halves)
    local_inter = local_halves * EXLR8_HADAMARD_BLOCK
    half_nbytes = half_payload_bytes(manifest.hidden_size, bits)
    h16 = manifest.hidden_size // EXLR8_TILE_DIM
    h128 = manifest.hidden_size // EXLR8_HADAMARD_BLOCK

    idx_path = manifest.layer_index_path(layer_index)
    trellis_path = manifest.layer_trellis_path(layer_index, bits)
    kpfx = f"shared.k{bits}"

    with safe_open(str(idx_path), framework="numpy") as f:
        sh_idx = f.get_tensor(f"{kpfx}.index")
        signs_in_np = f.get_tensor("signs.in")
        signs_out_np = f.get_tensor("signs.out")
        up_su_blk_np = f.get_tensor(f"{kpfx}.up.su_block")[0]
        up_svh_full = f.get_tensor(f"{kpfx}.up.svh")[0]
        dn_suh_full = f.get_tensor(f"{kpfx}.down.suh")[0]
        dn_sv_blk_np = f.get_tensor(f"{kpfx}.down.sv_block")[0]

    up_svh_np = np.concatenate([up_svh_full[h * 128 : (h + 1) * 128] for h in halves]).astype(np.float16, copy=False)
    dn_suh_np = np.concatenate([dn_suh_full[h * 128 : (h + 1) * 128] for h in halves]).astype(np.float16, copy=False)

    up_buf = bytearray(local_halves * half_nbytes)
    dn_buf = bytearray(local_halves * half_nbytes)
    fd = os.open(str(trellis_path), os.O_RDONLY)
    try:
        for i, h in enumerate(halves):
            off_u, len_u = int(sh_idx[0, 0, h, 0]), int(sh_idx[0, 0, h, 1])
            off_d, len_d = int(sh_idx[0, 1, h, 0]), int(sh_idx[0, 1, h, 1])
            if len_u != half_nbytes or len_d != half_nbytes:
                raise ValueError(f"L{layer_index} shared h={h}: unexpected half bytes ({len_u}, {len_d}) != {half_nbytes}")
            dst0, dst1 = i * half_nbytes, (i + 1) * half_nbytes
            up_buf[dst0:dst1] = _pread_exact(fd, off_u, len_u)
            dn_buf[dst0:dst1] = _pread_exact(fd, off_d, len_d)
    finally:
        os.close(fd)

    up_t = torch.frombuffer(up_buf, dtype=torch.int16).reshape(local_halves, h16, 8, 16 * bits)
    dn_t = torch.frombuffer(dn_buf, dtype=torch.int16).reshape(local_halves, h128, 8, 8, 16 * bits)
    svh_dn_np = (
        signs_out_np.astype(np.float16) * np.repeat(dn_sv_blk_np.astype(np.float16), EXLR8_HADAMARD_BLOCK)
    ).astype(np.float16, copy=False)

    return Exlr8SharedExpertWeights(
        layer_index=layer_index,
        hidden=manifest.hidden_size,
        shared_inter=manifest.shared_intermediate_size,
        local_inter=local_inter,
        local_halves=local_halves,
        bits=bits,
        up_packed_tiles=_copy_tensor(up_t, dev),
        down_packed_tiles=_copy_tensor(dn_t, dev),
        signs_in=_copy_tensor(torch.from_numpy(signs_in_np.copy()), dev),
        up_su_block=_copy_tensor(torch.from_numpy(up_su_blk_np.copy()), dev),
        up_svh=_copy_tensor(torch.from_numpy(up_svh_np.copy()), dev),
        down_suh=_copy_tensor(torch.from_numpy(dn_suh_np.copy()), dev),
        svh_dn=_copy_tensor(torch.from_numpy(svh_dn_np.copy()), dev),
        half_indices=halves,
    )


def load_exlr8_shared_as_bf16(
    snapshot: str | Path,
    manifest: Exlr8Manifest,
    layer_index: int,
    *,
    shard,
    device: torch.device | str,
    shared_bf16_from: str | Path | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load rank-local shared expert ``(shared_up [local_inter, H], shared_down [H, local_inter])`` BF16.

    * If ``shared_bf16_from`` (or ``FLARE_ERGO_EXLR8_SHARED_BF16_FROM``, e.g.
      ``/path/to/Ergo-TFQ-Balanced``) is set, reads untouched BF16
      ``layers.{L}.feed_forward.shared_{up,down}_proj`` directly.
    * Otherwise (default, self-contained), dequantizes ``shared.trellis.{up,down}.mul1`` from
      ``experts/exlr8-layer-{L:03d}.k{3,4}.safetensors`` into BF16 ready for ``maybe_row_fp8()``.
    """
    from safetensors import safe_open

    dev = torch.device(device)
    s0, s1 = shard.partition(manifest.shared_intermediate_size, alignment=EXLR8_HADAMARD_BLOCK)

    src_override = (
        str(shared_bf16_from).strip()
        if shared_bf16_from is not None
        else os.environ.get("FLARE_ERGO_EXLR8_SHARED_BF16_FROM", "").strip()
    )
    if src_override:
        bf16_root = Path(src_override).expanduser().resolve()
        idx_json = json.loads((bf16_root / "model.safetensors.index.json").read_text())
        wm = idx_json["weight_map"]
        up_key = f"layers.{layer_index}.feed_forward.shared_up_proj"
        dn_key = f"layers.{layer_index}.feed_forward.shared_down_proj"
        with safe_open(str(bf16_root / wm[up_key]), framework="pt", device="cpu") as f:
            up_raw = f.get_slice(up_key)[:, s0:s1]  # [H, local_inter]
        with safe_open(str(bf16_root / wm[dn_key]), framework="pt", device="cpu") as f:
            dn_raw = f.get_slice(dn_key)[s0:s1, :]  # [local_inter, H]
        return up_raw.t().contiguous().to(device=dev, dtype=torch.bfloat16), dn_raw.t().contiguous().to(
            device=dev, dtype=torch.bfloat16
        )

    # Self-contained path: load rank-local K3/K4 mul1 shared halves & dequantize to BF16
    sh = load_exlr8_shared_expert(snapshot, manifest, layer_index, shard=shard, device=dev)
    up_in_out = dequantize_exlr8_halves(
        sh.up_packed_tiles,
        projection="up",
        bits=sh.bits,
        su=sh.materialize_up_su(),
        sv=sh.up_svh,
        hidden_size=manifest.hidden_size,
    )
    dn_in_out = dequantize_exlr8_halves(
        sh.down_packed_tiles,
        projection="down",
        bits=sh.bits,
        su=sh.down_suh,
        sv=sh.materialize_down_sv(),
        hidden_size=manifest.hidden_size,
    )
    # Transpose [in, out] -> [out, in] matching Ergo PreparedRowFP8Relu2MLP / PreparedUngatedMLP
    return up_in_out.t().contiguous().to(torch.bfloat16), dn_in_out.t().contiguous().to(torch.bfloat16)


def load_exlr8_layer_experts(
    snapshot: str | Path,
    manifest: Exlr8Manifest,
    layer_index: int,
    *,
    shard,
    device: torch.device | str,
    topology: str | None = None,
    sharding_mode: str = "contiguous",
    out_norm_full: torch.Tensor | None = None,
    core_storage=None,
    host_arena=None,
    elastic_min_slots: int | None = None,
    max_experts_for_test: int | None = None,
) -> Exlr8RoutedExpertsWeights:
    """Load rank-local EXLR8 ``mul1`` routed experts for one MoE layer (CPU or CUDA).

    Defaults to **``EP8`` ALL-VRAM** (``32`` full experts/rank, ``is_all_resident=True``,
    ``0`` cold PCIe offload, ``out_norm`` sharded to ``[32, 8192]`` FP32).
    """
    from safetensors import safe_open

    dev = torch.device(device)
    spec = manifest.layers[layer_index]
    mode, ep_size, tp_size = resolve_exlr8_topology(shard.world_size, manifest.num_experts, topology=topology)
    if mode in ("ep8", "ep"):
        ep_rank, tp_rank = shard.rank, 0
    elif mode == "ep2tp4":
        _, _, ep_rank, tp_rank = ep2tp4_topology(shard.rank, shard.world_size)
    else:
        ep_rank, tp_rank = 0, shard.rank

    e_per_ep = manifest.num_experts // ep_size
    local_experts_list = list(range(ep_rank * e_per_ep, (ep_rank + 1) * e_per_ep))
    if max_experts_for_test is not None:
        local_experts_list = local_experts_list[:max_experts_for_test]
    e_local = len(local_experts_list)

    half_indices = tuple(
        exlr8_local_halves(
            expert_idx=ge,
            layer_index=layer_index,
            nh=manifest.nh,
            tp_rank=tp_rank,
            tp_size=tp_size,
            sharding_mode=sharding_mode,
        )
        for ge in local_experts_list
    )
    local_halves = len(half_indices[0])
    local_inter = local_halves * EXLR8_HADAMARD_BLOCK
    hidden_blocks = manifest.hidden_size // EXLR8_HADAMARD_BLOCK

    up_bits_np = np.empty((e_local, local_halves), dtype=np.uint8)
    dn_bits_np = np.empty((e_local, local_halves), dtype=np.uint8)
    needed_widths: set[int] = set()
    for le, ge in enumerate(local_experts_list):
        for lh, gh in enumerate(half_indices[le]):
            bu = spec.up_bits[ge][gh]
            bd = spec.down_bits[ge][gh]
            up_bits_np[le, lh] = bu
            dn_bits_np[le, lh] = bd
            needed_widths.add(bu)
            needed_widths.add(bd)

    uniform_bits: int | None = next(iter(needed_widths)) if len(needed_widths) == 1 else None
    if elastic_min_slots is not None and uniform_bits is None:
        raise ValueError("Elastic VMM v2 requires uniform routed bitwidth per layer")

    idx_path = manifest.layer_index_path(layer_index)
    idx_tables: dict[int, np.ndarray] = {}
    up_su_by_k: dict[int, np.ndarray] = {}
    up_svh_by_k: dict[int, np.ndarray] = {}
    dn_suh_by_k: dict[int, np.ndarray] = {}
    dn_sv_by_k: dict[int, np.ndarray] = {}
    with safe_open(str(idx_path), framework="numpy") as f:
        signs_in_np = f.get_tensor("signs.in")
        signs_out_np = f.get_tensor("signs.out")
        for b in sorted(needed_widths):
            idx_tables[b] = f.get_tensor(f"k{b}.index")
            up_su_by_k[b] = f.get_tensor(f"k{b}.up.su_block")
            up_svh_by_k[b] = f.get_tensor(f"k{b}.up.svh")
            dn_suh_by_k[b] = f.get_tensor(f"k{b}.down.suh")
            dn_sv_by_k[b] = f.get_tensor(f"k{b}.down.sv_block")

    up_su_blk_np = np.empty((e_local, hidden_blocks), dtype=np.float16)
    svh_up_np = np.empty((e_local, local_inter), dtype=np.float16)
    suh_dn_np = np.empty((e_local, local_inter), dtype=np.float16)
    dn_sv_blk_np = np.empty((e_local, hidden_blocks), dtype=np.float16)

    for le, ge in enumerate(local_experts_list):
        b_u0 = int(up_bits_np[le, 0])
        b_d0 = int(dn_bits_np[le, 0])
        up_su_blk_np[le] = up_su_by_k[b_u0][ge]
        dn_sv_blk_np[le] = dn_sv_by_k[b_d0][ge]
        for lh, gh in enumerate(half_indices[le]):
            bu = int(up_bits_np[le, lh])
            bd = int(dn_bits_np[le, lh])
            svh_up_np[le, lh * 128 : (lh + 1) * 128] = up_svh_by_k[bu][ge, gh * 128 : (gh + 1) * 128]
            suh_dn_np[le, lh * 128 : (lh + 1) * 128] = dn_suh_by_k[bd][ge, gh * 128 : (gh + 1) * 128]

    # Materialize per-expert FP16 suh_up [E_local, H] and svh_dn [E_local, H] for the EP8 kernel
    signs_in_f16 = signs_in_np.astype(np.float16)
    signs_out_f16 = signs_out_np.astype(np.float16)
    suh_up_np = np.repeat(up_su_blk_np, EXLR8_HADAMARD_BLOCK, axis=1) * signs_in_f16[None, :]
    svh_dn_np = np.repeat(dn_sv_blk_np, EXLR8_HADAMARD_BLOCK, axis=1) * signs_out_f16[None, :]

    # EP-shard expert_output_norm.scale [256, 8192] -> [E_local, 8192] F32 (saves 441 MiB/GPU at EP8!)
    out_norm_t: torch.Tensor | None = None
    if out_norm_full is None:
        dense_path = Path(snapshot) / "dense" / f"exlr8-dense-{layer_index:03d}.safetensors"
        if dense_path.is_file():
            with safe_open(str(dense_path), framework="pt", device="cpu") as df:
                if "feed_forward.expert_output_norm.scale" in df.keys():
                    out_norm_full = df.get_tensor("feed_forward.expert_output_norm.scale")
    if out_norm_full is not None:
        idx_e = torch.tensor(local_experts_list, dtype=torch.long, device=out_norm_full.device)
        out_norm_t = _copy_tensor(out_norm_full.index_select(0, idx_e).to(torch.float32), dev)

    fds = {b: os.open(str(manifest.layer_trellis_path(layer_index, b)), os.O_RDONLY) for b in sorted(needed_widths)}
    up_offsets_np = np.empty((e_local, local_halves), dtype=np.int64)
    dn_offsets_np = np.empty((e_local, local_halves), dtype=np.int64)
    try:
        if uniform_bits is not None:
            half_nbytes = half_payload_bytes(manifest.hidden_size, uniform_bits)
            up_slot_bytes = local_halves * half_nbytes
            down_slot_bytes = local_halves * half_nbytes
            raw_up_np = np.empty((e_local, up_slot_bytes), dtype=np.uint8)
            raw_dn_np = np.empty((e_local, down_slot_bytes), dtype=np.uint8)
            idx_tbl = idx_tables[uniform_bits]
            fd = fds[uniform_bits]
            for le, ge in enumerate(local_experts_list):
                halves = half_indices[le]
                u_offs = [int(idx_tbl[ge, 0, gh, 0]) for gh in halves]
                d_offs = [int(idx_tbl[ge, 1, gh, 0]) for gh in halves]
                u_contig = all(u_offs[i] == u_offs[0] + i * half_nbytes for i in range(local_halves))
                d_contig = all(d_offs[i] == d_offs[0] + i * half_nbytes for i in range(local_halves))
                if u_contig:
                    raw_up_np[le] = np.frombuffer(_pread_exact(fd, u_offs[0], up_slot_bytes), dtype=np.uint8)
                else:
                    for lh, off in enumerate(u_offs):
                        raw_up_np[le, lh * half_nbytes : (lh + 1) * half_nbytes] = np.frombuffer(
                            _pread_exact(fd, off, half_nbytes), dtype=np.uint8
                        )
                if d_contig:
                    raw_dn_np[le] = np.frombuffer(_pread_exact(fd, d_offs[0], down_slot_bytes), dtype=np.uint8)
                else:
                    for lh, off in enumerate(d_offs):
                        raw_dn_np[le, lh * half_nbytes : (lh + 1) * half_nbytes] = np.frombuffer(
                            _pread_exact(fd, off, half_nbytes), dtype=np.uint8
                        )
                for lh in range(local_halves):
                    up_offsets_np[le, lh] = lh * half_nbytes
                    dn_offsets_np[le, lh] = lh * half_nbytes
        else:
            up_total = 0
            dn_total = 0
            for le in range(e_local):
                for lh in range(local_halves):
                    up_offsets_np[le, lh] = up_total
                    up_total += half_payload_bytes(manifest.hidden_size, int(up_bits_np[le, lh]))
                    dn_offsets_np[le, lh] = dn_total
                    dn_total += half_payload_bytes(manifest.hidden_size, int(dn_bits_np[le, lh]))
            up_slot_bytes = 0
            down_slot_bytes = 0
            raw_up_np = np.empty((up_total,), dtype=np.uint8)
            raw_dn_np = np.empty((dn_total,), dtype=np.uint8)
            for le, ge in enumerate(local_experts_list):
                for lh, gh in enumerate(half_indices[le]):
                    bu = int(up_bits_np[le, lh])
                    len_u = half_payload_bytes(manifest.hidden_size, bu)
                    off_u = int(idx_tables[bu][ge, 0, gh, 0])
                    dst_u = int(up_offsets_np[le, lh])
                    raw_up_np[dst_u : dst_u + len_u] = np.frombuffer(_pread_exact(fds[bu], off_u, len_u), dtype=np.uint8)
                    bd = int(dn_bits_np[le, lh])
                    len_d = half_payload_bytes(manifest.hidden_size, bd)
                    off_d = int(idx_tables[bd][ge, 1, gh, 0])
                    dst_d = int(dn_offsets_np[le, lh])
                    raw_dn_np[dst_d : dst_d + len_d] = np.frombuffer(_pread_exact(fds[bd], off_d, len_d), dtype=np.uint8)
    finally:
        for fd in fds.values():
            os.close(fd)

    host_w_up = host_w_dn = None
    expert_to_slot = slot_to_expert = slot_stamp = active_slots = None
    if elastic_min_slots is not None:
        if dev.type == "cuda" and core_storage is not None:
            w_up = core_storage.device_allocate_named(
                f"elastic-L{layer_index}-w13", (e_local, up_slot_bytes), torch.uint8
            )
            w_dn = core_storage.device_allocate_named(
                f"elastic-L{layer_index}-w2", (e_local, down_slot_bytes), torch.uint8
            )
        else:
            w_up = _alloc_tensor((e_local, up_slot_bytes), torch.uint8, dev, persistent=True)
            w_dn = _alloc_tensor((e_local, down_slot_bytes), torch.uint8, dev, persistent=True)
        w_up.copy_(torch.from_numpy(raw_up_np), non_blocking=False)
        w_dn.copy_(torch.from_numpy(raw_dn_np), non_blocking=False)
        if dev.type == "cuda":
            record_numeric_tensor(w_up)
            record_numeric_tensor(w_dn)
        if host_arena is not None:
            hv_up, host_w_up = host_arena.allocate((e_local, up_slot_bytes), torch.uint8, alignment=4096)
            hv_dn, host_w_dn = host_arena.allocate((e_local, down_slot_bytes), torch.uint8, alignment=4096)
            hv_up.copy_(torch.from_numpy(raw_up_np))
            hv_dn.copy_(torch.from_numpy(raw_dn_np))
        else:
            host_w_up = torch.from_numpy(raw_up_np.copy())
            host_w_dn = torch.from_numpy(raw_dn_np.copy())
        expert_to_slot = _copy_tensor(torch.arange(e_local, dtype=torch.int32), dev)
        slot_to_expert = _copy_tensor(torch.arange(e_local, dtype=torch.int32), dev)
        slot_stamp = _copy_tensor(torch.ones((e_local,), dtype=torch.int64), dev)
        active_slots = _copy_tensor(torch.tensor([e_local], dtype=torch.int32), dev)
    else:
        w_up = _copy_tensor(torch.from_numpy(raw_up_np), dev)
        w_dn = _copy_tensor(torch.from_numpy(raw_dn_np), dev)

    g2l_np = np.full((manifest.num_experts,), -1, dtype=np.int32)
    for le, ge in enumerate(local_experts_list):
        g2l_np[ge] = le

    return Exlr8RoutedExpertsWeights(
        layer_index=layer_index,
        num_global_experts=manifest.num_experts,
        num_local_experts=e_local,
        max_slots=e_local,
        hidden=manifest.hidden_size,
        inter=manifest.moe_intermediate_size,
        local_inter=local_inter,
        local_halves=local_halves,
        topology_mode=mode,
        ep_size=ep_size,
        tp_size=tp_size,
        ep_rank=ep_rank,
        tp_rank=tp_rank,
        local_experts=tuple(local_experts_list),
        half_indices=half_indices,
        bits=uniform_bits,
        up_slot_bytes=up_slot_bytes,
        down_slot_bytes=down_slot_bytes,
        w_up=w_up,
        w_dn=w_dn,
        up_bits=None if uniform_bits is not None else _copy_tensor(torch.from_numpy(up_bits_np), dev),
        down_bits=None if uniform_bits is not None else _copy_tensor(torch.from_numpy(dn_bits_np), dev),
        up_offsets=None if uniform_bits is not None else _copy_tensor(torch.from_numpy(up_offsets_np), dev),
        down_offsets=None if uniform_bits is not None else _copy_tensor(torch.from_numpy(dn_offsets_np), dev),
        signs_in=_copy_tensor(torch.from_numpy(signs_in_np.copy()), dev),
        signs_out=None if uniform_bits is not None else _copy_tensor(torch.from_numpy(signs_out_np.copy()), dev),
        up_su_block=_copy_tensor(torch.from_numpy(up_su_blk_np), dev),
        down_sv_block=None if uniform_bits is not None else _copy_tensor(torch.from_numpy(dn_sv_blk_np), dev),
        suh_up=None if uniform_bits is not None else _copy_tensor(torch.from_numpy(suh_up_np), dev),
        svh_up=_copy_tensor(torch.from_numpy(svh_up_np), dev),
        suh_dn=_copy_tensor(torch.from_numpy(suh_dn_np), dev),
        svh_dn=_copy_tensor(torch.from_numpy(svh_dn_np), dev),
        out_norm=out_norm_t,
        global_to_local=_copy_tensor(torch.from_numpy(g2l_np), dev),
        sharding_mode=sharding_mode,
        elastic_min_slots=elastic_min_slots,
        host_w_up=host_w_up,
        host_w_dn=host_w_dn,
        expert_to_slot=expert_to_slot,
        slot_to_expert=slot_to_expert,
        slot_stamp=slot_stamp,
        active_slots=active_slots,
    )


def load_exlr8_vocab(
    snapshot: str | Path,
    config,
    shard,
    device: torch.device | str,
    *,
    use_host_emb: bool = False,
    host_arena=None,
    quantize_head_fn=None,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Load rank-local ``embedding`` (FP32, optional MappedHost), ``norm`` (F32), and ``head`` (BF16/RowFP8)."""
    from safetensors import safe_open

    dev = torch.device(device)
    vocab_path = Path(snapshot) / "dense" / "exlr8-vocab.safetensors"
    h0, h1 = shard.partition(config.hidden)
    v0, v1, width = config.vocabulary_partition(shard)

    with safe_open(str(vocab_path), framework="pt", device="cpu") as f:
        emb_slice = f.get_slice("tok_embeddings.weight")
        if tuple(emb_slice.get_shape()) != (config.vocabulary, config.hidden):
            raise ValueError(f"exlr8-vocab tok_embeddings.weight unexpected shape {emb_slice.get_shape()}")
        emb_cpu = torch.empty((config.vocabulary, h1 - h0), dtype=torch.float32)
        chunk = 16384
        for r0 in range(0, config.vocabulary, chunk):
            r1 = min(config.vocabulary, r0 + chunk)
            emb_cpu[r0:r1].copy_(emb_slice[r0:r1, h0:h1].to(torch.float32))

        norm_cpu = f.get_tensor("norm.weight")
        if norm_cpu.dtype != torch.float32 or tuple(norm_cpu.shape) != (config.hidden,):
            raise ValueError(f"exlr8-vocab norm.weight unexpected {norm_cpu.dtype} {tuple(norm_cpu.shape)}")

        head_slice = f.get_slice("output.weight")
        if tuple(head_slice.get_shape()) != (config.vocabulary, config.hidden):
            raise ValueError(f"exlr8-vocab output.weight unexpected shape {head_slice.get_shape()}")
        head_cpu = torch.zeros((width, config.hidden), dtype=torch.bfloat16)
        head_cpu[: v1 - v0].copy_(head_slice[v0:v1, :].to(torch.bfloat16))

    if use_host_emb and host_arena is not None:
        hv_emb, embedding = host_arena.allocate(tuple(emb_cpu.shape), torch.float32, alignment=4096)
        hv_emb.copy_(emb_cpu)
    else:
        embedding = _copy_tensor(emb_cpu, dev)
    del emb_cpu

    norm = _copy_tensor(norm_cpu, dev)
    del norm_cpu

    if quantize_head_fn is not None:
        head = quantize_head_fn(head_cpu.to(device=dev))
    else:
        head = _copy_tensor(head_cpu, dev)
    del head_cpu

    return embedding, norm, head


def load_exlr8_dense_layer_tensors(
    snapshot: str | Path,
    layer_index: int,
    config,
    shard,
    device: torch.device | str,
    *,
    quantize_dense_fn=None,
    quantize_router_fn=None,
    ep_shard_out_norm: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Load rank-local non-expert BF16/F32 tensors for one layer from ``dense/exlr8-dense-{L:03d}.safetensors``.

    If ``ep_shard_out_norm=(ep_rank, ep_size)`` is provided on an MoE layer, slices
    ``feed_forward.expert_output_norm.scale`` from ``[256, 8192]`` to ``[256//ep_size, 8192]``
    directly on CPU (saving ``441 MiB/GPU`` at ``EP8``!).
    """
    from safetensors import safe_open

    dev = torch.device(device)
    path = Path(snapshot) / "dense" / f"exlr8-dense-{layer_index:03d}.safetensors"
    a = config.attention(layer_index)
    dim = a.key_dim
    hidden = config.hidden
    q0, q1 = shard.partition(a.heads)
    k0, k1 = shard.replicated_partition(a.kv_heads)
    q_total = a.heads * dim
    kv_total = a.kv_heads * dim

    def _pack_linear(w_cpu: torch.Tensor):
        w_dev = w_cpu.contiguous().to(device=dev)
        if quantize_dense_fn is not None:
            return quantize_dense_fn(w_dev)
        if dev.type == "cuda":
            w_dev = persistent_copy(w_dev)
            record_numeric_tensor(w_dev)
        return w_dev

    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("contents") != "dense" or str(layer_index) != str(meta.get("layer", "")):
            raise ValueError(f"{path}: metadata mismatch {meta!r} for layer {layer_index}")

        wqkv_s = f.get_slice("attention.wqkv.weight")
        if tuple(wqkv_s.get_shape()) != (q_total + 2 * kv_total, hidden):
            raise ValueError(f"{path}: unexpected wqkv shape {wqkv_s.get_shape()}")
        wqkv_cpu = torch.cat((
            wqkv_s[q0 * dim : q1 * dim, :],
            wqkv_s[q_total + k0 * dim : q_total + k1 * dim, :],
            wqkv_s[q_total + kv_total + k0 * dim : q_total + kv_total + k1 * dim, :],
        ), dim=0)

        wo_s = f.get_slice("attention.wo.weight")
        if tuple(wo_s.get_shape()) != (hidden, q_total):
            raise ValueError(f"{path}: unexpected wo shape {wo_s.get_shape()}")
        wo_cpu = wo_s[:, q0 * dim : q1 * dim]

        q_norm = _copy_tensor(f.get_tensor("attention.q_norm.weight"), dev)
        k_norm = _copy_tensor(f.get_tensor("attention.k_norm.weight"), dev)
        attention_norm = _copy_tensor(f.get_tensor("attention_norm.weight"), dev)
        post_attention_norm = _copy_tensor(f.get_tensor("post_attention_norm.weight"), dev)
        ffn_norm = _copy_tensor(f.get_tensor("ffn_norm.weight"), dev)
        post_ffn_norm = _copy_tensor(f.get_tensor("post_ffn_norm.weight"), dev)

        pa_b, pa_r = residual_coefficients(f.get_tensor("post_attention_residual.scale").to(device=dev))
        pf_b, pf_r = residual_coefficients(f.get_tensor("post_ffn_residual.scale").to(device=dev))

        out: dict[str, Any] = {
            "wqkv": _pack_linear(wqkv_cpu),
            "wo": _pack_linear(wo_cpu),
            "q_norm": q_norm,
            "k_norm": k_norm,
            "attention_norm": attention_norm,
            "post_attention_norm": post_attention_norm,
            "post_attention_branch_coef": _copy_tensor(pa_b, dev),
            "post_attention_residual_coef": _copy_tensor(pa_r, dev),
            "ffn_norm": ffn_norm,
            "post_ffn_norm": post_ffn_norm,
            "post_ffn_branch_coef": _copy_tensor(pf_b, dev),
            "post_ffn_residual_coef": _copy_tensor(pf_r, dev),
        }

        if not config.is_moe_layer(layer_index):
            inter = config.first_dense_intermediate_size
            first, last = shard.partition(inter, alignment=64)
            up_s = f.get_slice("feed_forward.up.weight")
            dn_s = f.get_slice("feed_forward.down.weight")
            if tuple(up_s.get_shape()) != (inter, hidden) or tuple(dn_s.get_shape()) != (hidden, inter):
                raise ValueError(f"{path}: unexpected L0 dense FFN shapes")
            out["dense_up"] = _pack_linear(up_s[first:last, :])
            out["dense_down"] = _pack_linear(dn_s[:, first:last])
        else:
            gate_raw = f.get_tensor("feed_forward.gate_kernel")
            if gate_raw.dtype != torch.bfloat16 or tuple(gate_raw.shape) != (hidden, config.num_experts):
                raise ValueError(f"{path}: unexpected gate_kernel {gate_raw.dtype} {tuple(gate_raw.shape)}")
            gate_t = gate_raw.t().contiguous()
            if quantize_router_fn is not None:
                out["router"] = quantize_router_fn(gate_t.to(device=dev))
            else:
                out["router"] = _copy_tensor(gate_t, dev)
            out["router_bias"] = _copy_tensor(f.get_tensor("feed_forward.router_bias"), dev)
            eon_s = f.get_slice("feed_forward.expert_output_norm.scale")
            if tuple(eon_s.get_shape()) != (config.num_experts, hidden):
                raise ValueError(f"{path}: unexpected expert_output_norm.scale shape {eon_s.get_shape()}")
            if ep_shard_out_norm is not None:
                ep_rank, ep_size = ep_shard_out_norm
                per = config.num_experts // ep_size
                eon_cpu = eon_s[ep_rank * per : (ep_rank + 1) * per, :]
            else:
                eon_cpu = eon_s[:, :]
            out["expert_output_norm"] = _copy_tensor(eon_cpu.to(torch.float32), dev)
            out["shared_output_norm"] = _copy_tensor(f.get_tensor("feed_forward.shared_expert_output_norm.scale"), dev)

    return out


def load_exl3_mcg_layer_experts(
    snapshot: str | Path,
    layer_index: int,
    config,
    *,
    shard,
    device: torch.device | str,
    max_slots: int,
    elastic_min_slots: int | None,
    out_norm_local: torch.Tensor | None = None,
    core_storage=None,
    host_arena=None,
    pin_data: dict[str, Any] | None = None,
    fallback_counts: dict[str, Any] | None = None,
    cpu_mailbox: torch.Tensor | None = None,
    cpu_hot_masks: torch.Tensor | None = None,
    cpu_seq_dev: torch.Tensor | None = None,
    cpu_cold_meta: torch.Tensor | None = None,
    cpu_cold_tok_ids: torch.Tensor | None = None,
    route_log_counts: torch.Tensor | None = None,
    sensitivity_row: torch.Tensor | None = None,
) -> Exlr8RoutedExpertsWeights:
    """Load rank-local Mia-AiLab ExLlamaV3 v1.2.0 ``mcg`` routed experts in ``EP8`` Elastic VMM v2.

    Repacks ``up_proj.trellis`` (``2 bpw``, ``8 MiB/expert``) and ``down_proj.trellis``
    (``3 bpw``, ``12 MiB/expert``) into SM89 grouped/item128 layouts, verifies bit-identical
    per-layer ``up_proj.suh`` across all rank-local experts, allocates dual-tensor VMM buffers
    ``elastic-L{L}-w13`` / ``elastic-L{L}-w2`` (``max_slots = 29`` default) and MappedHost
    ``host_w_up`` / ``host_w_dn`` (all ``32`` local experts), plus TinyLFU/Parallax metadata.
    """
    from safetensors import safe_open

    dev = torch.device(device)
    quant = config.quantization or {}
    bpp = quant.get("bits_per_projection") or {}
    cfg_bits_up = int(bpp.get("up_proj", 2))
    cfg_bits_dn = int(bpp.get("down_proj", 3))
    hidden = int(config.hidden)
    inter = int(config.moe_intermediate_size)
    num_global = int(config.num_experts)

    ep_size = int(shard.world_size)
    ep_rank = int(shard.rank)
    if num_global % ep_size != 0:
        raise ValueError(f"EP{ep_size} requires num_experts divisible by world_size, got {num_global}")
    e_local = num_global // ep_size
    local_experts = tuple(range(ep_rank * e_local, (ep_rank + 1) * e_local))
    local_halves = inter // EXLR8_HADAMARD_BLOCK
    h_blocks = hidden // EXLR8_HADAMARD_BLOCK

    exp_path = Path(snapshot) / f"model-experts-{layer_index:02d}.safetensors"
    if not exp_path.is_file():
        raise FileNotFoundError(f"missing Mia-AiLab EXL3 expert shard: {exp_path}")

    # Infer actual per-layer bitwidth from the shard's trellis tensors so individually upgraded layers
    # (e.g. Layer 5 up_proj re-quantized from 2 bpw -> 4 bpw) load seamlessly without changing config.json.
    with safe_open(str(exp_path), framework="numpy") as f_meta:
        pfx0 = f"model.layers.{layer_index}.mlp.experts.{local_experts[0]}"
        u_shape0 = f_meta.get_slice(f"{pfx0}.up_proj.trellis").get_shape()
        d_shape0 = f_meta.get_slice(f"{pfx0}.down_proj.trellis").get_shape()
        if len(u_shape0) != 3 or u_shape0[2] % 16 != 0:
            raise ValueError(f"layer {layer_index}: unexpected up_proj.trellis shape {u_shape0}")
        if len(d_shape0) != 3 or d_shape0[2] % 16 != 0:
            raise ValueError(f"layer {layer_index}: unexpected down_proj.trellis shape {d_shape0}")
        bits_up = int(u_shape0[2]) // 16
        bits_dn = int(d_shape0[2]) // 16
        if bits_up not in (2, 3, 4) or bits_dn not in (2, 3, 4):
            raise ValueError(
                f"layer {layer_index}: EXL3 mcg supports bits in {{2,3,4}}, got up={bits_up} down={bits_dn}"
            )

    up_slot_bytes = (inter * hidden * bits_up) // 8
    down_slot_bytes = (hidden * inter * bits_dn) // 8
    if ep_rank == 0 and (bits_up != cfg_bits_up or bits_dn != cfg_bits_dn):
        print(
            f"[ergo-exl3] Layer {layer_index}: per-layer bitwidth override detected from shard "
            f"(up={bits_up} bpw [{up_slot_bytes >> 20} MiB/slot], down={bits_dn} bpw [{down_slot_bytes >> 20} MiB/slot]; "
            f"config default was up={cfg_bits_up}, down={cfg_bits_dn})",
            flush=True,
        )

    raw_up_np = np.empty((e_local, up_slot_bytes), dtype=np.uint8)
    raw_dn_np = np.empty((e_local, down_slot_bytes), dtype=np.uint8)
    svh_up_np = np.empty((e_local, inter), dtype=np.float16)
    suh_dn_np = np.empty((e_local, inter), dtype=np.float16)
    svh_dn_np = np.empty((e_local, hidden), dtype=np.float16)
    suh_in_np: np.ndarray | None = None

    expected_mcg = -877912083  # 0xCBAC1FED as signed int32
    with safe_open(str(exp_path), framework="numpy") as f:
        for le, ge in enumerate(local_experts):
            pfx = f"model.layers.{layer_index}.mlp.experts.{ge}"
            u_mcg = int(f.get_tensor(f"{pfx}.up_proj.mcg").item())
            d_mcg = int(f.get_tensor(f"{pfx}.down_proj.mcg").item())
            if (u_mcg & 0xFFFFFFFF) != EXL3_MCG_CODEBOOK_ID or (d_mcg & 0xFFFFFFFF) != EXL3_MCG_CODEBOOK_ID:
                raise ValueError(
                    f"layer {layer_index} expert {ge}: expected mcg=0xCBAC1FED ({expected_mcg}), got {u_mcg}/{d_mcg}"
                )
            u_suh = f.get_tensor(f"{pfx}.up_proj.suh").astype(np.float16, copy=False)
            if suh_in_np is None:
                suh_in_np = np.array(u_suh, dtype=np.float16, copy=True)
            elif not np.array_equal(suh_in_np, u_suh):
                raise ValueError(f"layer {layer_index} expert {ge}: up_proj.suh differs from expert {local_experts[0]}")
            svh_up_np[le] = f.get_tensor(f"{pfx}.up_proj.svh").astype(np.float16, copy=False)
            suh_dn_np[le] = f.get_tensor(f"{pfx}.down_proj.suh").astype(np.float16, copy=False)
            svh_dn_np[le] = f.get_tensor(f"{pfx}.down_proj.svh").astype(np.float16, copy=False)

            # Vectorized 16x16 tile-block permutation (zero bit repacking!):
            #   up:   [K/16, N/16, 16*bits_up] -> [N/128, K/128, 8_k16, 8_n16, 16*bits_up]
            #   down: [K/16, N/16, 16*bits_dn] -> [K/128, N/128, 8_k16, 8_n16, 16*bits_dn]
            up_t = f.get_tensor(f"{pfx}.up_proj.trellis")
            up_pk = np.ascontiguousarray(
                up_t.reshape(h_blocks, 8, local_halves, 8, 16 * bits_up).transpose(2, 0, 1, 3, 4)
            ).view(np.uint8).reshape(-1)
            raw_up_np[le] = up_pk

            dn_t = f.get_tensor(f"{pfx}.down_proj.trellis")
            dn_pk = np.ascontiguousarray(
                dn_t.reshape(local_halves, 8, h_blocks, 8, 16 * bits_dn).transpose(0, 2, 1, 3, 4)
            ).view(np.uint8).reshape(-1)
            raw_dn_np[le] = dn_pk

    assert suh_in_np is not None

    host_w_up = host_w_dn = None
    expert_to_slot = slot_to_expert = slot_stamp = active_slots = None
    lru_clock = freq_table = last_seen = slot_born = cooldown = lfu_meta = layer_epoch = prefill_freq = None
    pinned_mask = None
    initial_s2e_tuple: tuple[int, ...] | None = None
    initial_freq_tuple: tuple[int, ...] | None = None

    if elastic_min_slots is not None or max_slots < e_local:
        if dev.type == "cuda" and core_storage is not None and elastic_min_slots is not None:
            w_up = core_storage.device_allocate_named(
                f"elastic-L{layer_index}-w13", (max_slots, up_slot_bytes), torch.uint8
            )
            w_dn = core_storage.device_allocate_named(
                f"elastic-L{layer_index}-w2", (max_slots, down_slot_bytes), torch.uint8
            )
        else:
            w_up = _alloc_tensor((max_slots, up_slot_bytes), torch.uint8, dev, persistent=True)
            w_dn = _alloc_tensor((max_slots, down_slot_bytes), torch.uint8, dev, persistent=True)

        s2e_np, e2s_np, pinned_mask_u64, freq_seed_np = resolve_exl3_pin_layout(
            pin_data=pin_data,
            layer_index=layer_index,
            ep_rank=ep_rank,
            e_local=e_local,
            max_slots=max_slots,
            min_slots=elastic_min_slots,
            fallback_counts=fallback_counts,
        )
        if pin_data is not None:
            initial_s2e_tuple = tuple(int(x) for x in s2e_np.tolist())
            initial_freq_tuple = tuple(int(x) for x in freq_seed_np.tolist())
            w_up.copy_(torch.from_numpy(raw_up_np[s2e_np]), non_blocking=False)
            w_dn.copy_(torch.from_numpy(raw_dn_np[s2e_np]), non_blocking=False)
        else:
            w_up.copy_(torch.from_numpy(raw_up_np[:max_slots]), non_blocking=False)
            w_dn.copy_(torch.from_numpy(raw_dn_np[:max_slots]), non_blocking=False)
        if dev.type == "cuda":
            record_numeric_tensor(w_up)
            record_numeric_tensor(w_dn)
        if host_arena is not None:
            hv_up, host_w_up = host_arena.allocate((e_local, up_slot_bytes), torch.uint8, alignment=4096)
            hv_dn, host_w_dn = host_arena.allocate((e_local, down_slot_bytes), torch.uint8, alignment=4096)
            hv_up.copy_(torch.from_numpy(raw_up_np))
            hv_dn.copy_(torch.from_numpy(raw_dn_np))
        else:
            host_w_up = torch.from_numpy(raw_up_np.copy())
            host_w_dn = torch.from_numpy(raw_dn_np.copy())
            if dev.type == "cuda":
                host_w_up = host_w_up.pin_memory()
                host_w_dn = host_w_dn.pin_memory()

        expert_to_slot = _copy_tensor(torch.from_numpy(e2s_np), dev)
        slot_to_expert = _copy_tensor(torch.from_numpy(s2e_np), dev)
        slot_stamp = _copy_tensor(torch.ones((max_slots,), dtype=torch.int64), dev)
        active_slots = _copy_tensor(torch.tensor([max_slots], dtype=torch.int32), dev)
        lru_clock = _copy_tensor(torch.ones((1,), dtype=torch.int64), dev)
        freq_table = _copy_tensor(torch.from_numpy(freq_seed_np), dev)
        last_seen = _alloc_tensor((e_local,), torch.int32, dev, persistent=True, zeros=True)
        slot_born = _alloc_tensor((max_slots,), torch.int32, dev, persistent=True, zeros=True)
        cooldown = _alloc_tensor((e_local,), torch.int32, dev, persistent=True, zeros=True)
        lfu_meta = _alloc_tensor((8,), torch.int32, dev, persistent=True, zeros=True)
        layer_epoch = _alloc_tensor((1,), torch.int32, dev, persistent=True, zeros=True)
        prefill_freq = _alloc_tensor((e_local,), torch.int32, dev, persistent=True, zeros=True)
        mask_i64 = int(np.array([pinned_mask_u64], dtype=np.uint64).view(np.int64)[0])
        pinned_mask = _copy_tensor(torch.tensor([mask_i64], dtype=torch.int64), dev)
        if dev.type == "cuda":
            for t in (last_seen, slot_born, cooldown, lfu_meta, layer_epoch, prefill_freq):
                record_numeric_tensor(t)
    else:
        w_up = _copy_tensor(torch.from_numpy(raw_up_np), dev)
        w_dn = _copy_tensor(torch.from_numpy(raw_dn_np), dev)

    g2l_np = np.full((num_global,), -1, dtype=np.int32)
    for le, ge in enumerate(local_experts):
        g2l_np[ge] = le

    return Exlr8RoutedExpertsWeights(
        layer_index=layer_index,
        num_global_experts=num_global,
        num_local_experts=e_local,
        max_slots=max_slots,
        hidden=hidden,
        inter=inter,
        local_inter=inter,
        local_halves=local_halves,
        topology_mode="ep8" if ep_size == 8 else "ep",
        ep_size=ep_size,
        tp_size=1,
        ep_rank=ep_rank,
        tp_rank=0,
        local_experts=local_experts,
        half_indices=tuple(tuple(range(local_halves)) for _ in range(e_local)),
        bits=bits_up,
        bits_up=bits_up,
        bits_dn=bits_dn,
        up_slot_bytes=up_slot_bytes,
        down_slot_bytes=down_slot_bytes,
        w_up=w_up,
        w_dn=w_dn,
        up_bits=None,
        down_bits=None,
        up_offsets=None,
        down_offsets=None,
        signs_in=None,
        signs_out=None,
        up_su_block=None,
        down_sv_block=None,
        suh_in=_copy_tensor(torch.from_numpy(suh_in_np), dev),
        suh_up=None,
        svh_up=_copy_tensor(torch.from_numpy(svh_up_np), dev),
        suh_dn=_copy_tensor(torch.from_numpy(suh_dn_np), dev),
        svh_dn=_copy_tensor(torch.from_numpy(svh_dn_np), dev),
        out_norm=out_norm_local,
        global_to_local=_copy_tensor(torch.from_numpy(g2l_np), dev),
        sharding_mode="contiguous",
        codebook=EXL3_MCG_CODEBOOK_NAME,
        mul1_codebook=EXL3_MCG_CODEBOOK_ID,
        up_order=EXLR8_UP_ORDER,
        down_order=EXLR8_DOWN_ORDER,
        static_hot=0 if (elastic_min_slots is not None or max_slots < e_local) else e_local,
        elastic_min_slots=elastic_min_slots,
        host_w_up=host_w_up,
        host_w_dn=host_w_dn,
        expert_to_slot=expert_to_slot,
        slot_to_expert=slot_to_expert,
        slot_stamp=slot_stamp,
        active_slots=active_slots,
        lru_clock=lru_clock,
        freq_table=freq_table,
        last_seen=last_seen,
        slot_born=slot_born,
        cooldown=cooldown,
        lfu_meta=lfu_meta,
        layer_epoch=layer_epoch,
        prefill_freq=prefill_freq,
        pinned_mask=pinned_mask,
        initial_slot_to_expert=initial_s2e_tuple,
        initial_freq_seed=initial_freq_tuple,
        cpu_mailbox=cpu_mailbox,
        cpu_hot_masks=cpu_hot_masks,
        cpu_seq_dev=cpu_seq_dev,
        cpu_cold_meta=cpu_cold_meta,
        cpu_cold_tok_ids=cpu_cold_tok_ids,
        route_log_counts=route_log_counts,
        sensitivity_row=sensitivity_row,
    )
