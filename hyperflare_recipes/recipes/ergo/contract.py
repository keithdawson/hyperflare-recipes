# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ergo text graph bindings, continuation state, and 1-plane packed paged KV history contract."""

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .frontend import FRONTEND
from .pool import PAGE_TOKENS

CUDA_VMM_GRANULARITY_BYTES = 2 << 20
# Under TP8 TFQ5 (3.0 MiB/expert/layer), 8 experts = 24.000 MiB/L = exact 12 x 2 MiB VMM granules.
ELASTIC_BAND_QUANTUM_TP8 = 8


def elastic_expert_bands(
    num_experts: int = 256,
    min_slots: int = 64,
    max_slots: int = 192,
    band_slots: int = ELASTIC_BAND_QUANTUM_TP8,
) -> list[dict[str, int]]:
    """Return 2 MiB-aligned elastic expert bands in shrink yield order (highest ``band_id`` first)."""
    if type(num_experts) is not int or num_experts <= 0:
        raise ValueError(f"Ergo num_experts must be positive int, got {num_experts!r}")
    if type(max_slots) is not int or not 0 < max_slots <= num_experts:
        raise ValueError(f"Ergo max_slots must be in (0, {num_experts}], got {max_slots!r}")
    if type(min_slots) is not int or not 0 < min_slots < max_slots:
        raise ValueError(f"Ergo min_slots must be in (0, {max_slots}), got {min_slots!r}")
    if type(band_slots) is not int or band_slots <= 0 or (max_slots - min_slots) % band_slots != 0:
        raise ValueError(
            f"Ergo elastic band_slots ({band_slots}) must divide max_slots - min_slots ({max_slots - min_slots})"
        )
    raw_bands: list[tuple[int, int]] = []
    top = max_slots
    while top > min_slots:
        raw_bands.append((top - band_slots, top))
        top -= band_slots
    count = len(raw_bands)
    return [
        {"band_id": count - 1 - idx, "slot_start": start, "slot_end": end}
        for idx, (start, end) in enumerate(raw_bands)
    ]


def elastic_expert_cache_contract(weights, *, validate_vmm_alignment: bool = True) -> dict | None:
    """Build ``elastic_expert_cache`` contract for Ergo TFQ5 (single-tensor) or EXLR8 (dual-tensor)."""
    from .exlr8_loader import Exlr8RoutedExpertsWeights
    from .tfq5_weights import Tfq5Ep2Tp4RoutedExpertsWeights, Tfq5Ep8RoutedExpertsWeights, Tfq5RoutedExpertsWeights
    from .weights import MoEFeedForwardWeights

    min_slots = getattr(weights, "elastic_min_slots", None)
    if min_slots is None:
        return None
    layers: list[int] = []
    common_geom: tuple[int, int, int] | None = None  # (num_experts, max_slots, band_slots)
    per_layer_w13: dict[int, int] = {}
    per_layer_w2: dict[int, int] = {}
    for layer_index, layer in enumerate(weights.layers):
        ffn = layer.feed_forward
        if not isinstance(ffn, MoEFeedForwardWeights):
            continue
        ex = ffn.experts
        if isinstance(ex, (Tfq5RoutedExpertsWeights, Tfq5Ep8RoutedExpertsWeights, Tfq5Ep2Tp4RoutedExpertsWeights)):
            if ex.host_w_packed is None:
                raise ValueError(f"Elastic TFQ5 layer {layer_index} requires MappedHost host_w_packed")
            is_ep8 = isinstance(ex, Tfq5Ep8RoutedExpertsWeights)
            is_ep2tp4 = isinstance(ex, Tfq5Ep2Tp4RoutedExpertsWeights)
            n_exp = int(ex.num_local_experts) if (is_ep8 or is_ep2tp4) else int(ex.num_experts)
            b_quantum = 1 if is_ep8 else (4 if is_ep2tp4 else ELASTIC_BAND_QUANTUM_TP8)
            layer_common = (n_exp, int(ex.max_slots), b_quantum)
            w13_sb, w2_sb = int(ex.vram_w_packed[0].nbytes), 0
        elif isinstance(ex, Exlr8RoutedExpertsWeights):
            if ex.host_w_up is None or ex.host_w_dn is None:
                raise ValueError(f"Elastic EXLR8 layer {layer_index} requires MappedHost host_w_up/host_w_dn")
            n_exp = int(ex.num_local_experts)
            b_quantum = 1 if ex.is_ep8 else (4 if ex.is_ep2tp4 else ELASTIC_BAND_QUANTUM_TP8)
            layer_common = (n_exp, int(ex.max_slots), b_quantum)
            w13_sb, w2_sb = int(ex.up_slot_bytes), int(ex.down_slot_bytes)
        else:
            continue
        if common_geom is None:
            common_geom = layer_common
        elif layer_common != common_geom:
            raise ValueError(f"Elastic layer {layer_index} common geometry {layer_common} != {common_geom}")
        layers.append(layer_index)
        per_layer_w13[layer_index] = w13_sb
        per_layer_w2[layer_index] = w2_sb
    if common_geom is None:
        raise ValueError("Elastic expert cache requires at least one TFQ5 or EXLR8 routed MoE layer")
    num_experts, max_slots, band_slots = common_geom
    # Baseline slot bytes = most frequent value across layers (keeps overrides minimal, e.g. only Layer 5).
    from collections import Counter

    w13_slot_bytes = Counter(per_layer_w13.values()).most_common(1)[0][0]
    w2_slot_bytes = Counter(per_layer_w2.values()).most_common(1)[0][0]
    layer_w13_overrides = {str(li): sb for li, sb in per_layer_w13.items() if sb != w13_slot_bytes}
    layer_w2_overrides = {str(li): sb for li, sb in per_layer_w2.items() if sb != w2_slot_bytes}
    if any((sb == 0) != (w2_slot_bytes == 0) for sb in per_layer_w2.values()):
        raise ValueError("Elastic layers cannot mix single-tensor (w2==0) and dual-tensor (w2>0) layouts")
    bands = elastic_expert_bands(
        num_experts=num_experts,
        min_slots=int(min_slots),
        max_slots=max_slots,
        band_slots=band_slots,
    )
    if validate_vmm_alignment:
        for sb in set(per_layer_w13.values()) | set(per_layer_w2.values()):
            if sb == 0:
                continue
            if (int(min_slots) * sb) % CUDA_VMM_GRANULARITY_BYTES != 0:
                raise ValueError(f"Elastic pinned base bytes ({int(min_slots) * sb}) must be 2 MiB-aligned")
            for band in bands:
                band_bytes = (band["slot_end"] - band["slot_start"]) * sb
                if band_bytes % CUDA_VMM_GRANULARITY_BYTES != 0:
                    raise ValueError(f"Elastic band {band['band_id']} bytes ({band_bytes}) must be 2 MiB-aligned")
    out = {
        "num_experts": num_experts,
        "min_slots": int(min_slots),
        "max_slots": max_slots,
        "w13_bytes_per_slot": w13_slot_bytes,
        "w2_bytes_per_slot": w2_slot_bytes,
        "bands": bands,
        "layers": layers,
    }
    if layer_w13_overrides:
        out["layer_w13_bytes_per_slot"] = layer_w13_overrides
    if layer_w2_overrides:
        out["layer_w2_bytes_per_slot"] = layer_w2_overrides
    return out


def register_elastic_expert_buffers(buffers: dict, weights) -> None:
    """Register per-layer TFQ5 (single-tensor) or EXLR8 (dual-tensor) elastic LRU execution buffers."""
    import torch
    from .exlr8_loader import Exlr8RoutedExpertsWeights
    from .tfq5_weights import Tfq5Ep2Tp4RoutedExpertsWeights, Tfq5Ep8RoutedExpertsWeights, Tfq5RoutedExpertsWeights
    from .weights import MoEFeedForwardWeights

    if getattr(weights, "elastic_min_slots", None) is None:
        return
    tfq_mapping = (
        ("vram_w13", "vram_w_packed"),
        ("host_w13", "host_w_packed"),
        ("expert_to_slot", "expert_to_slot"),
        ("slot_to_expert", "slot_to_expert"),
        ("slot_last_used", "slot_stamp"),
        ("active_slots", "active_slots"),
    )
    exlr8_mapping = (
        ("vram_w13", "w_up"),
        ("host_w13", "host_w_up"),
        ("vram_w2", "w_dn"),
        ("host_w2", "host_w_dn"),
        ("expert_to_slot", "expert_to_slot"),
        ("slot_to_expert", "slot_to_expert"),
        ("slot_last_used", "slot_stamp"),
        ("active_slots", "active_slots"),
    )
    for layer_index, layer in enumerate(weights.layers):
        ffn = layer.feed_forward
        if not isinstance(ffn, MoEFeedForwardWeights):
            continue
        ex = ffn.experts
        if isinstance(ex, (Tfq5RoutedExpertsWeights, Tfq5Ep8RoutedExpertsWeights, Tfq5Ep2Tp4RoutedExpertsWeights)):
            mapping = tfq_mapping
        elif isinstance(ex, Exlr8RoutedExpertsWeights):
            mapping = exlr8_mapping
        else:
            continue
        prefix = f"elastic.L{layer_index}"
        for contract_field, attr in mapping:
            tensor = getattr(ex, attr, None)
            if tensor is None:
                raise ValueError(f"Elastic layer {layer_index} missing required buffer {attr!r}")
            name = f"{prefix}.{contract_field}"
            if name in buffers:
                raise ValueError(f"Duplicate elastic execution buffer {name!r}")
            buffers[name] = tensor
        # Optional Improvement 3 buffers allowing runtime pin-file hot-reload without re-export.
        # C0: export int16 freq_table via uint8 view so Helios execution_manifest accepts it on all builds.
        for opt_field, opt_attr in (("pinned_mask", "pinned_mask"), ("freq_table", "freq_table")):
            opt_tensor = getattr(ex, opt_attr, None)
            if opt_tensor is not None:
                opt_name = f"{prefix}.{opt_field}"
                if opt_name not in buffers:
                    buffers[opt_name] = (
                        opt_tensor.view(torch.uint8)
                        if opt_field == "freq_table" and opt_tensor.dtype == torch.int16
                        else opt_tensor
                    )
    # Optional global Ergo hybrid CPU-MoE / route-logging device tables.
    route_log_table = getattr(weights, "route_log_table", None)
    if route_log_table is not None and "ergo.route_log_counts" not in buffers:
        buffers["ergo.route_log_counts"] = route_log_table
    sensitivity_table = getattr(weights, "sensitivity_table", None)
    if sensitivity_table is not None and "ergo.cpu_moe_sensitivity" not in buffers:
        buffers["ergo.cpu_moe_sensitivity"] = sensitivity_table


def prepare(signatures, buffers, pool, *, vocabulary, drafting: bool = False, elastic_expert_cache=None):
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()}}
    if "decode" in inputs:
        inputs["decode"].pop("token_ids", None)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        dict(
            state=c.state_view("state_pool", pool.layout.row_bytes, offset=consumed.offset, nbytes=consumed.nbytes),
            lag_tokens=0,
        )
        if drafting
        else None
    )
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE, tokens_per_record=1)
        for name, tensor in pool.pages.items()
    ]
    contract = c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        regions=[
            dict(
                kind=p.CONTINUATION_STATE,
                storage=continuation,
                tokens_per_record=1,
                window_tokens=0,
            ),
            *regions,
        ],
        graphs=c.graph_contracts(
            signatures,
            inputs,
            continuation=continuation,
            pending=c.state_view("request_pending_token", 8),
            cursor=cursor,
        ),
        frontend=FRONTEND,
    )
    if elastic_expert_cache is not None:
        contract["elastic_expert_cache"] = elastic_expert_cache
    return contract
