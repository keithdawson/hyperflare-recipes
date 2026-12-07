# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rank-local checkpoint loading for Amazon-FMR/Ergo MXFP4 and MXFP8 checkpoints."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.preparation.persistent import (
    allocated_tensor_bytes,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
)
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

import os
from pathlib import Path
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.packed_host_weights import PackedHostWeights

from .config import ModelConfig
from .exlr8_loader import (
    Exlr8RoutedExpertsWeights,
    Exlr8SharedExpertWeights,
    load_ergo_pin_file,
    load_ergo_sensitivity_table,
    load_exl3_mcg_layer_experts,
    load_exlr8_dense_layer_tensors,
    load_exlr8_layer_experts,
    load_exlr8_shared_as_bf16,
    load_exlr8_shared_expert,
    load_exlr8_vocab,
    parse_exlr8_manifest,
    resolve_exl3_elastic_slots,
    resolve_exl3_stage_slots,
    resolve_exlr8_elastic_min_slots,
    resolve_exlr8_topology,
)
from .residual import residual_coefficients
from .row_fp8_sm89 import (
    RowFP8Weight,
    is_row_fp8_dense_enabled,
    is_row_fp8_head_enabled,
    maybe_row_fp8,
)
from .tfq5_weights import (
    Tfq5Ep2Tp4RoutedExpertsWeights,
    Tfq5Ep8RoutedExpertsWeights,
    Tfq5RoutedExpertsWeights,
    ep2tp4_topology,
    is_ep2tp4_enabled,
    is_ep8_enabled,
    is_mxfp8_dense_enabled,
    load_tfq5_ep2tp4_layer_experts,
    load_tfq5_ep8_layer_experts,
    load_tfq5_layer_experts,
    load_tfq5_lut_fp16,
    prefer_elastic_tfq5_min_slots,
    resolve_ep2tp4_slots,
    resolve_ep8_k_spare,
    resolve_ep8_slots,
    resolve_tfq5_vram_slots,
)


@weight_container(("wqkv", "wo", "q_norm", "k_norm"))
@dataclass(frozen=True)
class AttentionWeights:
    wqkv: object
    wo: object
    q_norm: torch.Tensor
    k_norm: torch.Tensor


@weight_container(("up", "down"))
@dataclass(frozen=True)
class DenseFeedForwardWeights:
    up: object
    down: object


@weight_container(("router", "router_bias", "experts", "expert_output_norm", "shared_up", "shared_down", "shared_output_norm"))
@dataclass(frozen=True)
class MoEFeedForwardWeights:
    router: object
    router_bias: torch.Tensor
    experts: object
    expert_output_norm: torch.Tensor
    shared_up: object
    shared_down: object
    shared_output_norm: torch.Tensor


@weight_container((
    "attention",
    "feed_forward",
    "attention_norm",
    "post_attention_norm",
    "post_attention_branch_coef",
    "post_attention_residual_coef",
    "ffn_norm",
    "post_ffn_norm",
    "post_ffn_branch_coef",
    "post_ffn_residual_coef",
))
@dataclass(frozen=True)
class LayerWeights:
    attention: AttentionWeights
    feed_forward: DenseFeedForwardWeights | MoEFeedForwardWeights
    attention_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    post_attention_branch_coef: torch.Tensor
    post_attention_residual_coef: torch.Tensor
    ffn_norm: torch.Tensor
    post_ffn_norm: torch.Tensor
    post_ffn_branch_coef: torch.Tensor
    post_ffn_residual_coef: torch.Tensor


@weight_container(("embedding", "norm", "head", "layers", "draft", "ep8_stage_buf"))
@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    draft: object | None = None
    host_weights: object | None = None
    mapped_host_bytes: int = 0
    ep8_stage_buf: torch.Tensor | None = None
    vram_cache_pool: object | None = None
    elastic_min_slots: int | None = None
    cpu_mailbox_region: object | None = None
    cpu_mailbox: torch.Tensor | None = None
    cpu_hot_masks_region: object | None = None
    cpu_hot_masks: torch.Tensor | None = None
    cpu_seq_dev: torch.Tensor | None = None
    cpu_cold_meta: torch.Tensor | None = None
    cpu_cold_tok_ids: torch.Tensor | None = None
    route_log_table: torch.Tensor | None = None
    sensitivity_table: torch.Tensor | None = None
    pin_file_sha256: str | None = None

    def reset_expert_caches_for_export(self) -> None:
        if self.ep8_stage_buf is not None:
            self.ep8_stage_buf.zero_()
        for t in (self.cpu_seq_dev, self.cpu_cold_meta, self.cpu_cold_tok_ids, self.route_log_table):
            if t is not None:
                t.zero_()
        if self.cpu_mailbox_region is not None:
            self.cpu_mailbox_region.host_view.zero_()
        if self.cpu_hot_masks_region is not None:
            # Bytes [0..2048): peer hot bitmasks (0xFF); bytes [2048..4096): force_cold bitmasks (0x00)
            self.cpu_hot_masks_region.host_view[:2048].fill_(0xFF)
            self.cpu_hot_masks_region.host_view[2048:].zero_()
        for layer in self.layers:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and isinstance(
                ffn.experts,
                (
                    Tfq5RoutedExpertsWeights,
                    Tfq5Ep8RoutedExpertsWeights,
                    Tfq5Ep2Tp4RoutedExpertsWeights,
                    Exlr8RoutedExpertsWeights,
                ),
            ):
                ffn.experts.reset_lru_for_export()

    def expert_cache_zero_ranges(self) -> tuple[tuple[int, int], ...]:
        vram_buffers = []
        sub_ranges: list[tuple[int, int]] = []
        for layer in self.layers:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights):
                if isinstance(ffn.experts, Tfq5RoutedExpertsWeights):
                    if ffn.experts.host_w_packed is not None:
                        vram_buffers.append(ffn.experts.vram_w_packed)
                elif isinstance(ffn.experts, (Tfq5Ep8RoutedExpertsWeights, Tfq5Ep2Tp4RoutedExpertsWeights)):
                    zr = ffn.experts.decode_lru_zero_range()
                    if zr is not None:
                        sub_ranges.append(zr)
                elif isinstance(ffn.experts, Exlr8RoutedExpertsWeights):
                    sub_ranges.extend(ffn.experts.decode_lru_zero_ranges())
        if self.ep8_stage_buf is not None:
            vram_buffers.append(self.ep8_stage_buf)
        ranges = list(storage_ranges(vram_buffers)) if vram_buffers else []
        ranges.extend(sub_ranges)
        if self.host_weights is not None:
            ranges.extend(
                (start, end - start)
                for start, end in self.host_weights.inactive_ranges()
                if end > start
            )
        if self.cpu_mailbox_region is not None:
            ranges.append((int(self.cpu_mailbox_region.address), int(self.cpu_mailbox_region.extent)))
        if self.cpu_hot_masks_region is not None:
            ranges.append((int(self.cpu_hot_masks_region.address), int(self.cpu_hot_masks_region.extent)))
        return tuple(ranges)

    @property
    def is_exlr8(self) -> bool:
        for layer in self.layers:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and isinstance(ffn.experts, Exlr8RoutedExpertsWeights):
                return True
        return False

    @property
    def is_exlr8_ep8(self) -> bool:
        for layer in self.layers:
            ffn = layer.feed_forward
            if (
                isinstance(ffn, MoEFeedForwardWeights)
                and isinstance(ffn.experts, Exlr8RoutedExpertsWeights)
                and ffn.experts.is_ep8
            ):
                return True
        return False

    @property
    def is_all_resident(self) -> bool:
        found = False
        for layer in self.layers:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and isinstance(ffn.experts, Exlr8RoutedExpertsWeights):
                found = True
                if not ffn.experts.is_all_resident:
                    return False
        return found

    @property
    def is_ep8(self) -> bool:
        for layer in self.layers:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and (
                isinstance(ffn.experts, Tfq5Ep8RoutedExpertsWeights)
                or (isinstance(ffn.experts, Exlr8RoutedExpertsWeights) and ffn.experts.is_ep8)
            ):
                return True
        return False

    @property
    def is_ep2tp4(self) -> bool:
        for layer in self.layers:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and (
                isinstance(ffn.experts, Tfq5Ep2Tp4RoutedExpertsWeights)
                or (isinstance(ffn.experts, Exlr8RoutedExpertsWeights) and ffn.experts.is_ep2tp4)
            ):
                return True
        return False

    @property
    def ep2tp4_slot_summary(self) -> tuple[int, int, int, int] | None:
        for layer in self.layers:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and isinstance(ffn.experts, Tfq5Ep2Tp4RoutedExpertsWeights):
                ex = ffn.experts
                return (ex.num_local_experts, ex.static_hot, ex.decode_lru, ex.local_inter)
        return None

    @property
    def tfq5_vram_slots(self) -> int | None:
        for layer in self.layers:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and isinstance(
                ffn.experts, (Tfq5RoutedExpertsWeights, Tfq5Ep8RoutedExpertsWeights, Tfq5Ep2Tp4RoutedExpertsWeights)
            ):
                return ffn.experts.max_slots
        return None

    @property
    def ep8_slot_summary(self) -> tuple[int, int, int] | None:
        for layer in self.layers:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and isinstance(ffn.experts, (Tfq5Ep8RoutedExpertsWeights, Tfq5Ep2Tp4RoutedExpertsWeights)):
                return (ffn.experts.static_hot, ffn.experts.decode_lru, ffn.experts.cold_experts)
        return None

    @classmethod
    def _load_exlr8(cls, manifest, device, *, shard, progress=None, core_storage=None, draft_snapshot=None):
        dev = torch.device(device)
        before = allocated_tensor_bytes(dev) if dev.type == "cuda" else 0
        snapshot = Path(manifest.snapshot)
        config = ModelConfig.load(snapshot, draft_snapshot=draft_snapshot)
        config.validate_shard(shard)
        exlr8_manifest = parse_exlr8_manifest(snapshot)
        mode, ep_size, _tp_size = resolve_exlr8_topology(shard.world_size, config.num_experts)

        use_row_fp8_dense = (dev.type == "cuda") and (
            os.environ.get("FLARE_ERGO_ROW_FP8_DENSE", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        use_row_fp8_head = (dev.type == "cuda") and (
            os.environ.get("FLARE_ERGO_ROW_FP8_HEAD", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        use_host_emb = (
            core_storage is not None
            and os.getenv("FLARE_ERGO_HOST_EMBEDDING", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        use_row_fp8_router = (dev.type == "cuda") and (
            os.environ.get("FLARE_ERGO_ROW_FP8_ROUTER", "0").strip().lower() not in ("0", "false", "no", "off")
        )
        use_native_exlr8_shared = (
            (dev.type == "cuda")
            and not os.environ.get("FLARE_ERGO_EXLR8_SHARED_BF16_FROM", "").strip()
            and os.environ.get("FLARE_ERGO_EXLR8_NATIVE_SHARED", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )

        # Optional Elastic VMM v2 (disabled by default -> 100% all-VRAM zero-offload)
        elastic_min_slots = None
        if exlr8_manifest.uniform_routed_bits is not None:
            e_local = config.num_experts // ep_size
            slot_up = (exlr8_manifest.per_gpu_routed_bytes(shard.world_size) // len(exlr8_manifest.layers)) // (2 * e_local)
            elastic_min_slots = resolve_exlr8_elastic_min_slots(
                num_local_experts=e_local,
                up_slot_bytes=slot_up,
                down_slot_bytes=slot_up,
                topology_mode=mode,
            )

        host_arena = None
        if core_storage is not None and (use_host_emb or elastic_min_slots is not None):
            host_arena = PackedHostWeights(
                core_storage,
                chunk_bytes=(1200 << 20) if elastic_min_slots is None else (3 << 30),
                alignment=4096,
                name_prefix="ergo-exlr8-host",
            )

        def _pack_dense(w: torch.Tensor):
            if use_row_fp8_dense:
                q = maybe_row_fp8(w)
                if isinstance(q, RowFP8Weight):
                    return q
            t = persistent_copy(w.contiguous()) if dev.type == "cuda" else w.contiguous()
            if dev.type == "cuda":
                record_numeric_tensor(t)
            return t

        def _pack_head(w: torch.Tensor):
            if use_row_fp8_head:
                q = maybe_row_fp8(w)
                if isinstance(q, RowFP8Weight):
                    return q
            t = persistent_copy(w.contiguous()) if dev.type == "cuda" else w.contiguous()
            if dev.type == "cuda":
                record_numeric_tensor(t)
            return t

        loading = nullcontext if (core_storage is None or dev.type != "cuda") else core_storage.transient
        with loading():
            embedding, norm, head = load_exlr8_vocab(
                snapshot,
                config,
                shard,
                dev,
                use_host_emb=use_host_emb,
                host_arena=host_arena,
                quantize_head_fn=_pack_head if use_row_fp8_head else None,
            )
            layers_list: list[LayerWeights] = []
            ep_norm_arg = (shard.rank, ep_size) if mode in ("ep8", "ep") else None
            for layer_idx in range(config.layers):
                dense_t = load_exlr8_dense_layer_tensors(
                    snapshot,
                    layer_idx,
                    config,
                    shard,
                    dev,
                    quantize_dense_fn=_pack_dense if use_row_fp8_dense else None,
                    quantize_router_fn=_pack_dense if use_row_fp8_router else None,
                    ep_shard_out_norm=ep_norm_arg if config.is_moe_layer(layer_idx) else None,
                )
                attn = AttentionWeights(
                    wqkv=dense_t["wqkv"],
                    wo=dense_t["wo"],
                    q_norm=dense_t["q_norm"],
                    k_norm=dense_t["k_norm"],
                )
                if not config.is_moe_layer(layer_idx):
                    ffn = DenseFeedForwardWeights(up=dense_t["dense_up"], down=dense_t["dense_down"])
                else:
                    if use_native_exlr8_shared:
                        shared_up = load_exlr8_shared_expert(
                            snapshot, exlr8_manifest, layer_idx, shard=shard, device=dev
                        )
                        shared_down = None
                    else:
                        sh_up_bf, sh_dn_bf = load_exlr8_shared_as_bf16(
                            snapshot, exlr8_manifest, layer_idx, shard=shard, device=dev
                        )
                        shared_up = _pack_dense(sh_up_bf)
                        shared_down = _pack_dense(sh_dn_bf)
                        del sh_up_bf, sh_dn_bf
                    experts = load_exlr8_layer_experts(
                        snapshot,
                        exlr8_manifest,
                        layer_idx,
                        shard=shard,
                        device=dev,
                        topology=mode,
                        out_norm_full=None,
                        core_storage=core_storage,
                        host_arena=host_arena,
                        elastic_min_slots=elastic_min_slots,
                    )
                    # Attach EP-sharded expert_output_norm directly on experts.out_norm as well as MoEFeedForwardWeights
                    from dataclasses import replace as _dc_replace

                    experts = _dc_replace(experts, out_norm=dense_t["expert_output_norm"])
                    ffn = MoEFeedForwardWeights(
                        router=dense_t["router"],
                        router_bias=dense_t["router_bias"],
                        experts=experts,
                        expert_output_norm=dense_t["expert_output_norm"],
                        shared_up=shared_up,
                        shared_down=shared_down,
                        shared_output_norm=dense_t["shared_output_norm"],
                    )
                layers_list.append(
                    LayerWeights(
                        attention=attn,
                        feed_forward=ffn,
                        attention_norm=dense_t["attention_norm"],
                        post_attention_norm=dense_t["post_attention_norm"],
                        post_attention_branch_coef=dense_t["post_attention_branch_coef"],
                        post_attention_residual_coef=dense_t["post_attention_residual_coef"],
                        ffn_norm=dense_t["ffn_norm"],
                        post_ffn_norm=dense_t["post_ffn_norm"],
                        post_ffn_branch_coef=dense_t["post_ffn_branch_coef"],
                        post_ffn_residual_coef=dense_t["post_ffn_residual_coef"],
                    )
                )

        mapped_host_bytes = 0
        if use_host_emb:
            mapped_host_bytes += int(embedding.nbytes)
        for layer in layers_list:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and isinstance(ffn.experts, Exlr8RoutedExpertsWeights):
                if ffn.experts.host_w_up is not None:
                    mapped_host_bytes += int(ffn.experts.host_w_up.nbytes)
                if ffn.experts.host_w_dn is not None:
                    mapped_host_bytes += int(ffn.experts.host_w_dn.nbytes)

        draft = None
        if draft_snapshot is not None:
            from .dspark_weights import DraftWeights

            with loading():
                draft = DraftWeights.load(
                    draft_snapshot, config, dev, shard, progress=progress, host_arena=host_arena
                )
            if (
                host_arena is not None
                and os.getenv("FLARE_ERGO_HOST_MARKOV_EMBEDDING", "1").strip().lower()
                not in ("0", "false", "no", "off")
            ):
                mapped_host_bytes += int(draft.markov_embedding.nbytes)

        if host_arena is not None:
            host_arena.freeze()

        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=tuple(layers_list),
            allocated_bytes=(allocated_tensor_bytes(dev) - before) if dev.type == "cuda" else 0,
            draft=draft,
            host_weights=host_arena,
            mapped_host_bytes=mapped_host_bytes,
            ep8_stage_buf=None,
            vram_cache_pool=None,
            elastic_min_slots=elastic_min_slots,
        )

    @classmethod
    def _load_exl3_mcg(cls, manifest, device, *, shard, progress=None, core_storage=None, draft_snapshot=None):
        import json as _json
        from safetensors import safe_open

        dev = torch.device(device)
        before = allocated_tensor_bytes(dev) if dev.type == "cuda" else 0
        snapshot = Path(manifest.snapshot)
        config = ModelConfig.load(snapshot, draft_snapshot=draft_snapshot)
        config.validate_shard(shard)

        ep_size = int(shard.world_size)
        e_local = config.num_experts // ep_size
        quant = config.quantization or {}
        bpp = quant.get("bits_per_projection") or {}
        bits_up = int(bpp.get("up_proj", 2))
        bits_dn = int(bpp.get("down_proj", 3))
        up_slot_bytes = (config.moe_intermediate_size * config.hidden * bits_up) // 8
        down_slot_bytes = (config.hidden * config.moe_intermediate_size * bits_dn) // 8
        max_slots, elastic_min_slots = resolve_exl3_elastic_slots(
            num_local_experts=e_local,
            up_slot_bytes=up_slot_bytes,
            down_slot_bytes=down_slot_bytes,
        )
        stage_slots = resolve_exl3_stage_slots(
            num_local_experts=e_local,
            max_slots=max_slots,
            min_slots=elastic_min_slots,
        )

        use_row_fp8_dense = (dev.type == "cuda") and (
            os.environ.get("FLARE_ERGO_ROW_FP8_DENSE", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        use_row_fp8_head = (dev.type == "cuda") and (
            os.environ.get("FLARE_ERGO_ROW_FP8_HEAD", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        use_host_emb = (
            core_storage is not None
            and os.getenv("FLARE_ERGO_HOST_EMBEDDING", "1").strip().lower() not in ("0", "false", "no", "off")
        )

        host_arena = None
        if core_storage is not None:
            host_arena = PackedHostWeights(
                core_storage,
                chunk_bytes=3 << 30,
                alignment=4096,
                name_prefix="ergo-exl3-mia-host",
            )

        # Improvement 3: optional work-domain pin file (unset = stock index-order behavior).
        pin_data = None
        pin_file_sha256 = None
        fallback_counts = None
        raw_pin_path = os.environ.get("FLARE_ERGO_EXL3_PIN_FILE", "").strip()
        if raw_pin_path:
            # L2: Refuse pin file unless Parallax LFU is active and static_hot == 0.
            from .ergo_exlr8_ep8_sm89 import is_exl3_ep8_parallax_lfu_enabled

            if not is_exl3_ep8_parallax_lfu_enabled():
                raise ValueError(
                    "FLARE_ERGO_EXL3_PIN_FILE requires Parallax LFU mode (FLARE_ERGO_EP8_PARALLAX_LFU=1); "
                    "LRU mode with static_hot conflicts with permuted pin layouts"
                )
            raw_sh = os.environ.get("FLARE_ERGO_EP8_STATIC_HOT", "0").strip()
            if raw_sh and int(raw_sh) > 0:
                raise ValueError(
                    f"FLARE_ERGO_EXL3_PIN_FILE requires static_hot=0, got FLARE_ERGO_EP8_STATIC_HOT={raw_sh}"
                )
            pin_data, pin_file_sha256 = load_ergo_pin_file(raw_pin_path)
            raw_fb_path = os.environ.get("FLARE_ERGO_GENERAL_COUNTS_FILE", "").strip()
            if raw_fb_path and Path(raw_fb_path).is_file():
                fallback_counts = _json.loads(Path(raw_fb_path).read_text(encoding="utf-8"))

        # Pandora hybrid GPU (EXL3 hot) || Dual-Socket CPU (MXFP4 cold/overflow) shared buffers:
        #   - 20 MiB named MappedHost mailbox ("ergo_cpu_moe_mailbox", 0 bytes in exported archive)
        #   - 4 KiB named MappedHost hot-residency table ("ergo_cpu_moe_hot_masks", 0 bytes in archive, H6)
        #   - Tiny persistent GPU control/telemetry tables (64 KiB route_log + 64 KiB sensitivity)
        num_moe = sum(1 for li in range(config.layers) if config.is_moe_layer(li))
        cpu_mailbox_region = None
        cpu_mailbox = None
        cpu_hot_masks_region = None
        cpu_hot_masks = None
        cpu_seq_dev = None
        cpu_cold_meta = None
        cpu_cold_tok_ids = None
        route_log_table = None
        sensitivity_table = None
        if core_storage is not None and (elastic_min_slots is not None or max_slots < e_local):
            cpu_mailbox_region = core_storage.host_allocate(
                "ergo_cpu_moe_mailbox", (20 * 1024 * 1024,), torch.uint8
            )
            cpu_mailbox_region.host_view.zero_()
            cpu_mailbox = cpu_mailbox_region.device_view
            cpu_hot_masks_region = core_storage.host_allocate(
                "ergo_cpu_moe_hot_masks", (4096,), torch.uint8
            )
            cpu_hot_masks_region.host_view[:2048].fill_(0xFF)
            cpu_hot_masks_region.host_view[2048:].zero_()
            cpu_hot_masks = cpu_hot_masks_region.device_view
            cpu_seq_dev = persistent_zeros((1,), dtype=torch.int64, device=dev)
            cpu_cold_meta = persistent_zeros((8,), dtype=torch.int32, device=dev)
            cpu_cold_tok_ids = persistent_zeros((128,), dtype=torch.int32, device=dev)
            route_log_table = persistent_zeros((num_moe, config.num_experts), dtype=torch.int32, device=dev)
            raw_sens_path = os.environ.get("FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE", "").strip()
            if raw_sens_path:
                sens_np, _sens_sha = load_ergo_sensitivity_table(
                    raw_sens_path, num_layers=num_moe, num_experts=config.num_experts
                )
                sensitivity_table = persistent_copy(torch.from_numpy(sens_np).to(device=dev))
            else:
                sensitivity_table = persistent_zeros(
                    (num_moe, config.num_experts), dtype=torch.float32, device=dev
                )
            if dev.type == "cuda":
                for t in (cpu_seq_dev, cpu_cold_meta, cpu_cold_tok_ids, route_log_table, sensitivity_table):
                    record_numeric_tensor(t)

        def _pack_dense(w_cpu: torch.Tensor):
            w_dev = w_cpu.contiguous().to(device=dev)
            if use_row_fp8_dense:
                q = maybe_row_fp8(w_dev)
                if isinstance(q, RowFP8Weight):
                    return q
            t = persistent_copy(w_dev) if dev.type == "cuda" else w_dev
            if dev.type == "cuda":
                record_numeric_tensor(t)
            return t

        def _pack_head(w_cpu: torch.Tensor):
            w_dev = w_cpu.contiguous().to(device=dev)
            if use_row_fp8_head:
                q = maybe_row_fp8(w_dev)
                if isinstance(q, RowFP8Weight):
                    return q
            t = persistent_copy(w_dev) if dev.type == "cuda" else w_dev
            if dev.type == "cuda":
                record_numeric_tensor(t)
            return t

        def _copy_f32(w_cpu: torch.Tensor):
            t = w_cpu.to(device=dev, dtype=torch.float32).contiguous()
            if dev.type == "cuda":
                t = persistent_copy(t)
                record_numeric_tensor(t)
            return t

        wm = _json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
        open_cache: dict[str, object] = {}

        def _open_shard(key: str):
            fname = wm[key]
            f = open_cache.get(fname)
            if f is None:
                f = safe_open(str(snapshot / fname), framework="pt", device="cpu")
                open_cache[fname] = f
            return f

        loading = nullcontext if (core_storage is None or dev.type != "cuda") else core_storage.transient
        try:
            with loading():
                # 1. Vocab: tok_embeddings (FP32, MappedHost), norm (FP32), output (BF16 -> RowFP8)
                h0, h1 = shard.partition(config.hidden)
                v0, v1, v_width = config.vocabulary_partition(shard)

                emb_s = _open_shard("tok_embeddings.weight").get_slice("tok_embeddings.weight")
                emb_cpu = torch.empty((config.vocabulary, h1 - h0), dtype=torch.float32)
                for r0 in range(0, config.vocabulary, 16384):
                    r1 = min(config.vocabulary, r0 + 16384)
                    emb_cpu[r0:r1].copy_(emb_s[r0:r1, h0:h1].to(torch.float32))
                if use_host_emb and host_arena is not None:
                    hv_emb, embedding = host_arena.allocate(tuple(emb_cpu.shape), torch.float32, alignment=4096)
                    hv_emb.copy_(emb_cpu)
                else:
                    embedding = _copy_f32(emb_cpu)
                del emb_cpu

                norm = _copy_f32(_open_shard("norm.weight").get_tensor("norm.weight"))

                head_s = _open_shard("output.weight").get_slice("output.weight")
                head_cpu = torch.zeros((v_width, config.hidden), dtype=torch.bfloat16)
                head_cpu[: v1 - v0].copy_(head_s[v0:v1, :].to(torch.bfloat16))
                head = _pack_head(head_cpu)
                del head_cpu

                # 2. Layers 0..63
                layers_list: list[LayerWeights] = []
                moe_layer_ordinal = 0
                for layer_idx in range(config.layers):
                    pfx = f"layers.{layer_idx}"
                    a = config.attention(layer_idx)
                    dim = a.key_dim
                    q0, q1 = shard.partition(a.heads)
                    k0, k1 = shard.replicated_partition(a.kv_heads)
                    q_total = a.heads * dim
                    kv_total = a.kv_heads * dim

                    wqkv_s = _open_shard(f"{pfx}.attention.wqkv.weight").get_slice(f"{pfx}.attention.wqkv.weight")
                    wqkv_cpu = torch.cat((
                        wqkv_s[q0 * dim : q1 * dim, :],
                        wqkv_s[q_total + k0 * dim : q_total + k1 * dim, :],
                        wqkv_s[q_total + kv_total + k0 * dim : q_total + kv_total + k1 * dim, :],
                    ), dim=0)
                    wo_s = _open_shard(f"{pfx}.attention.wo.weight").get_slice(f"{pfx}.attention.wo.weight")
                    wo_cpu = wo_s[:, q0 * dim : q1 * dim]

                    attn = AttentionWeights(
                        wqkv=_pack_dense(wqkv_cpu),
                        wo=_pack_dense(wo_cpu),
                        q_norm=_copy_f32(_open_shard(f"{pfx}.attention.q_norm.weight").get_tensor(f"{pfx}.attention.q_norm.weight")),
                        k_norm=_copy_f32(_open_shard(f"{pfx}.attention.k_norm.weight").get_tensor(f"{pfx}.attention.k_norm.weight")),
                    )
                    del wqkv_cpu, wo_cpu

                    attn_norm = _copy_f32(_open_shard(f"{pfx}.attention_norm.weight").get_tensor(f"{pfx}.attention_norm.weight"))
                    post_attn_norm = _copy_f32(_open_shard(f"{pfx}.post_attention_norm.weight").get_tensor(f"{pfx}.post_attention_norm.weight"))
                    ffn_norm = _copy_f32(_open_shard(f"{pfx}.ffn_norm.weight").get_tensor(f"{pfx}.ffn_norm.weight"))
                    post_ffn_norm = _copy_f32(_open_shard(f"{pfx}.post_ffn_norm.weight").get_tensor(f"{pfx}.post_ffn_norm.weight"))

                    pa_b, pa_r = residual_coefficients(
                        _open_shard(f"{pfx}.post_attention_residual.scale").get_tensor(f"{pfx}.post_attention_residual.scale").to(device=dev)
                    )
                    pf_b, pf_r = residual_coefficients(
                        _open_shard(f"{pfx}.post_ffn_residual.scale").get_tensor(f"{pfx}.post_ffn_residual.scale").to(device=dev)
                    )

                    if not config.is_moe_layer(layer_idx):
                        d0, d1 = shard.partition(config.first_dense_intermediate_size, alignment=64)
                        up_s = _open_shard(f"{pfx}.feed_forward.up.weight").get_slice(f"{pfx}.feed_forward.up.weight")
                        dn_s = _open_shard(f"{pfx}.feed_forward.down.weight").get_slice(f"{pfx}.feed_forward.down.weight")
                        ffn = DenseFeedForwardWeights(
                            up=_pack_dense(up_s[d0:d1, :]),
                            down=_pack_dense(dn_s[:, d0:d1]),
                        )
                    else:
                        # gate_kernel, shared_up_proj, shared_down_proj are stored [in, out] in Ergo checkpoints!
                        gate_raw = _open_shard(f"{pfx}.feed_forward.gate_kernel").get_tensor(f"{pfx}.feed_forward.gate_kernel")
                        router_t = gate_raw.t().contiguous().to(device=dev)
                        if dev.type == "cuda":
                            router_t = persistent_copy(router_t)
                            record_numeric_tensor(router_t)
                        router_bias = _copy_f32(_open_shard(f"{pfx}.feed_forward.router_bias").get_tensor(f"{pfx}.feed_forward.router_bias"))

                        s0, s1 = shard.partition(config.shared_intermediate_size, alignment=64)
                        sh_up_s = _open_shard(f"{pfx}.feed_forward.shared_up_proj").get_slice(f"{pfx}.feed_forward.shared_up_proj")
                        sh_dn_s = _open_shard(f"{pfx}.feed_forward.shared_down_proj").get_slice(f"{pfx}.feed_forward.shared_down_proj")
                        shared_up = _pack_dense(sh_up_s[:, s0:s1].t())
                        shared_down = _pack_dense(sh_dn_s[s0:s1, :].t())
                        shared_out_norm = _copy_f32(
                            _open_shard(f"{pfx}.feed_forward.shared_expert_output_norm.scale").get_tensor(
                                f"{pfx}.feed_forward.shared_expert_output_norm.scale"
                            )
                        )

                        eon_s = _open_shard(f"{pfx}.feed_forward.expert_output_norm.scale").get_slice(
                            f"{pfx}.feed_forward.expert_output_norm.scale"
                        )
                        eon_local = _copy_f32(eon_s[shard.rank * e_local : (shard.rank + 1) * e_local, :])

                        experts = load_exl3_mcg_layer_experts(
                            snapshot,
                            layer_idx,
                            config,
                            shard=shard,
                            device=dev,
                            max_slots=max_slots,
                            elastic_min_slots=elastic_min_slots,
                            out_norm_local=eon_local,
                            core_storage=core_storage,
                            host_arena=host_arena,
                            pin_data=pin_data,
                            fallback_counts=fallback_counts,
                            cpu_mailbox=cpu_mailbox,
                            cpu_hot_masks=cpu_hot_masks,
                            cpu_seq_dev=cpu_seq_dev,
                            cpu_cold_meta=cpu_cold_meta,
                            cpu_cold_tok_ids=cpu_cold_tok_ids,
                            route_log_counts=(
                                route_log_table[moe_layer_ordinal] if route_log_table is not None else None
                            ),
                            sensitivity_row=(
                                sensitivity_table[moe_layer_ordinal] if sensitivity_table is not None else None
                            ),
                        )
                        moe_layer_ordinal += 1
                        ffn = MoEFeedForwardWeights(
                            router=router_t,
                            router_bias=router_bias,
                            experts=experts,
                            expert_output_norm=eon_local,
                            shared_up=shared_up,
                            shared_down=shared_down,
                            shared_output_norm=shared_out_norm,
                        )

                    layers_list.append(
                        LayerWeights(
                            attention=attn,
                            feed_forward=ffn,
                            attention_norm=attn_norm,
                            post_attention_norm=post_attn_norm,
                            post_attention_branch_coef=_copy_f32(pa_b),
                            post_attention_residual_coef=_copy_f32(pa_r),
                            ffn_norm=ffn_norm,
                            post_ffn_norm=post_ffn_norm,
                            post_ffn_branch_coef=_copy_f32(pf_b),
                            post_ffn_residual_coef=_copy_f32(pf_r),
                        )
                    )

                # E-11: Drop persistent 180 MiB ep8_stage_buf; prefill allocates dynamic 21-slot (420 MiB)
                # stage_buf transiently inside PreparedDecoder graph_pool (0 persistent VRAM, 0 S=12 overflow!).
                ep8_stage_buf = None
        finally:
            open_cache.clear()

        mapped_host_bytes = 0
        if use_host_emb:
            mapped_host_bytes += int(embedding.nbytes)
        if cpu_mailbox_region is not None:
            mapped_host_bytes += int(cpu_mailbox_region.extent)
        if cpu_hot_masks_region is not None:
            mapped_host_bytes += int(cpu_hot_masks_region.extent)
        for layer in layers_list:
            ffn = layer.feed_forward
            if isinstance(ffn, MoEFeedForwardWeights) and isinstance(ffn.experts, Exlr8RoutedExpertsWeights):
                if ffn.experts.host_w_up is not None:
                    mapped_host_bytes += int(ffn.experts.host_w_up.nbytes)
                if ffn.experts.host_w_dn is not None:
                    mapped_host_bytes += int(ffn.experts.host_w_dn.nbytes)

        draft = None
        if draft_snapshot is not None:
            from .dspark_weights import DraftWeights

            with loading():
                draft = DraftWeights.load(
                    draft_snapshot, config, dev, shard, progress=progress, host_arena=host_arena
                )
            if (
                host_arena is not None
                and os.getenv("FLARE_ERGO_HOST_MARKOV_EMBEDDING", "1").strip().lower()
                not in ("0", "false", "no", "off")
            ):
                mapped_host_bytes += int(draft.markov_embedding.nbytes)

        if host_arena is not None:
            host_arena.freeze()

        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=tuple(layers_list),
            allocated_bytes=(allocated_tensor_bytes(dev) - before) if dev.type == "cuda" else 0,
            draft=draft,
            host_weights=host_arena,
            mapped_host_bytes=mapped_host_bytes,
            ep8_stage_buf=ep8_stage_buf,
            vram_cache_pool=None,
            elastic_min_slots=elastic_min_slots,
            cpu_mailbox_region=cpu_mailbox_region,
            cpu_mailbox=cpu_mailbox,
            cpu_hot_masks_region=cpu_hot_masks_region,
            cpu_hot_masks=cpu_hot_masks,
            cpu_seq_dev=cpu_seq_dev,
            cpu_cold_meta=cpu_cold_meta,
            cpu_cold_tok_ids=cpu_cold_tok_ids,
            route_log_table=route_log_table,
            sensitivity_table=sensitivity_table,
            pin_file_sha256=pin_file_sha256,
        )

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, core_storage=None, draft_snapshot=None):
        cfg_probe = ModelConfig.load(manifest.snapshot, draft_snapshot=draft_snapshot)
        if cfg_probe.expert_quantization == "exl3":
            return cls._load_exl3_mcg(
                manifest,
                device,
                shard=shard,
                progress=progress,
                core_storage=core_storage,
                draft_snapshot=draft_snapshot,
            )
        if cfg_probe.expert_quantization == "exlr8":
            return cls._load_exlr8(
                manifest,
                device,
                shard=shard,
                progress=progress,
                core_storage=core_storage,
                draft_snapshot=draft_snapshot,
            )
        before = allocated_tensor_bytes(device)
        loading = nullcontext if core_storage is None else core_storage.transient
        with loading(), ErgoWeightLoader(
            manifest,
            device,
            shard=shard,
            progress=progress,
            draft_snapshot=draft_snapshot,
            core_storage=core_storage,
        ) as loader:
            config = loader.config
            h0, h1 = shard.partition(config.hidden)
            use_host_emb = (
                core_storage is not None
                and os.getenv("FLARE_ERGO_HOST_EMBEDDING", "1").strip() != "0"
            )
            if use_host_emb:
                emb_tmp = loader.load_tensor(
                    "tok_embeddings.weight", extent=(slice(None), slice(h0, h1)), temporary=True
                )
                if emb_tmp.dtype != torch.float32:
                    raise ValueError(f"Ergo tok_embeddings.weight must be FP32, got {emb_tmp.dtype}")
                emb_arena = PackedHostWeights(
                    core_storage, chunk_bytes=1 << 30, alignment=4096, name_prefix="ergo-tok-embedding"
                )
                _, embedding = emb_arena.tensor(emb_tmp)
                emb_arena.freeze()
                del emb_tmp
            else:
                embedding = loader.load_tensor("tok_embeddings.weight", extent=(slice(None), slice(h0, h1)))
                if embedding.dtype != torch.float32:
                    raise ValueError(f"Ergo tok_embeddings.weight must be FP32, got {embedding.dtype}")
            norm = loader.load_tensor("norm.weight")
            if norm.dtype != torch.float32 or norm.shape != (config.hidden,):
                raise ValueError("Ergo final norm.weight must be FP32 [hidden_size]")
            v0, v1, width = config.vocabulary_partition(shard)
            head_src = loader._sources["output.weight"]
            if head_src.dtype != torch.bfloat16 or head_src.shape != (config.vocabulary, config.hidden):
                raise ValueError("Ergo output.weight must be BF16 [vocab_size, hidden_size]")
            if is_row_fp8_head_enabled():
                head_tmp = torch.zeros((width, config.hidden), dtype=torch.bfloat16, device=device)
                loader._copy(head_tmp[: v1 - v0], head_src[v0:v1])
                loader._session.flush()
                head = maybe_row_fp8(head_tmp)
                if isinstance(head, torch.Tensor):
                    head = persistent_copy(head)
                del head_tmp
            else:
                head = persistent_zeros((width, config.hidden), dtype=torch.bfloat16, device=device)
                loader._copy(head[: v1 - v0], head_src[v0:v1])
                loader._session.flush()
            layers = tuple(loader.load_layer(i) for i in range(config.layers))
            if loader.host_arena is not None:
                loader.host_arena.freeze()
            host_weights = loader.host_arena
            ep8_stage_buf = None
            max_cold = 0
            slab_words = 0
            for layer in layers:
                ffn = layer.feed_forward
                if isinstance(ffn, MoEFeedForwardWeights) and isinstance(ffn.experts, (Tfq5Ep8RoutedExpertsWeights, Tfq5Ep2Tp4RoutedExpertsWeights)):
                    if ffn.experts.host_w_packed is not None:
                        if int(ffn.experts.static_hot) == 0:
                            k_spare = 0 if isinstance(ffn.experts, Tfq5Ep2Tp4RoutedExpertsWeights) else resolve_ep8_k_spare(int(ffn.experts.max_slots))
                            stage_need = min(
                                int(ffn.experts.num_local_experts),
                                int(ffn.experts.num_local_experts - ffn.experts.max_slots + k_spare),
                            )
                        else:
                            stage_need = int(ffn.experts.cold_experts)
                        if stage_need > max_cold:
                            max_cold = stage_need
                            slab_words = int(ffn.experts.vram_w_packed.shape[1])
            if max_cold > 0:
                if loader.vram_cache_pool is not None:
                    with loader.vram_cache_pool:
                        ep8_stage_buf = torch.zeros((max_cold, slab_words), dtype=torch.int32, device=device)
                else:
                    ep8_stage_buf = persistent_zeros((max_cold, slab_words), dtype=torch.int32, device=device)
                record_numeric_tensor(ep8_stage_buf)
            mapped_host_bytes = (
                host_weights.used_bytes
                if host_weights is not None
                else sum(
                    layer.feed_forward.experts.host_w_packed.nbytes
                    for layer in layers
                    if isinstance(layer.feed_forward, MoEFeedForwardWeights)
                    and isinstance(layer.feed_forward.experts, (Tfq5RoutedExpertsWeights, Tfq5Ep8RoutedExpertsWeights, Tfq5Ep2Tp4RoutedExpertsWeights))
                    and layer.feed_forward.experts.host_w_packed is not None
                )
            )
        draft = None
        if draft_snapshot is not None:
            from .dspark_weights import DraftWeights

            with loading():
                draft = DraftWeights.load(draft_snapshot, config, device, shard, progress=progress)
        return cls(
            config=config,
            shard=shard,
            embedding=embedding,
            norm=norm,
            head=head,
            layers=layers,
            allocated_bytes=allocated_tensor_bytes(device) - before,
            draft=draft,
            host_weights=host_weights,
            mapped_host_bytes=mapped_host_bytes,
            ep8_stage_buf=ep8_stage_buf,
            vram_cache_pool=loader.vram_cache_pool,
            elastic_min_slots=loader.elastic_min_slots,
        )


class ErgoWeightLoader(DirectWeightLoader):
    def __init__(
        self,
        manifest,
        device,
        *,
        shard,
        progress=None,
        prefixes=None,
        draft_snapshot=None,
        core_storage=None,
    ):
        super().__init__(manifest, device, progress=progress, prefixes=prefixes)
        self._snapshot = Path(manifest.snapshot)
        self.config = ModelConfig.load(manifest.snapshot, draft_snapshot=draft_snapshot)
        self.shard = shard
        self.config.validate_shard(shard)
        self.tfq5_lut = None
        self.tfq5_lut_e4m3 = None
        self.tfq5_vram_slots = None
        self.ep8_enabled = False
        self.ep8_static_hot = 0
        self.ep8_decode_lru = 0
        self.ep2tp4_enabled = False
        self.ep2tp4_static_hot = 0
        self.ep2tp4_decode_lru = 0
        self.row_fp8_dense = is_row_fp8_dense_enabled()
        self.mxfp8_dense = False
        self._mxfp8_qplans: dict[tuple[int, int], object] = {}
        self.core_storage = core_storage
        self.host_arena = None
        self.vram_cache_pool = None
        self.elastic_min_slots = None
        want_vram_pool = os.environ.get("FLARE_ERGO_RELEASE_VRAM_CACHE_DURING_TUNE", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        if self.config.expert_quantization == "tfq5":
            self.tfq5_lut = load_tfq5_lut_fp16(self._snapshot, device)
            num_moe_layers = sum(1 for i in range(self.config.layers) if self.config.is_moe_layer(i))
            self.mxfp8_dense = (not self.row_fp8_dense) and is_mxfp8_dense_enabled(shard.world_size)
            if is_ep2tp4_enabled(shard.world_size) and self.config.num_experts % 2 == 0:
                from .ergo_tfq5_ep8_sm89 import build_lut_e4m3_from_fp16

                self.ep2tp4_enabled = True
                self.tfq5_lut_e4m3 = persistent_copy(build_lut_e4m3_from_fp16(self.tfq5_lut))
                record_numeric_tensor(self.tfq5_lut_e4m3)
                e_local = self.config.num_experts // 2
                self.ep2tp4_static_hot, self.ep2tp4_decode_lru = resolve_ep2tp4_slots(
                    num_local_experts=e_local,
                    num_moe_layers=num_moe_layers,
                )
                self.tfq5_vram_slots = self.ep2tp4_static_hot + self.ep2tp4_decode_lru
                if self.ep2tp4_static_hot < e_local and core_storage is not None:
                    self.host_arena = PackedHostWeights(
                        core_storage, chunk_bytes=3 << 30, alignment=4096, name_prefix="ergo-tfq5-ep2tp4-cold"
                    )
                if self.ep2tp4_static_hot == 0 and self.tfq5_vram_slots < e_local and core_storage is not None:
                    self.elastic_min_slots = prefer_elastic_tfq5_min_slots(
                        num_experts=e_local,
                        max_slots=self.tfq5_vram_slots,
                        is_ep2tp4=True,
                    )
                if self.ep2tp4_static_hot == 0 and self.elastic_min_slots is None and core_storage is not None and want_vram_pool:
                    self.vram_cache_pool = core_storage.scratch_pool()
            elif is_ep8_enabled(shard.world_size) and self.config.num_experts % shard.world_size == 0:
                from .ergo_tfq5_ep8_sm89 import build_lut_e4m3_from_fp16

                self.ep8_enabled = True
                self.tfq5_lut_e4m3 = persistent_copy(build_lut_e4m3_from_fp16(self.tfq5_lut))
                record_numeric_tensor(self.tfq5_lut_e4m3)
                e_local = self.config.num_experts // shard.world_size
                self.ep8_static_hot, self.ep8_decode_lru = resolve_ep8_slots(
                    num_local_experts=e_local,
                    num_moe_layers=num_moe_layers,
                    hidden=self.config.hidden,
                    inter=self.config.moe_intermediate_size,
                    device=device,
                    has_draft=draft_snapshot is not None,
                )
                self.tfq5_vram_slots = self.ep8_static_hot + self.ep8_decode_lru
                if self.ep8_static_hot < e_local and core_storage is not None:
                    self.host_arena = PackedHostWeights(
                        core_storage, chunk_bytes=3 << 30, alignment=4096, name_prefix="ergo-tfq5-ep8-cold"
                    )
                if self.ep8_static_hot == 0 and self.tfq5_vram_slots < e_local and core_storage is not None:
                    self.elastic_min_slots = prefer_elastic_tfq5_min_slots(
                        num_experts=e_local,
                        max_slots=self.tfq5_vram_slots,
                        is_ep8=True,
                    )
                if self.ep8_static_hot == 0 and self.elastic_min_slots is None and core_storage is not None and want_vram_pool:
                    self.vram_cache_pool = core_storage.scratch_pool()
            else:
                first, last = shard.partition(self.config.moe_intermediate_size, alignment=128)
                self.tfq5_vram_slots = resolve_tfq5_vram_slots(
                    num_experts=self.config.num_experts,
                    num_moe_layers=num_moe_layers,
                    hidden=self.config.hidden,
                    local_inter=last - first,
                    device=device,
                    has_draft=draft_snapshot is not None,
                )
                if self.tfq5_vram_slots < self.config.num_experts and core_storage is not None:
                    self.host_arena = PackedHostWeights(
                        core_storage, chunk_bytes=3 << 30, alignment=4096, name_prefix="ergo-tfq5-experts"
                    )
                    self.elastic_min_slots = prefer_elastic_tfq5_min_slots(
                        num_experts=self.config.num_experts,
                        max_slots=self.tfq5_vram_slots,
                    )
                    if self.elastic_min_slots is None and want_vram_pool:
                        self.vram_cache_pool = core_storage.scratch_pool()

    @cached_property
    def quantization(self):
        return {}

    def _load_fp32_vector(self, name: str, width: int) -> torch.Tensor:
        tensor = self.load_tensor(name)
        if tensor.dtype != torch.float32 or tensor.shape != (width,):
            raise ValueError(f"{name}: expected FP32 [{width}], got {tensor.dtype} {tuple(tensor.shape)}")
        return tensor

    def _maybe_quantize_mxfp8(self, w_bf16: torch.Tensor):
        """Quantize a temporary BF16 [N, K] weight into persistent RowFP8Weight or MXFP8LinearWeight."""
        if self.row_fp8_dense:
            q = maybe_row_fp8(w_bf16)
            if isinstance(q, RowFP8Weight):
                return q
            out = persistent_copy(q.contiguous())
            record_numeric_tensor(out)
            return out
        if not self.mxfp8_dense or w_bf16.shape[1] % 128 != 0 or w_bf16.shape[0] % 64 != 0:
            out = persistent_copy(w_bf16.contiguous())
            record_numeric_tensor(out)
            return out
        from b12x.gemm import blockscaled
        from b12x.quantization import mxfp8

        w = w_bf16.contiguous()
        n, k = int(w.shape[0]), int(w.shape[1])
        v_s, r_s, m_s = mxfp8.dense_rows_storage_shapes(n, k)
        vals = persistent_empty(v_s, dtype=torch.float8_e4m3fn, device=self.device)
        sr = persistent_empty(r_s, dtype=torch.uint8, device=self.device)
        sm_tmp = torch.empty(m_s, dtype=torch.uint8, device=self.device)
        rows = mxfp8.dense_rows_from_bases(vals, sr, sm_tmp)
        key = (n, k)
        qplan = self._mxfp8_qplans.get(key)
        if qplan is None:
            qplan = mxfp8.plan(mxfp8.query_from_call(w, rows.values, rows.scale_rows, rows.scale_mma))
            self._mxfp8_qplans[key] = qplan
        mxfp8.quantize_rows(w, rows.values, rows.scale_rows, rows.scale_mma, plan=qplan)
        del sm_tmp
        packed = blockscaled.pack_mxfp8_linear_weight(
            rows.values, rows.scale_rows.squeeze(0), allocate=persistent_empty
        )
        for t in (packed.weight.values, packed.weight.scale_rows, packed.weight.scale_mma):
            record_numeric_tensor(t)
        return packed

    def _load_residual_coefs(self, name: str, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        scale = self.load_tensor(name, temporary=True)
        if scale.dtype != torch.float32 or scale.shape != (width,):
            raise ValueError(f"{name}: expected FP32 [{width}], got {scale.dtype} {tuple(scale.shape)}")
        branch_coef, residual_coef = residual_coefficients(scale)
        branch_coef = persistent_copy(branch_coef)
        residual_coef = persistent_copy(residual_coef)
        record_numeric_tensor(branch_coef)
        record_numeric_tensor(residual_coef)
        return branch_coef, residual_coef

    def _load_attention(self, layer: int) -> AttentionWeights:
        prefix = f"layers.{layer}.attention"
        a = self.config.attention(layer)
        dim = a.key_dim
        hidden = self.config.hidden
        q0, q1 = self.shard.partition(a.heads)
        k0, k1 = self.shard.replicated_partition(a.kv_heads)
        q_total = a.heads * dim
        kv_total = a.kv_heads * dim
        local_q = (q1 - q0) * dim
        local_kv = (k1 - k0) * dim

        wqkv_src = self._sources[prefix + ".wqkv.weight"]
        if wqkv_src.dtype != torch.bfloat16 or wqkv_src.shape != (q_total + 2 * kv_total, hidden):
            raise ValueError(f"{prefix}.wqkv.weight: unexpected dtype/shape {wqkv_src.dtype} {tuple(wqkv_src.shape)}")
        quant_dense = self.row_fp8_dense or self.mxfp8_dense
        alloc_fn = torch.empty if quant_dense else persistent_empty
        wqkv_bf = alloc_fn((local_q + 2 * local_kv, hidden), dtype=torch.bfloat16, device=self.device)
        self._copy(wqkv_bf[:local_q], wqkv_src[q0 * dim : q1 * dim])
        self._copy(wqkv_bf[local_q : local_q + local_kv], wqkv_src[q_total + k0 * dim : q_total + k1 * dim])
        self._copy(
            wqkv_bf[local_q + local_kv :],
            wqkv_src[q_total + kv_total + k0 * dim : q_total + kv_total + k1 * dim],
        )

        wo_src = self._sources[prefix + ".wo.weight"]
        if wo_src.dtype != torch.bfloat16 or wo_src.shape != (hidden, q_total):
            raise ValueError(f"{prefix}.wo.weight: unexpected dtype/shape {wo_src.dtype} {tuple(wo_src.shape)}")
        wo_bf = alloc_fn((hidden, local_q), dtype=torch.bfloat16, device=self.device)
        self._copy(wo_bf, wo_src[:, q0 * dim : q1 * dim])
        self._session.flush()
        if quant_dense:
            wqkv = self._maybe_quantize_mxfp8(wqkv_bf)
            wo = self._maybe_quantize_mxfp8(wo_bf)
            del wqkv_bf, wo_bf
        else:
            wqkv, wo = wqkv_bf, wo_bf

        q_norm = self._load_fp32_vector(prefix + ".q_norm.weight", dim)
        k_norm = self._load_fp32_vector(prefix + ".k_norm.weight", dim)
        return AttentionWeights(wqkv=wqkv, wo=wo, q_norm=q_norm, k_norm=k_norm)

    def _load_dense_ffn(self, layer: int) -> DenseFeedForwardWeights:
        prefix = f"layers.{layer}.feed_forward"
        hidden = self.config.hidden
        inter = self.config.first_dense_intermediate_size
        first, last = self.shard.partition(inter, alignment=64)
        local = last - first

        up_src = self._sources[prefix + ".up.weight"]
        down_src = self._sources[prefix + ".down.weight"]
        if up_src.dtype != torch.bfloat16 or up_src.shape != (inter, hidden):
            raise ValueError(f"{prefix}.up.weight: unexpected dtype/shape")
        if down_src.dtype != torch.bfloat16 or down_src.shape != (hidden, inter):
            raise ValueError(f"{prefix}.down.weight: unexpected dtype/shape")
        quant_dense = self.row_fp8_dense or self.mxfp8_dense
        alloc_fn = torch.empty if quant_dense else persistent_empty
        up_bf = alloc_fn((local, hidden), dtype=torch.bfloat16, device=self.device)
        down_bf = alloc_fn((hidden, local), dtype=torch.bfloat16, device=self.device)
        self._copy(up_bf, up_src[first:last])
        self._copy(down_bf, down_src[:, first:last])
        self._session.flush()
        if quant_dense:
            up = self._maybe_quantize_mxfp8(up_bf)
            down = self._maybe_quantize_mxfp8(down_bf)
            del up_bf, down_bf
        else:
            up, down = up_bf, down_bf
        return DenseFeedForwardWeights(up=up, down=down)

    def _load_moe_ffn(self, layer: int) -> MoEFeedForwardWeights:
        prefix = f"layers.{layer}.feed_forward"
        c = self.config
        hidden = c.hidden
        num_experts = c.num_experts
        inter = c.moe_intermediate_size
        shared_inter = c.shared_intermediate_size

        # gate_kernel, shared_up_proj, and shared_down_proj are stored [in, out] in Ergo checkpoints.
        gate_raw = self.load_tensor(prefix + ".gate_kernel", temporary=True)
        if gate_raw.dtype != torch.bfloat16 or gate_raw.shape != (hidden, num_experts):
            raise ValueError(f"{prefix}.gate_kernel: expected BF16 [{hidden}, {num_experts}]")
        quant_dense = self.row_fp8_dense or self.mxfp8_dense
        from .fused_router_sm89 import is_fused_router_enabled

        if self.row_fp8_dense and not is_fused_router_enabled():
            router = self._maybe_quantize_mxfp8(gate_raw.t())
        else:
            router = persistent_copy(gate_raw.t().contiguous())
            record_numeric_tensor(router)
        del gate_raw

        router_bias = self._load_fp32_vector(prefix + ".router_bias", num_experts)

        s0, s1 = self.shard.partition(shared_inter, alignment=64)
        shared_up_raw = self.load_tensor(prefix + ".shared_up_proj", extent=(slice(None), slice(s0, s1)), temporary=True)
        if shared_up_raw.dtype != torch.bfloat16 or shared_up_raw.shape != (hidden, s1 - s0):
            raise ValueError(f"{prefix}.shared_up_proj: unexpected dtype/shape")
        if quant_dense:
            shared_up = self._maybe_quantize_mxfp8(shared_up_raw.t())
        else:
            shared_up = persistent_copy(shared_up_raw.t().contiguous())
            record_numeric_tensor(shared_up)
        del shared_up_raw

        shared_down_raw = self.load_tensor(prefix + ".shared_down_proj", extent=(slice(s0, s1), slice(None)), temporary=True)
        if shared_down_raw.dtype != torch.bfloat16 or shared_down_raw.shape != (s1 - s0, hidden):
            raise ValueError(f"{prefix}.shared_down_proj: unexpected dtype/shape")
        if quant_dense:
            shared_down = self._maybe_quantize_mxfp8(shared_down_raw.t())
        else:
            shared_down = persistent_copy(shared_down_raw.t().contiguous())
            record_numeric_tensor(shared_down)
        del shared_down_raw

        shared_output_norm = self._load_fp32_vector(prefix + ".shared_expert_output_norm.scale", hidden)
        experts = self._load_routed_experts(layer)
        if isinstance(experts, (Tfq5Ep8RoutedExpertsWeights, Tfq5Ep2Tp4RoutedExpertsWeights)):
            enorm_raw = self.load_tensor(prefix + ".expert_output_norm.scale", temporary=True)
            if enorm_raw.dtype != torch.float32 or enorm_raw.shape != (num_experts, hidden):
                raise ValueError(f"{prefix}.expert_output_norm.scale: expected FP32 [{num_experts}, {hidden}]")
            idx_t = torch.tensor(experts.local_experts, dtype=torch.long, device=enorm_raw.device)
            expert_output_norm = persistent_copy(enorm_raw.index_select(0, idx_t).contiguous())
            record_numeric_tensor(expert_output_norm)
            del enorm_raw, idx_t
        else:
            expert_output_norm = self.load_tensor(prefix + ".expert_output_norm.scale")
            if expert_output_norm.dtype != torch.float32 or expert_output_norm.shape != (num_experts, hidden):
                raise ValueError(f"{prefix}.expert_output_norm.scale: expected FP32 [{num_experts}, {hidden}]")
        return MoEFeedForwardWeights(
            router=router,
            router_bias=router_bias,
            experts=experts,
            expert_output_norm=expert_output_norm,
            shared_up=shared_up,
            shared_down=shared_down,
            shared_output_norm=shared_output_norm,
        )

    def _load_routed_experts(self, layer: int):
        prefix = f"layers.{layer}.feed_forward"
        c = self.config
        hidden = c.hidden
        inter = c.moe_intermediate_size
        count = c.num_experts
        fmt = c.expert_quantization
        if fmt == "tfq5":
            if self.ep2tp4_enabled:
                return load_tfq5_ep2tp4_layer_experts(
                    snapshot=self._snapshot,
                    layer=layer,
                    moe_layer_idx=layer - c.num_dense_blocks,
                    num_experts=count,
                    hidden=hidden,
                    inter=inter,
                    rank=self.shard.rank,
                    world_size=self.shard.world_size,
                    lut_fp16=self.tfq5_lut,
                    lut_e4m3=self.tfq5_lut_e4m3,
                    device=self.device,
                    static_hot=self.ep2tp4_static_hot,
                    decode_lru=self.ep2tp4_decode_lru,
                    host_arena=self.host_arena,
                    vram_cache_pool=self.vram_cache_pool,
                    core_storage=self.core_storage,
                    elastic_min_slots=self.elastic_min_slots,
                )
            if self.ep8_enabled:
                return load_tfq5_ep8_layer_experts(
                    snapshot=self._snapshot,
                    layer=layer,
                    moe_layer_idx=layer - c.num_dense_blocks,
                    num_experts=count,
                    hidden=hidden,
                    inter=inter,
                    rank=self.shard.rank,
                    world_size=self.shard.world_size,
                    lut_fp16=self.tfq5_lut,
                    lut_e4m3=self.tfq5_lut_e4m3,
                    device=self.device,
                    static_hot=self.ep8_static_hot,
                    decode_lru=self.ep8_decode_lru,
                    host_arena=self.host_arena,
                    vram_cache_pool=self.vram_cache_pool,
                    core_storage=self.core_storage,
                    elastic_min_slots=self.elastic_min_slots,
                )
            first, last = self.shard.partition(inter, alignment=128)
            return load_tfq5_layer_experts(
                snapshot=self._snapshot,
                layer=layer,
                num_experts=count,
                hidden=hidden,
                inter=inter,
                first=first,
                last=last,
                lut_fp16=self.tfq5_lut,
                device=self.device,
                vram_slots=self.tfq5_vram_slots,
                host_arena=self.host_arena,
                vram_cache_pool=self.vram_cache_pool,
                core_storage=self.core_storage,
                elastic_min_slots=self.elastic_min_slots,
            )
        first, last = self.shard.partition(inter, alignment=64)
        if fmt == "bf16":
            raise NotImplementedError(
                "Ergo BF16 routed experts are not yet implemented; prepare Amazon-FMR/Ergo (MXFP4) or Amazon-FMR/Ergo-mxfp8 (MXFP8)"
            )

        up_src = self._sources[prefix + ".up_proj"]
        up_scale_src = self._sources[prefix + ".up_proj_scale"]
        down_src = self._sources[prefix + ".down_proj"]
        down_scale_src = self._sources[prefix + ".down_proj_scale"]

        # Expose stacked [E, out, in] checkpoint tensors through per-expert aliases so the shared
        # DirectWeightLoader expert preparation and provenance paths apply unchanged.
        prefixes = tuple(f"{prefix}.experts.{i}" for i in range(count))
        aliases = {}
        for i, expert_prefix in enumerate(prefixes):
            aliases[f"{expert_prefix}.up_proj.weight"] = up_src[i]
            aliases[f"{expert_prefix}.up_proj.weight_scale"] = up_scale_src[i]
            aliases[f"{expert_prefix}.down_proj.weight"] = down_src[i]
            aliases[f"{expert_prefix}.down_proj.weight_scale"] = down_scale_src[i]
        self._sources.update(aliases)
        try:
            if fmt == "mxfp4":
                return self.load_fp4_experts(
                    prefixes,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    intermediate_range=(first, last),
                    format="mxfp4",
                    activation_mode="a8",
                    activation="relu2",
                    projection_names=("up_proj", "down_proj"),
                )
            if fmt == "mxfp8":
                return self.load_mxfp8_experts(
                    prefixes,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    intermediate_range=(first, last),
                    activation="relu2",
                    projection_names=("up_proj", "down_proj"),
                )
            raise ValueError(f"unsupported Ergo expert quantization: {fmt!r}")
        finally:
            for name in aliases:
                del self._sources[name]

    def load_layer(self, layer: int) -> LayerWeights:
        prefix = f"layers.{layer}"
        hidden = self.config.hidden
        attention = self._load_attention(layer)
        ffn = self._load_moe_ffn(layer) if self.config.is_moe_layer(layer) else self._load_dense_ffn(layer)
        attention_norm = self._load_fp32_vector(prefix + ".attention_norm.weight", hidden)
        post_attention_norm = self._load_fp32_vector(prefix + ".post_attention_norm.weight", hidden)
        attn_branch_coef, attn_res_coef = self._load_residual_coefs(prefix + ".post_attention_residual.scale", hidden)
        ffn_norm = self._load_fp32_vector(prefix + ".ffn_norm.weight", hidden)
        post_ffn_norm = self._load_fp32_vector(prefix + ".post_ffn_norm.weight", hidden)
        ffn_branch_coef, ffn_res_coef = self._load_residual_coefs(prefix + ".post_ffn_residual.scale", hidden)
        return LayerWeights(
            attention=attention,
            feed_forward=ffn,
            attention_norm=attention_norm,
            post_attention_norm=post_attention_norm,
            post_attention_branch_coef=attn_branch_coef,
            post_attention_residual_coef=attn_res_coef,
            ffn_norm=ffn_norm,
            post_ffn_norm=post_ffn_norm,
            post_ffn_branch_coef=ffn_branch_coef,
            post_ffn_residual_coef=ffn_res_coef,
        )
