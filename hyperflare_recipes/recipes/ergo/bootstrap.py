# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare single- or multi-rank Pure-TP Ergo graphs with FP8 hybrid KV caches."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
import gc
import hashlib
import json
import os
from pathlib import Path

import torch

from hyperflare_recipes.components.collectives import (
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_dma_all_reduce_runtime,
    create_dma_reduce_scatter_runtime,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_modes,
    prefill_variants,
    terminal_prefill_capacities,
)
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.components.capacity import (
    batch_capacities,
    parallel_speculative_shapes,
    prefill_capacities,
    request_capacity,
    serving_modes,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .contract import (
    elastic_expert_cache_contract,
    prepare as prepare_contract,
    register_elastic_expert_buffers,
)
from .decoder import PreparedDecoder, Scratch
from .frontend import prepare_frontend, runtime_assets
from .moe import MOE_MAX_CHUNK_TOKENS, dma_route_min_tokens, register_dma_route_runtime
from .pool import ContinuationPool, PAGE_TOKENS, continuation_layout, page_bytes
from .row_fp8_sm89 import is_bf16_logits_enabled
from .recipe import ErgoParameters, RECIPE
from .weights import ModelWeights


def _default_parameters() -> ErgoParameters:
    return RECIPE.parameters


def _ergo_dma_max_bytes(*, tokens: int, hidden: int, routed_width: int) -> int:
    """Compute DmaAllReduce max_bytes for Ergo prefill and large route_reduce.

    Controlled by ``FLARE_ERGO_DMA_MAX_MB`` (default ``64`` MiB = zero chunking for
    512-row MoE route_reduce and 4096-row wo/shared_reduce; set ``16`` or ``32`` for
    tighter VRAM budgets at the cost of 4x/2x chunked DMA calls in prefill4096).
    """
    raw = os.getenv("FLARE_ERGO_DMA_MAX_MB", "64").strip()
    cap_mb = int(raw) if raw else 64
    if cap_mb <= 0:
        raise ValueError(f"FLARE_ERGO_DMA_MAX_MB must be positive, got {raw!r}")
    needed = max(
        tokens * hidden * 2,
        min(tokens, MOE_MAX_CHUNK_TOKENS) * routed_width * 2,
    )
    row_bytes = routed_width * 2
    cap_bytes = max(row_bytes, (cap_mb << 20) // row_bytes * row_bytes)
    return min(needed, cap_bytes)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: ErgoParameters = field(default_factory=_default_parameters)
    device: int = 0
    devices: tuple[int, ...] | None = None
    hosts: tuple[str, ...] | None = None
    minimum_pages: int = 8
    draft_checkpoint: str | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def drafting(self) -> bool:
        return self.parameters.speculation is not None and self.draft_checkpoint is not None

    @property
    def max_verify_samples(self) -> int:
        """Per-round ``batch * width`` ceiling for decoupled-width verification (avoids C32 +1.44 GiB bloat).

        Defaults to ``144`` (= C16 x W9) when ``max_active > 16`` and ``speculative_fixed_width``
        is unset, so C1..C16 keep full W=9 while C24 narrows to W=6 (24x6=144) and C32 narrows
        to W=4 (32x4=128). Override via ``FLARE_ERGO_MAX_VERIFY_SAMPLES`` (``0`` disables).
        """
        if self.speculative_fixed_width is not None:
            return 0
        raw = os.getenv("FLARE_ERGO_MAX_VERIFY_SAMPLES", "").strip()
        if raw:
            val = int(raw)
            if val < 0:
                raise ValueError(f"FLARE_ERGO_MAX_VERIFY_SAMPLES must be non-negative, got {raw!r}")
            return val
        return 144 if self.max_active > 16 else 0

    @property
    def speculative_round_shapes(self) -> tuple[tuple[int, int, int], ...]:
        if not self.drafting:
            return ()
        raw_shapes = parallel_speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
            self.speculative_graph_budget or 64,
            fixed_width=self.speculative_fixed_width,
        )
        cap = self.max_verify_samples
        clamp_packed_w = os.getenv("FLARE_ERGO_CLAMP_PACKED_WIDTH", "1").strip().lower() not in (
            "0", "false", "no", "off"
        )
        if cap <= 0 and not clamp_packed_w:
            return raw_shapes
        seen: set[tuple[int, int, int]] = set()
        decoupled: list[tuple[int, int, int]] = []
        for batch, width, packed in raw_shapes:
            if width > 1:
                min_w = (packed + batch - 1) // batch
                if clamp_packed_w:
                    eff_w = min(width, min_w + 1, packed - batch + 1)
                else:
                    eff_w = width
                if cap > 0 and batch * eff_w > cap:
                    eff_w = min(eff_w, max(1, cap // batch), packed - batch + 1)
                eff_w = max(eff_w, min_w)
                eff_packed = min(packed, batch * eff_w)
            else:
                eff_w = width
                eff_packed = packed
            entry = (batch, eff_w, eff_packed)
            if entry not in seen:
                seen.add(entry)
                decoupled.append(entry)
        if (
            self.speculative_fixed_width is None
            and os.getenv("FLARE_ERGO_SPEC_CATALOG_V3", "1").strip().lower() not in ("0", "false", "no", "off")
        ):
            max_w = max(self.speculative_widths, default=1)
            tok_cap = self.speculative_token_capacity
            # Silicon Override #1 (v3b / 94-graph budget=28): preserve prose sweet spots
            # (2,5,7)/(4,5,13)/(16,4,47) + B=1 W=9 cc1 stability; upgrade only C=8 (8,5,25)->(8,5,36).
            upgrades = {
                (8, 5, 25): (8, 5, 36),
            }
            upgraded: list[tuple[int, int, int]] = []
            seen_u: set[tuple[int, int, int]] = set()
            for item in decoupled:
                cand = upgrades.get(item, item)
                b, w, p = cand
                if p <= tok_cap and (cap <= 0 or b * w <= cap) and w <= max_w:
                    item = cand
                if item not in seen_u:
                    seen_u.add(item)
                    upgraded.append(item)
            upgraded.sort(key=lambda x: (x[1] > 1, x[0], x[2], x[1]))
            return tuple(upgraded)
        return tuple(decoupled)

    @property
    def max_draft_logit_rows(self) -> int:
        if not self.drafting:
            return 0
        return max(
            (b * (w - 1) for b, w, _ in self.speculative_round_shapes if w > 1),
            default=request_capacity(self.max_active) * max(1, self.draft_tokens),
        )

    @property
    def draft_tokens(self) -> int:
        return max(self.speculative_widths) - 1 if self.drafting else 0

    @property
    def decode_tokens(self) -> int:
        return max((p for _, _, p in self.speculative_round_shapes), default=request_capacity(self.max_active))

    @property
    def decode_samples(self) -> int:
        return max((b * w for b, w, _ in self.speculative_round_shapes), default=request_capacity(self.max_active))

    def __post_init__(self):
        if not isinstance(self.parameters, ErgoParameters):
            raise TypeError("Ergo PreparationConfig requires ErgoParameters")
        from ignition.planning import host_shape_error

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error is not None:
            raise ValueError(error)
        if self.devices is not None:
            placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
            if (
                not isinstance(self.devices, tuple)
                or len(self.devices) not in (1, 2, 4, 8, 16)
                or len(set(placements)) != len(self.devices)
                or (
                    self.hosts is not None
                    and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                )
                or any(type(d) is not int or d < 0 for d in self.devices)
            ):
                raise ValueError("Ergo requires 1, 2, 4, 8, or 16 distinct CUDA devices")
        elif self.hosts is not None:
            raise ValueError("ranks on separate hosts require their devices")
        request_capacity(self.max_active)
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("Ergo context must be 128-aligned in [128, 1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("Ergo prefill chunk must be 64-aligned and fit the context")
        if type(self.minimum_pages) is not int or self.minimum_pages <= 0:
            raise ValueError("minimum page capacity must be a positive integer")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")
        if self.mtp_only and (
            not self.drafting
            or max(self.speculative_widths, default=1) <= 1
            or self.speculative_fixed_width == 1
        ):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.drafting and (not self.speculative_widths or not set(self.speculative_widths) <= set(range(1, 10))):
            raise ValueError("Ergo verification widths must be in [1, 9]")
        _ = self.speculative_round_shapes


@with_autotune_effort
@torch.no_grad()
def prepare_rank(snapshot, config: PreparationConfig, *, rank=0, group=None, progress=None, core_storage=None):
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, 1 if config.devices is None else len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("Ergo tensor-parallel preparation requires an established control group")
    device_id = config.device if config.devices is None else config.devices[rank]
    device = torch.device("cuda", device_id)
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        from .exlr8_loader import is_exl3_mcg_snapshot

        if is_exl3_mcg_snapshot(snapshot):
            import hashlib as _hashlib
            import json as _json
            import struct as _struct
            from types import SimpleNamespace as _SimpleNamespace

            _wm = _json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
            headers = []
            for _sname in sorted(set(_wm.values())):
                with open(snapshot / _sname, "rb") as _sf:
                    _hlen = _struct.unpack("<Q", _sf.read(8))[0]
                    headers.append(_hashlib.sha256(_sf.read(_hlen)).hexdigest())
            manifest = _SimpleNamespace(snapshot=snapshot)
        else:
            manifest = inspect_indexed_checkpoint(snapshot)
            headers = [s.header_sha256 for s in manifest.shards]
    draft_snapshot = Path(config.draft_checkpoint).resolve() if config.drafting else None
    weights = ModelWeights.load(
        manifest,
        device,
        shard=shard,
        progress=progress,
        core_storage=core_storage,
        draft_snapshot=draft_snapshot,
    )
    del manifest
    unbacked_elastic: list[tuple[object, int]] = []
    if core_storage is not None and getattr(core_storage, "elastic_regions", None):
        want_release = os.environ.get("FLARE_ERGO_RELEASE_VRAM_CACHE_DURING_TUNE", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        if want_release:
            import ctypes as _C

            torch.cuda.synchronize(device)
            for region in core_storage.elastic_regions:
                saved_nbytes = int(region.nbytes)
                if saved_nbytes <= 0 or region.closed:
                    continue
                while region.mappings:
                    addr, sz = region.mappings.pop()
                    region.cuda.call("cuMemUnmap", _C.c_uint64(addr), _C.c_size_t(sz))
                    region.nbytes -= sz
                unbacked_elastic.append((region, saved_nbytes))

    release_unused()
    torch.cuda.empty_cache()

    effective_context = min(config.context, weights.config.text["max_position_embeddings"])
    effective_context = (effective_context // PAGE_TOKENS) * PAGE_TOKENS
    if config.prefill_chunk_size > effective_context:
        raise ValueError("Ergo prefill chunk size exceeds the checkpoint's max_position_embeddings")

    layout = continuation_layout(weights.config, shard)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if core_storage is None:
        snapshots = min(snapshots, 256)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold at least one complete Ergo continuation")

    slots = request_capacity(config.max_active)
    blocks = effective_context // PAGE_TOKENS
    tokens = max(config.prefill_chunk_size, config.decode_tokens)
    state_rows = slots + snapshots
    prep_pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
    pages = max(prep_pages, config.minimum_pages)
    initial_pages = prep_pages if core_storage is not None else pages
    bytes_per_page = page_bytes(weights.config, shard)
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)

    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.allocate(
            weights.config,
            shard,
            state_rows + 1,
            initial_pages,
            device,
            storage=core_storage,
            maximum_pages=max(pages, total_memory // bytes_per_page),
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else None,
        )
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion_width = max((w for _, w, _ in config.speculative_round_shapes), default=1)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + completion_width), device=device)

        coordinator = CollectivePreparation(group) if group is not None else None
        ipc = None if core_storage is None else core_storage.peer_storage
        collective = prefill_collective = vocabulary_collective = embedding_collective = None
        context_collective = draft_vocabulary_collective = None
        sock_rs_collective = None
        sock_oneshot_collective = None
        sock_groups = ()
        dma_route_threshold = 0
        dma_max_bytes = 0
        routed_width = weights.config.top_k * weights.config.hidden
        local_vocab = weights.config.vocabulary_partition(shard)[2]
        decode_reduce_tokens = max(slots, config.decode_tokens)
        compact_head_ag = os.getenv("FLARE_ERGO_COMPACT_HEAD_ALLGATHER", "1").strip().lower() not in (
            "0", "false", "no", "off"
        )
        vocabulary_rows = max(slots, config.decode_tokens if compact_head_ag else config.decode_samples)
        draft_block = weights.config.draft.block_size if config.drafting else 0

        if coordinator is not None and coordinator.spans_hosts:
            vocab_elem_bytes = 2 if is_bf16_logits_enabled() else 4
            gather_bytes = max(
                vocabulary_rows * local_vocab * vocab_elem_bytes,
                min(tokens, 128) * (weights.config.hidden // shard.world_size) * 4,
                slots * draft_block * local_vocab * 2 if config.drafting else 0,
            )
            collective = prefill_collective = vocabulary_collective = embedding_collective = create_roce_runtime(
                group,
                device,
                max_tokens=decode_reduce_tokens,
                pipe_tokens=tokens,
                hidden_size=routed_width,
                gather_bytes=gather_bytes,
                ring=config.roce_ring,
                ring_open=config.roce_chain,
                core_storage=core_storage,
            )
            if config.drafting:
                context_collective = draft_vocabulary_collective = collective
        elif group is not None:
            dma_route_threshold = dma_route_min_tokens()
            if dma_route_threshold > 0:
                # Split small decode/verify payloads (Hier-4+4 OneShot, <=2-4 MiB -> 64-128 MiB/GPU
                # IPC slab) from large prefill & T>=dma_route_threshold route_reduce (DmaAllReduce
                # CE-DMA ring). Recovers ~730-835 MiB/GPU VRAM and speeds up prefill route_reduce 5-10x.
                small_candidates = [
                    cap
                    for cap in (
                        *batch_capacities(config.max_active),
                        *(packed for _, _, packed in config.speculative_round_shapes),
                    )
                    if cap < dma_route_threshold
                ]
                small_route_tokens = (
                    max(small_candidates)
                    if small_candidates
                    else (
                        min(decode_reduce_tokens, dma_route_threshold - 1)
                        if dma_route_threshold > 1
                        else 0
                    )
                )
                # Size OneShot for decode/verify wo/shared_reduce (+ prefill64).
                # In EP8 mode there is no route_reduce; packed [2*T, hidden] moe_shared_reduce
                # needs only 2*decode_reduce_tokens (saves ~350 MiB/GPU IPC VRAM!).
                if weights.is_ep8 or weights.is_ep2tp4:
                    ep8_dma_prefill_min = int(os.getenv("FLARE_ERGO_EP8_DMA_PREFILL_MIN_TOKENS", "512") or "512")
                    oneshot_hidden_tokens = max(
                        2 * decode_reduce_tokens,
                        min(2 * tokens, max(128, 2 * (ep8_dma_prefill_min // 2))),
                    )
                else:
                    oneshot_hidden_tokens = max(
                        decode_reduce_tokens,
                        min(tokens, 64),
                        small_route_tokens * weights.config.top_k,
                    )
                collective = create_all_reduce_runtime(
                    group,
                    device,
                    max_tokens=oneshot_hidden_tokens,
                    hidden_size=weights.config.hidden,
                    ipc=ipc,
                )
                dma_max_bytes = _ergo_dma_max_bytes(
                    tokens=tokens,
                    hidden=weights.config.hidden,
                    routed_width=routed_width,
                )
                prefill_collective = create_dma_all_reduce_runtime(
                    group,
                    device,
                    max_tokens=dma_max_bytes // (weights.config.hidden * 2),
                    hidden_size=weights.config.hidden,
                    ipc=ipc,
                )
                register_dma_route_runtime(collective, prefill_collective)
            else:
                # FLARE_ERGO_DMA_ROUTE_MIN_TOKENS=0: stock single OneShot channel (A/B rollback).
                collective = prefill_collective = create_all_reduce_runtime(
                    group,
                    device,
                    max_tokens=max(decode_reduce_tokens, min(tokens, 128)),
                    hidden_size=routed_width,
                    ipc=ipc,
                )
            vocab_lanes = 1 if is_bf16_logits_enabled() else 2
            vocabulary_collective = create_all_gather_runtime(
                group, device, max_rows=vocabulary_rows, columns=vocab_lanes * local_vocab * shard.world_size, ipc=ipc
            )
            # PreparedChunkedAllGather transports FP32 embeddings as two BF16 lanes per float.
            embedding_collective = create_all_gather_runtime(
                group, device, max_rows=min(tokens, 128), columns=2 * weights.config.hidden, ipc=ipc
            )
            if config.drafting:
                context_collective = create_all_gather_runtime(
                    group, device, max_rows=min(tokens, 128), columns=weights.config.hidden, ipc=ipc
                )
                draft_vocabulary_collective = create_all_gather_runtime(
                    group,
                    device,
                    max_rows=max(1, config.max_draft_logit_rows),
                    columns=local_vocab * shard.world_size,
                    ipc=ipc,
                )
            if weights.is_ep2tp4:
                import torch.distributed as dist
                from .tfq5_weights import ep2tp4_topology

                _ep_size, sock_world, sock_id, _sock_rank = ep2tp4_topology(rank, shard.world_size)
                if sock_world > 1:
                    sock_groups = tuple(
                        dist.new_group(
                            ranks=list(range(start, start + sock_world)),
                            backend=dist.get_backend(group),
                        )
                        for start in range(0, shard.world_size, sock_world)
                    )
                    for start, subgroup in zip(range(0, shard.world_size, sock_world), sock_groups, strict=True):
                        coordinator.register_group(tuple(range(start, start + sock_world)), subgroup)
                    sock_group = sock_groups[sock_id]
                    sock_ipc = None if ipc is None else ipc.for_group(sock_group)
                    sock_rs_max_mb = int(os.getenv("FLARE_ERGO_SOCK_RS_MAX_MB", "64") or "64")
                    row_bytes = weights.config.hidden * 2
                    sock_rs_max_rows = max(
                        sock_world,
                        ((sock_rs_max_mb << 20) // row_bytes) // sock_world * sock_world,
                    )
                    raw_fp8 = os.getenv("FLARE_ERGO_SOCK_RS_FP8", "i6_ring").strip()
                    sock_rs_fp8 = None if raw_fp8.lower() in ("0", "off", "none", "false") else (raw_fp8 or "i6_ring")
                    sock_rs_collective = create_dma_reduce_scatter_runtime(
                        sock_group,
                        device,
                        max_rows=sock_rs_max_rows,
                        hidden_size=weights.config.hidden,
                        ipc=sock_ipc,
                        fp8=sock_rs_fp8,
                        ring_order=tuple(range(sock_world)),
                    )
                    sock_os_rows = int(os.getenv("FLARE_ERGO_SOCK_ONESHOT_MAX_ROWS", "48") or "48")
                    if sock_os_rows > 0:
                        sock_os_rows = ((sock_os_rows + sock_world - 1) // sock_world) * sock_world
                        sock_oneshot_collective = create_all_reduce_runtime(
                            sock_group,
                            device,
                            max_tokens=sock_os_rows,
                            hidden_size=weights.config.hidden,
                            ipc=sock_ipc,
                        )

        identity_payload = dict(
            config=weights.config.text,
            headers=headers,
            kv_dtype="float8_e4m3fn",
            kv_packed=True,
            world_size=shard.world_size,
            contract="ergo.text.v2" if weights.elastic_min_slots is None else "ergo.text.v3",
        )
        if weights.elastic_min_slots is not None:
            identity_payload["elastic_min_slots"] = weights.elastic_min_slots
        if config.drafting:
            identity_payload["draft"] = weights.config.draft.text
        if weights.config.expert_quantization == "tfq5":
            identity_payload["expert_quantization"] = "tfq5"
            identity_payload["tfq5_vram_slots"] = weights.tfq5_vram_slots
            if weights.is_ep8:
                from .ergo_tfq5_ep8_sm89 import resolve_ep8_prefill_mode

                identity_payload["ep8"] = True
                identity_payload["ep8_slots"] = list(weights.ep8_slot_summary or ())
                identity_payload["ep8_prefill_mode"] = resolve_ep8_prefill_mode()
                identity_payload["mxfp8_dense"] = not isinstance(weights.layers[0].attention.wqkv, torch.Tensor)
                identity_payload["ep8_dma_prefill_min"] = int(
                    os.getenv("FLARE_ERGO_EP8_DMA_PREFILL_MIN_TOKENS", "512") or "512"
                )
                identity_payload["ep8_prefill_half_a"] = os.getenv("FLARE_ERGO_EP8_PREFILL_HALF_A", "")
                identity_payload["dma_fp8"] = os.getenv("B12X_PCIE_DMA_FP8", "")
                identity_payload["dma_max_mb"] = os.getenv("FLARE_ERGO_DMA_MAX_MB", "")
                identity_payload["ep8_2mb_min"] = os.getenv("FLARE_ERGO_EP8_2MB_MIN_TOKENS", "10240")
                identity_payload["skip_l63_nonterm"] = os.getenv("FLARE_ERGO_SKIP_L63_NONTERM", "1")
                identity_payload["term_prefill_min"] = os.getenv("FLARE_ERGO_TERMINAL_PREFILL_MIN_TOKENS", "")
                identity_payload["ep8_parallax_lfu"] = os.getenv("FLARE_ERGO_EP8_PARALLAX_LFU", "0")
                identity_payload["ep8_d2d_install"] = os.getenv("FLARE_ERGO_EP8_D2D_INSTALL", "")
                identity_payload["ep8_k_spare"] = os.getenv("FLARE_ERGO_EP8_K_SPARE", "1")
                identity_payload["prefill_chunk_size"] = int(config.prefill_chunk_size)
            elif weights.is_ep2tp4:
                identity_payload["ep2tp4"] = True
                identity_payload["ep2tp4_slots"] = list(weights.ep2tp4_slot_summary or ())
                identity_payload["sock_rs_max_mb"] = os.getenv("FLARE_ERGO_SOCK_RS_MAX_MB", "64")
                identity_payload["sock_rs_fp8"] = os.getenv("FLARE_ERGO_SOCK_RS_FP8", "i6_ring")
                identity_payload["sock_oneshot_max_rows"] = os.getenv("FLARE_ERGO_SOCK_ONESHOT_MAX_ROWS", "48")
                identity_payload["ep2tp4_zs_prefetch"] = os.getenv("FLARE_ERGO_EP2TP4_ZS_PREFETCH", "1")
                identity_payload["ep2tp4_zs_budget"] = os.getenv("FLARE_ERGO_EP2TP4_ZS_BUDGET", "auto")
                identity_payload["ep2tp4_zs_tau"] = os.getenv("FLARE_ERGO_EP2TP4_ZS_TAU", "0.02")
                identity_payload["ep2tp4_zs_copy_ctas"] = os.getenv("FLARE_ERGO_EP2TP4_ZS_COPY_CTAS", "4")
                identity_payload["ep2tp4_zs_global_only"] = os.getenv("FLARE_ERGO_EP2TP4_ZS_GLOBAL_ONLY", "1")
                identity_payload["ergo_fused_router"] = os.getenv("FLARE_ERGO_FUSED_ROUTER", "1")
                identity_payload["ergo_fused_router_max_tokens"] = os.getenv("FLARE_ERGO_FUSED_ROUTER_MAX_TOKENS", "16")
                identity_payload["ergo_fused_router_split_k"] = os.getenv("FLARE_ERGO_FUSED_ROUTER_SPLIT_K", "4")
                identity_payload["ep2tp4_2mb_min"] = os.getenv("FLARE_ERGO_EP2TP4_2MB_MIN_TOKENS", "8192")
                identity_payload["ep2tp4_prefill_bm"] = os.getenv("FLARE_ERGO_EP2TP4_PREFILL_BM", "320")
                identity_payload["ep2tp4_d2d_install"] = os.getenv("FLARE_ERGO_EP2TP4_D2D_INSTALL", "1")
                identity_payload["ep2tp4_admit_threshold"] = os.getenv("FLARE_ERGO_EP2TP4_ADMIT_THRESHOLD", "")
                identity_payload["ep2tp4_route_mult"] = os.getenv("FLARE_ERGO_EP2TP4_PREFILL_ROUTE_MULT", "5.0")
                identity_payload["dma_fp8"] = os.getenv("B12X_PCIE_DMA_FP8", "")
                identity_payload["oneshot_hier4x2_quant"] = os.getenv("B12X_ONESHOT_HIER4X2_QUANT", "")
                identity_payload["dma_max_mb"] = os.getenv("FLARE_ERGO_DMA_MAX_MB", "")
                identity_payload["skip_l63_nonterm"] = os.getenv("FLARE_ERGO_SKIP_L63_NONTERM", "1")
                identity_payload["prefill_chunk_size"] = int(config.prefill_chunk_size)
        elif weights.config.expert_quantization == "exl3":
            exl3_layers = [
                (i, layer.feed_forward.experts)
                for i, layer in enumerate(weights.layers)
                if hasattr(layer.feed_forward, "experts")
                and getattr(layer.feed_forward.experts, "codebook", None) == "mcg"
            ]
            identity_payload["expert_quantization"] = "exl3_mcg"
            if exl3_layers:
                first_ex = exl3_layers[0][1]
                identity_payload["exl3_topology"] = first_ex.topology_mode
                identity_payload["exl3_bits_up"] = int(first_ex.effective_bits_up)
                identity_payload["exl3_bits_dn"] = int(first_ex.effective_bits_dn)
                identity_payload["exl3_max_slots"] = int(first_ex.max_slots)
                identity_payload["exl3_min_slots"] = weights.elastic_min_slots
            from .exlr8_loader import resolve_exl3_stage_slots

            identity_payload["exl3_stage_bytes"] = int(weights.ep8_stage_buf.nbytes) if weights.ep8_stage_buf is not None else 0
            identity_payload["exl3_dynamic_stage_slots"] = resolve_exl3_stage_slots(
                num_local_experts=int(first_ex.num_local_experts) if exl3_layers else 32,
                max_slots=int(first_ex.max_slots) if exl3_layers else 30,
                min_slots=int(weights.elastic_min_slots or 12),
            )
            identity_payload["exlr8_prefill_acc"] = os.getenv("FLARE_ERGO_EXLR8_PREFILL_ACC", "f32acc")
            identity_payload["exlr8_decode_mode"] = os.getenv("FLARE_ERGO_EXLR8_DECODE_MODE", "auto")
            identity_payload["ep8_parallax_lfu"] = os.getenv("FLARE_ERGO_EP8_PARALLAX_LFU", "1")
            identity_payload["ep8_d2d_install"] = os.getenv("FLARE_ERGO_EP8_D2D_INSTALL", "1")
            identity_payload["ep8_k_spare"] = os.getenv("FLARE_ERGO_EP8_K_SPARE", "0")
            identity_payload["spec_catalog_v3"] = os.getenv("FLARE_ERGO_SPEC_CATALOG_V3", "1")
            identity_payload["host_markov_embedding"] = os.getenv("FLARE_ERGO_HOST_MARKOV_EMBEDDING", "1")
            identity_payload["exlr8_2mb_min"] = os.getenv("FLARE_ERGO_EXLR8_2MB_MIN_TOKENS", "4096")
            identity_payload["clamp_packed_width"] = os.getenv("FLARE_ERGO_CLAMP_PACKED_WIDTH", "1")
            identity_payload["compact_head_allgather"] = os.getenv("FLARE_ERGO_COMPACT_HEAD_ALLGATHER", "1")
            identity_payload["row_fp8_dense"] = not isinstance(weights.layers[0].attention.wqkv, torch.Tensor)
            identity_payload["dma_fp8"] = os.getenv("B12X_PCIE_DMA_FP8", "")
            identity_payload["oneshot_hier4x2_quant"] = os.getenv("B12X_ONESHOT_HIER4X2_QUANT", "")
            identity_payload["ergo_fused_router"] = os.getenv("FLARE_ERGO_FUSED_ROUTER", "1")
            identity_payload["ergo_fused_router_max_tokens"] = os.getenv("FLARE_ERGO_FUSED_ROUTER_MAX_TOKENS", "16")
            identity_payload["ergo_fused_router_split_k"] = os.getenv("FLARE_ERGO_FUSED_ROUTER_SPLIT_K", "4")
            identity_payload["skip_l63_nonterm"] = os.getenv("FLARE_ERGO_SKIP_L63_NONTERM", "1")
            identity_payload["prefill_chunk_size"] = int(config.prefill_chunk_size)
            if getattr(weights, "cpu_mailbox", None) is not None:
                identity_payload["exl3_cpu_moe_hybrid"] = True
            if getattr(weights, "pin_file_sha256", None):
                identity_payload["exl3_pin_file_sha256"] = str(weights.pin_file_sha256)
        elif weights.config.expert_quantization == "exlr8":
            exlr8_layers = [
                (i, layer.feed_forward.experts)
                for i, layer in enumerate(weights.layers)
                if hasattr(layer.feed_forward, "experts")
                and getattr(layer.feed_forward.experts, "topology_mode", None) is not None
            ]
            identity_payload["expert_quantization"] = "exlr8"
            if exlr8_layers:
                first_ex = exlr8_layers[0][1]
                identity_payload["exlr8_topology"] = first_ex.topology_mode
                identity_payload["exlr8_all_resident"] = weights.is_all_resident
                identity_payload["exlr8_layer_bits"] = [
                    [idx, int(ex.bits)] for idx, ex in exlr8_layers
                ]
            identity_payload["exlr8_shared_mode"] = os.getenv("FLARE_ERGO_EXLR8_SHARED_MODE", "row_fp8")
            identity_payload["exlr8_native_shared"] = os.getenv("FLARE_ERGO_EXLR8_NATIVE_SHARED", "1")
            identity_payload["exlr8_overlap_sh_ar_min"] = os.getenv("FLARE_ERGO_EXLR8_OVERLAP_SH_AR_MIN_TOKENS", "16")
            identity_payload["exlr8_prefill_acc"] = os.getenv("FLARE_ERGO_EXLR8_PREFILL_ACC", "f32acc")
            identity_payload["exlr8_decode_mode"] = os.getenv("FLARE_ERGO_EXLR8_DECODE_MODE", "auto")
            identity_payload["spec_catalog_v3"] = os.getenv("FLARE_ERGO_SPEC_CATALOG_V3", "1")
            identity_payload["host_markov_embedding"] = os.getenv("FLARE_ERGO_HOST_MARKOV_EMBEDDING", "1")
            identity_payload["exlr8_2mb_min"] = os.getenv("FLARE_ERGO_EXLR8_2MB_MIN_TOKENS", "4096")
            identity_payload["row_fp8_router"] = os.getenv("FLARE_ERGO_ROW_FP8_ROUTER", "0")
            identity_payload["clamp_packed_width"] = os.getenv("FLARE_ERGO_CLAMP_PACKED_WIDTH", "1")
            identity_payload["compact_head_allgather"] = os.getenv("FLARE_ERGO_COMPACT_HEAD_ALLGATHER", "1")
            identity_payload["exlr8_shared_bf16_from"] = os.getenv("FLARE_ERGO_EXLR8_SHARED_BF16_FROM", "")
            identity_payload["row_fp8_dense"] = not isinstance(weights.layers[0].attention.wqkv, torch.Tensor)
            identity_payload["dma_fp8"] = os.getenv("B12X_PCIE_DMA_FP8", "")
            identity_payload["oneshot_hier4x2_quant"] = os.getenv("B12X_ONESHOT_HIER4X2_QUANT", "")
            identity_payload["ergo_fused_router"] = os.getenv("FLARE_ERGO_FUSED_ROUTER", "1")
            identity_payload["ergo_fused_router_max_tokens"] = os.getenv("FLARE_ERGO_FUSED_ROUTER_MAX_TOKENS", "16")
            identity_payload["ergo_fused_router_split_k"] = os.getenv("FLARE_ERGO_FUSED_ROUTER_SPLIT_K", "4")
            identity_payload["prefill_chunk_size"] = int(config.prefill_chunk_size)
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="ergo",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        register_benchmark_state(
            session,
            pool.reserved_backing,
            storage=pool.reserved_backing,
            restore=pool.clear_for_preparation,
        )
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)

        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )

    scoring = PromptScoring.allocate(
        config,
        device,
        buffers,
        frame=frame,
        group=group,
        ipc=ipc,
        runtime=collective,
        coordinator=coordinator,
    )
    # Keep disposable declaration storage separate from persistent serving buffers
    # so transient pool segments return cleanly to CUDA before tuning and capture.
    transient = contextlib.ExitStack()
    if core_storage is not None:
        transient.enter_context(core_storage.transient())
    forwards, signatures = {}, {}
    prefills = prefill_capacities(config.prefill_chunk_size)
    batches = batch_capacities(config.max_active)
    examples = {}
    speculation = None
    decode_storage = None
    raw_chunk_w = os.getenv("FLARE_ERGO_TARGET_CHUNK_WIDTH", "").strip()
    target_chunk_width = int(raw_chunk_w) if raw_chunk_w and int(raw_chunk_w) > 0 else None
    if config.drafting:
        from .dspark import SpeculativePreparation

        decode_storage = Scratch.allocate(
            weights.config, shard, config.decode_tokens, config.decode_samples, device, examples=examples
        )
        spec_collectives = dict(
            runtime=collective,
            route_runtime=collective,
            embedding_runtime=embedding_collective,
            vocabulary_runtime=vocabulary_collective,
            coordinator=coordinator,
            examples=examples,
            overlap=config.stream_overlap,
            sock_rs_runtime=sock_rs_collective,
            sock_oneshot_runtime=sock_oneshot_collective,
        )
        speculation = SpeculativePreparation(
            weights,
            pool,
            requests,
            inputs,
            decode_storage,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            workspace=arena,
            collectives=spec_collectives,
            draft_tokens=config.draft_tokens,
            context_runtime=context_collective,
            draft_vocabulary_runtime=draft_vocabulary_collective,
            page_tokens=PAGE_TOKENS,
            examples=examples,
            max_draft_logit_rows=config.max_draft_logit_rows,
            target_distribution_chunk_width=target_chunk_width,
        )

    modes = serving_modes(config.drafting, config.mtp_only)
    with phase(progress, "Construct graph catalog"):
        def add(name, forward, kind, rows, cap_tokens, fields, *, enabled=None, packed=0):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                rows,
                cap_tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed,
            )

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        terminal_capacities = set(
            terminal_prefill_capacities(prefills, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"))
        )
        raw_term_min = os.getenv("FLARE_ERGO_TERMINAL_PREFILL_MIN_TOKENS", "").strip()
        if raw_term_min:
            term_min = int(raw_term_min)
            terminal_capacities = {c for c in terminal_capacities if c >= term_min}
        for enabled in modes:
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if config.drafting and not enabled else ""
            for kind, mode, sizes in prefill_modes(prefills, () if enabled else reversed(batches), scoring):
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    for graph_kind, sample in prefill_variants(kind, capacity, terminal_capacities):
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        m = Metadata.allocate(capacity, rows, blocks, device)
                        scratch = Scratch.allocate(weights.config, shard, capacity, rows, device, examples=examples)
                        decoder = PreparedDecoder(
                            mode_weights,
                            scratch,
                            m,
                            pool,
                            mode=mode,
                            runtime=(
                                prefill_collective
                                if (
                                    mode == "prefill"
                                    and (
                                        prefill_collective is collective
                                        or capacity >= (
                                            int(os.getenv("FLARE_ERGO_EP8_DMA_PREFILL_MIN_TOKENS", "512") or "512")
                                            if (weights.is_ep8 or weights.is_ep2tp4)
                                            else 128
                                        )
                                    )
                                )
                                else collective
                            ),
                            route_runtime=(
                                prefill_collective
                                if (
                                    prefill_collective is not collective
                                    and (mode == "prefill" or capacity >= dma_route_threshold)
                                )
                                else (prefill_collective if mode == "prefill" else collective)
                            ),
                            embedding_runtime=embedding_collective,
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator,
                            session=session,
                            name=name,
                            workspace=arena,
                            examples=examples,
                            overlap=config.stream_overlap,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            sample=sample,
                            sock_rs_runtime=sock_rs_collective,
                            sock_oneshot_runtime=sock_oneshot_collective,
                        )
                        batch = PreparedBatch(inputs, requests, m, mode=mode, shard=shard, pool=pool)
                        forward = PreparedGeneration(
                            decoder,
                            batch,
                            completion,
                            frame,
                            sequence,
                            runtime=collective,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".generation",
                            workspace=arena,
                            context_factory=speculation.forwards.context if enabled else None,
                            sample=sample,
                            absorb_context=enabled,
                        )
                        add(
                            name,
                            forward,
                            graph_kind,
                            rows,
                            capacity if mode == "prefill" else 1,
                            forward_inputs,
                            enabled=enabled,
                        )

        if speculation is not None:
            from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

            for batch_cap, width, packed in sorted(
                config.speculative_round_shapes, key=lambda x: (x[2], x[0]), reverse=True
            ):
                name = f"speculative{batch_cap}x{width}-tokens{packed}"
                forward = PreparedParallelDraftRound(
                    speculation, batch_cap, width, name, target_token_capacity=packed
                )
                forward.prepare()
                add(name, forward, "speculative", batch_cap, width, forward_inputs, enabled=True, packed=packed)

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if config.drafting and not enabled else ""
            for capacity in reversed(batches):
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(
                    mode_weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=capacity,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    logits_dtype=torch.bfloat16 if is_bf16_logits_enabled() else torch.float32,
                    workspace=arena,
                )
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(
                        mode,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=collective,
                        coordinator=coordinator,
                        session=session,
                        name=name,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=enabled,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(
                        name,
                        forward,
                        mode,
                        capacity,
                        1,
                        (*fields, "page_tables", *commands.buffers()),
                        enabled=enabled,
                    )

    vram_cache_pool = weights.vram_cache_pool
    vram_cache_materialized = True

    def _materialize_vram_cache_pool():
        nonlocal vram_cache_materialized
        if vram_cache_pool is not None and not vram_cache_materialized:
            vram_cache_pool.materialize()
            vram_cache_materialized = True
        while unbacked_elastic:
            region, saved_nbytes = unbacked_elastic.pop(0)
            region.grow(saved_nbytes)

    def materialize():
        _materialize_vram_cache_pool()
        pool.clear_for_preparation()

    if speculation is not None:
        speculation.release_examples()
    transient.close()
    if vram_cache_pool is not None:
        vram_cache_pool.release_backing()
        vram_cache_materialized = False
    release_unused()
    gc.collect()
    torch.cuda.empty_cache()
    if progress is not None and rank == 0:
        ex_mib = sum(t.nbytes for t in examples.values()) >> 20
        progress(
            f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB torch_alloc, "
            f"{torch.cuda.memory_reserved(device) >> 20} MiB torch_reserved, "
            f"{ex_mib} MiB examples, "
            f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free"
        )
    try:
        tune_transient = core_storage.transient() if core_storage is not None else contextlib.nullcontext()
        with phase(progress, "Prepare and tune kernels") as stage, tune_transient:
            tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)
        torch.cuda.synchronize(device)
        decode_storage = scratch = m = None
        examples.clear()
        arena.release_preparation()
        release_unused()
        gc.collect()
        torch.cuda.empty_cache()

        stream = torch.cuda.Stream(device=device)
        graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

        graphs, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=collective,
            coordinator=coordinator,
            compile_decoder=config.compile_decoder,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=materialize,
            warmup_storage=core_storage,
            compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative"),
        )
    finally:
        _materialize_vram_cache_pool()
    session.freeze()
    pool.clear_for_preparation()
    weights.reset_expert_caches_for_export()
    torch.cuda.synchronize(device)
    release_unused()

    assets = runtime_assets(snapshot)
    frontend = prepare_frontend(snapshot, eos_token_ids=weights.config.text["eos_token_id"])
    elastic_expert_cache = None
    if weights.elastic_min_slots is not None:
        register_elastic_expert_buffers(buffers, weights)
        elastic_expert_cache = elastic_expert_cache_contract(weights)
    server_config = dict(
        identity=identity,
        model_id=snapshot.name,
        max_sequence_tokens=effective_context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=frontend,
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=prepare_contract(
            signatures,
            buffers,
            pool,
            vocabulary=vocabulary,
            drafting=config.drafting,
            elastic_expert_cache=elastic_expert_cache,
        ),
    )
    if config.drafting:
        server_config.update(
            speculative_widths=tuple(sorted({w for _, w, _ in config.speculative_round_shapes})),
            speculative_token_capacity=config.speculative_token_capacity,
            speculative_fixed_width=config.speculative_fixed_width,
        )
    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=rank,
        world_size=shard.world_size,
        device=device_id,
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=weights.mapped_host_bytes,
        offloaded_bytes=0,
        continuation_bytes=pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages,
        page_bytes=bytes_per_page,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * bytes_per_page,
        kv_dtype="float8_e4m3fn",
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=arena.nbytes,
        graphs=len(graphs),
        prefill_capacities=prefills,
        free_device_bytes=free,
        total_device_bytes=total,
        headroom_bytes=config.headroom_bytes,
        dma_route_min_tokens=dma_route_threshold,
        dma_max_bytes=dma_max_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
    )
    if scoring is not None:
        memory.update(scoring.memory_report())

    channels = tuple(
        dict.fromkeys(
            c
            for c in (
                collective,
                prefill_collective,
                vocabulary_collective,
                embedding_collective,
                context_collective,
                draft_vocabulary_collective,
                sock_rs_collective,
                sock_oneshot_collective,
            )
            if c is not None
        )
    )
    disposable = [arena.tensor]
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)

    weight_components = ("embedding", "norm", "head")
    if weights.draft is not None:
        weight_components = (*weight_components, "draft")

    return PreparedModel(
        rebuild_weights=declare_weights(weights, components=weight_components),
        device=device_id,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        export_zero_ranges=(
            *(() if scoring is None else scoring.zero_ranges()),
            *storage_ranges(disposable),
            *completion.zero_ranges(),
            *weights.expert_cache_zero_ranges(),
        ),
        resources=(
            scoring,
            weights,
            weights.host_weights,
            weights.vram_cache_pool,
            pool,
            requests,
            inputs,
            admission,
            commands,
            arena,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
            coordinator,
            speculation,
            *sock_groups,
            *channels,
        ),
        close_resources=tuple(c for c in (*channels, scoring) if c is not None),
    )


def prepare(snapshot, config: PreparationConfig, *, progress=None, core_storage=None):
    return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
