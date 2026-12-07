# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Amazon-FMR/Ergo checkpoint declarations and Pure-TP preparation entry points."""

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from types import MappingProxyType

from ignition.preparation import checkpoint as _ignition_checkpoint
_ignition_checkpoint._DTYPE_BYTES.setdefault("F16", 2)
_ignition_checkpoint._DTYPE_BYTES.setdefault("I16", 2)

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults
from ignition.parameters import PromptLogprobsParameters, RecipeParameters, SpeculationParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import NativeDenseActivationsParameters, StreamOverlapParameters

DSPARK_WEIGHT_BYTES = 6_476_228_114

# Amazon-FMR/Ergo's Hugging Face model card and AWS Bedrock model card publish no
# sampling parameters or ranges. Defaults follow Amazon-FMR/Ergo
# generation_config.json (revision 5700ec7df58ec686f71aff5705e640c03aa530f9) and
# the SGLang Ergo cookbook (https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo);
# unspecified filters are disabled and penalties are neutral.
SAMPLING_DEFAULTS = SamplingDefaults(temperature=1.0, top_p=0.99, top_k=-1)


def _exl3_mcg_env_slots(num_local_experts: int, *, clamp: bool = False) -> tuple[int, int]:
    """Pure-Python (torch-free) slot resolver mirroring exlr8_loader.resolve_exl3_elastic_slots.

    When ``clamp=True`` (used during ``_inspect_exl3_mcg_replacement`` before ``world_size`` is
    known), out-of-range env values are clamped instead of raising so ``registry.resolve()``
    never crashes if ``FLARE_ERGO_EXL3_HOT_SLOTS`` is unset while ``MIN_SLOTS`` targets EP4.
    Strict validation still runs in ``ErgoParameters.adjust_weights_bytes()`` once ``world_size``
    is known.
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
    if clamp:
        max_slots = max(2, min(num_local_experts, max_slots))
    default_min = (
        min(max_slots - 1, 12)
        if num_local_experts <= 32
        else min(max_slots - 1, max(12, (num_local_experts * 3) // 8))
    )
    min_slots = int(raw_min) if raw_min else default_min
    if clamp:
        min_slots = max(1, min(max_slots - 1, min_slots))
    if not (0 < max_slots <= num_local_experts):
        raise ValueError(f"FLARE_ERGO_EXL3_HOT_SLOTS={max_slots} must be in (0, {num_local_experts}]")
    if not (0 < min_slots < max_slots):
        raise ValueError(f"FLARE_ERGO_EXL3_MIN_SLOTS={min_slots} must be in (0, {max_slots})")
    return max_slots, min_slots


def _is_exl3_mcg_checkpoint_metadata(checkpoint: Checkpoint) -> tuple[bool, dict | None]:
    """Detect Mia EXL3 mcg checkpoints without importing PyTorch."""
    repo = Path(checkpoint.repository)
    cfg_path = repo / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text())
            quant = cfg.get("quantization_config")
            if (
                isinstance(quant, dict)
                and quant.get("quant_method") == "exl3"
                and str(quant.get("codebook", "")).strip().lower() == "mcg"
            ):
                return True, cfg
        except (OSError, ValueError):
            pass
    if checkpoint.alias == "ergo-exl3-mia":
        return True, None
    return False, None


@dataclass(frozen=True)
class ErgoParameters(RecipeParameters):
    """Preparation parameters for Amazon-FMR/Ergo checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()

    def adjust_weights_bytes(self, weights_bytes: int, context) -> int:
        adjusted = super().adjust_weights_bytes(weights_bytes, context)
        world_size = int(context.world_size)
        is_exl3_mcg, cfg = _is_exl3_mcg_checkpoint_metadata(context.checkpoint)
        if not is_exl3_mcg or world_size <= 0:
            return adjusted
        num_layers = int(cfg["num_hidden_layers"]) if cfg else 64
        num_dense = int(cfg.get("num_dense_blocks", 1)) if cfg else 1
        num_moe = max(0, num_layers - num_dense)
        num_experts = int(cfg["num_experts"]) if cfg else 256
        if num_experts % world_size != 0:
            return adjusted
        hidden = int(cfg["hidden_size"]) if cfg else 8192
        inter = int(cfg["moe_intermediate_size"]) if cfg else 4096
        shared_inter = int(cfg["shared_intermediate_size"]) if cfg else 8192
        vocab = int(cfg["vocab_size"]) if cfg else 262144
        quant = (cfg.get("quantization_config") or {}) if cfg else {}
        bpp = quant.get("bits_per_projection") or {}
        bits_up = int(bpp.get("up_proj", 2))
        bits_dn = int(bpp.get("down_proj", 3))

        e_local = num_experts // world_size
        slot_bytes = ((inter * hidden * bits_up) // 8) + ((hidden * inter * bits_dn) // 8)
        _max_slots, min_slots = _exl3_mcg_env_slots(e_local)
        per_gpu_routed_floor = num_moe * min_slots * slot_bytes

        total_shared_fp8 = num_moe * 2 * hidden * shared_inter
        side_bytes = num_moe * (world_size * hidden * 2 + num_experts * (inter * 4 + hidden * 2 + hidden * 4))
        use_host_emb = os.environ.get("FLARE_ERGO_HOST_EMBEDDING", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        emb_fp32_bytes = vocab * hidden * 4
        dense_vram_bytes = 14_600_000_000 + (0 if use_host_emb else emb_fp32_bytes)
        draft_vram_bytes = (DSPARK_WEIGHT_BYTES // 2) if context.root.speculation is not None else 0
        expansion_bytes = int(context.checkpoint.expansion_bytes)
        non_routed_total = dense_vram_bytes + total_shared_fp8 + side_bytes + draft_vram_bytes + expansion_bytes
        subgroup_delta = adjusted - weights_bytes
        return per_gpu_routed_floor + (-(-non_routed_total // world_size)) + subgroup_delta


def prepare(
    snapshot,
    plan,
    *,
    compile_forwards,
    kernel_cache,
    progress,
    retain_graphs=False,
    core_storage=None,
    ranks=None,
):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare as prepare_model, prepare_rank
    from .dspark_config import DRAFT_DIRECTORY, DSPARK_REPOSITORY, DSPARK_REVISION

    draft_checkpoint = None
    if plan.speculation is not None:
        env_draft = os.environ.get("FLARE_ERGO_DRAFT_SNAPSHOT", "").strip()
        local_draft = Path(snapshot) / DRAFT_DIRECTORY
        sibling_draft = Path(snapshot).resolve().parent / "Ergo-dspark"
        if env_draft and Path(env_draft).is_dir():
            draft_checkpoint = str(Path(env_draft).resolve())
        elif local_draft.is_dir() and (
            (local_draft / "model.safetensors").is_file()
            or (local_draft / "model.safetensors.index.json").is_file()
        ):
            draft_checkpoint = str(local_draft)
        elif sibling_draft.is_dir() and (
            (sibling_draft / "model.safetensors").is_file()
            or (sibling_draft / "model.safetensors.index.json").is_file()
        ):
            draft_checkpoint = str(sibling_draft)
        else:
            from huggingface_hub import snapshot_download

            draft_checkpoint = snapshot_download(
                DSPARK_REPOSITORY,
                revision=DSPARK_REVISION,
                cache_dir=plan.hub_cache,
                allow_patterns=("config.json", "model.safetensors"),
            )

    config = PreparationConfig(
        **common_preparation_kwargs(
            plan,
            compile_forwards=compile_forwards,
            kernel_cache=kernel_cache,
            retain_graphs=retain_graphs,
        ),
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        draft_checkpoint=draft_checkpoint,
    )
    if plan.world_size == 1:
        return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)
    return prepare_group(
        snapshot,
        config,
        prepare_rank,
        progress=progress,
        core_storage=core_storage,
        ranks=ranks,
        checkpoint=plan.checkpoint,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


# FP8 E4M3 hybrid KV rank costs:
# - 48 sliding layers (512 tokens, local KV heads, head_dim=128, K+V FP8)
# - 16 global layers (128-token pages, local KV heads, head_dim=128, K+V FP8)
#   plus one partial page per slot, 16 KiB last_hidden, and 8 B consumed_tokens, page-aligned.
_ERGO_PLAIN_RANKS = MappingProxyType({
    4: RankCosts(13_664_256, 1_048_576, 3 << 30),
    8: RankCosts(6_848_512, 524_288, 3 << 30),
    16: RankCosts(6_848_512, 524_288, 3 << 30),
})

# With Amazon-FMR/Ergo-dspark: adds 5 BF16 paged layers (128 tokens, local KV heads, head_dim=128, K+V BF16)
# to each physical KV page and its partial-page slot in continuation rows (+655,360 B at TP4, +327,680 B at TP8/16).
_ERGO_DSPARK_RANKS = MappingProxyType({
    4: RankCosts(14_319_616, 1_703_936, 3 << 30),
    8: RankCosts(7_176_192, 851_968, 3 << 30),
    16: RankCosts(7_176_192, 851_968, 3 << 30),
})




def _inspect_exlr8_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint:
    from .exlr8_loader import (
        parse_exlr8_manifest,
        resolve_exlr8_elastic_min_slots,
        resolve_exlr8_topology,
    )

    manifest = parse_exlr8_manifest(metadata)
    mode, ep_size, _tp_size = resolve_exlr8_topology(8, manifest.num_experts)
    total_routed = manifest.total_routed_bytes
    total_shared_fp8 = len(manifest.layers) * 2 * manifest.hidden_size * manifest.shared_intermediate_size
    side_bytes = manifest.per_gpu_side_bytes(world_size=8, ep_size=ep_size) * 8

    use_host_emb = os.environ.get("FLARE_ERGO_HOST_EMBEDDING", "1").strip().lower() not in ("0", "false", "no", "off")
    emb_bf16_bytes = 262_144 * manifest.hidden_size * 4
    dense_vram_bytes = 14_600_000_000 + (0 if use_host_emb else emb_bf16_bytes)
    mapped_host_bytes = emb_bf16_bytes if use_host_emb else 0

    vram_routed_bytes = total_routed
    if manifest.uniform_routed_bits is not None:
        e_local = manifest.num_experts // ep_size
        slot_up = (manifest.per_gpu_routed_bytes(8) // len(manifest.layers)) // (2 * e_local)
        el_min = resolve_exlr8_elastic_min_slots(
            num_local_experts=e_local,
            up_slot_bytes=slot_up,
            down_slot_bytes=slot_up,
            topology_mode=mode,
        )
        if el_min is not None:
            vram_routed_bytes = (total_routed * el_min) // e_local
            mapped_host_bytes += total_routed

    draft_vram_bytes = DSPARK_WEIGHT_BYTES // 2
    return replace(
        replacement,
        stored_bytes=dense_vram_bytes + total_routed + total_shared_fp8 + side_bytes,
        device_bytes=dense_vram_bytes + vram_routed_bytes + total_shared_fp8 + side_bytes + draft_vram_bytes,
        mapped_host_bytes=mapped_host_bytes,
        expansion_bytes=4 << 30,
        draft_bytes=draft_vram_bytes,
        scale_compressed_device_bytes={},
    )


def _inspect_exl3_mcg_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint:
    cfg = json.loads((metadata / "config.json").read_text())
    num_layers = int(cfg["num_hidden_layers"])
    num_dense = int(cfg.get("num_dense_blocks", 1))
    num_moe = max(0, num_layers - num_dense)
    num_experts = int(cfg["num_experts"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["moe_intermediate_size"])
    shared_inter = int(cfg["shared_intermediate_size"])
    quant = cfg.get("quantization_config") or {}
    bpp = quant.get("bits_per_projection") or {}
    bits_up = int(bpp.get("up_proj", 2))
    bits_dn = int(bpp.get("down_proj", 3))

    # world_size is not yet known during registry.resolve(); infer EP4 vs EP8 if HOT_SLOTS > num_experts // 8.
    # Exact per-GPU sizing for the selected world_size is finalized in ErgoParameters.adjust_weights_bytes().
    raw_hot = (
        os.environ.get("FLARE_ERGO_EXL3_HOT_SLOTS", "").strip()
        or os.environ.get("FLARE_ERGO_EP8_MAX_SLOTS", "").strip()
    )
    inferred_ep = 4 if (raw_hot and int(raw_hot) > num_experts // 8 and num_experts % 4 == 0) else 8
    e_local = num_experts // inferred_ep
    up_slot_bytes = (inter * hidden * bits_up) // 8
    down_slot_bytes = (hidden * inter * bits_dn) // 8
    slot_bytes = up_slot_bytes + down_slot_bytes
    _max_slots, min_slots = _exl3_mcg_env_slots(e_local, clamp=True)

    total_routed = num_moe * num_experts * slot_bytes
    vram_routed_floor = num_moe * inferred_ep * min_slots * slot_bytes
    total_shared_fp8 = num_moe * 2 * hidden * shared_inter
    # Per-layer F16 side vectors (suh_in, svh_up, suh_dn, svh_dn) + F32 out_norm
    side_bytes = num_moe * (inferred_ep * hidden * 2 + num_experts * (inter * 4 + hidden * 2 + hidden * 4))

    use_host_emb = os.environ.get("FLARE_ERGO_HOST_EMBEDDING", "1").strip().lower() not in ("0", "false", "no", "off")
    emb_fp32_bytes = int(cfg["vocab_size"]) * hidden * 4
    dense_vram_bytes = 14_600_000_000 + (0 if use_host_emb else emb_fp32_bytes)
    mapped_host_bytes = total_routed + (emb_fp32_bytes if use_host_emb else 0)
    draft_vram_bytes = DSPARK_WEIGHT_BYTES // 2
    return replace(
        replacement,
        stored_bytes=dense_vram_bytes + total_routed + total_shared_fp8 + side_bytes,
        device_bytes=dense_vram_bytes + vram_routed_floor + total_shared_fp8 + side_bytes + draft_vram_bytes,
        mapped_host_bytes=mapped_host_bytes,
        expansion_bytes=4 << 30,
        draft_bytes=draft_vram_bytes,
        scale_compressed_device_bytes={},
    )


def _inspect_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    from .exlr8_loader import is_exl3_mcg_snapshot, is_exlr8_snapshot
    from .tfq5_weights import BLK_WORDS, is_tfq5_snapshot

    if is_exl3_mcg_snapshot(metadata):
        return _inspect_exl3_mcg_replacement(metadata, replacement)
    if is_exlr8_snapshot(metadata):
        return _inspect_exlr8_replacement(metadata, replacement)
    if not is_tfq5_snapshot(metadata):
        return None
    cfg = json.loads((metadata / "config.json").read_text())
    num_layers = int(cfg["num_hidden_layers"])
    num_dense = int(cfg.get("num_dense_blocks", 0))
    num_moe = max(0, num_layers - num_dense)
    num_experts = int(cfg["num_experts"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["moe_intermediate_size"])
    # Each expert across all ranks has up + down blocks of 128x128 at 3.0 bpw (BLK_WORDS * 4 bytes each).
    expert_bytes = 2 * (inter // 128) * (hidden // 128) * BLK_WORDS * 4
    total_moe_bytes = num_moe * num_experts * expert_bytes
    meta_bytes = num_moe * num_experts * (
        2 * (inter // 128) * (hidden // 128) * 2 + 2 * (hidden + inter) * 2
    )
    from .row_fp8_sm89 import is_row_fp8_dense_enabled
    from .tfq5_weights import (
        is_ep2tp4_enabled,
        is_ep8_enabled,
        is_mxfp8_dense_enabled,
        prefer_elastic_tfq5_min_slots,
        resolve_ep2tp4_slots,
    )

    if is_ep2tp4_enabled(8) and num_experts % 2 == 0:
        e_local = num_experts // 2
        r, d = resolve_ep2tp4_slots(num_local_experts=e_local, num_moe_layers=num_moe)
        elastic_floor = (
            prefer_elastic_tfq5_min_slots(num_experts=e_local, max_slots=r + d, is_ep2tp4=True)
            if r == 0 and (r + d) < e_local
            else None
        )
        # Per-GPU VRAM non-KV floor: elastic bands convert directly into KV pages under memory pressure.
        effective_slots = elastic_floor if elastic_floor is not None else (r + d)
        vram_moe_bytes = num_moe * effective_slots * 2 * expert_bytes
        mapped_host_bytes = num_moe * max(0, e_local - r) * 2 * expert_bytes
        meta_bytes = meta_bytes // 2
        nonmoe_bytes = (
            int(replacement.stored_bytes * 0.60)
            if (is_row_fp8_dense_enabled() or is_mxfp8_dense_enabled(8))
            else replacement.stored_bytes
        )
    elif is_ep8_enabled(8) and num_experts % 8 == 0:
        e_local = num_experts // 8
        env_r = os.environ.get("FLARE_ERGO_EP8_STATIC_HOT", "").strip()
        env_d = os.environ.get("FLARE_ERGO_EP8_DECODE_LRU", "").strip()
        if env_r or env_d:
            r = int(env_r) if env_r else e_local
            d = int(env_d) if env_d else (0 if r >= e_local else 2)
        elif num_moe <= 4:
            r, d = e_local, 0
        else:
            r, d = min(e_local, 20), 2
        slots = (r + d) * 8
        vram_moe_bytes = num_moe * slots * expert_bytes
        mapped_host_bytes = num_moe * max(0, e_local - r) * 8 * expert_bytes
        meta_bytes = meta_bytes // 8
        nonmoe_bytes = (
            int(replacement.stored_bytes * 0.60)
            if (is_row_fp8_dense_enabled() or is_mxfp8_dense_enabled(8))
            else replacement.stored_bytes
        )
    else:
        env_slots = os.environ.get("FLARE_ERGO_TFQ5_VRAM_SLOTS")
        if env_slots and env_slots.strip():
            slots = max(1, min(num_experts, int(env_slots.strip())))
        elif num_moe <= 4:
            slots = num_experts
        else:
            slots = min(num_experts, 160)
        vram_moe_bytes = num_moe * slots * expert_bytes
        mapped_host_bytes = total_moe_bytes if slots < num_experts else 0
        nonmoe_bytes = replacement.stored_bytes
    return replace(
        replacement,
        stored_bytes=nonmoe_bytes + total_moe_bytes + meta_bytes,
        device_bytes=nonmoe_bytes + vram_moe_bytes + meta_bytes + DSPARK_WEIGHT_BYTES,
        mapped_host_bytes=mapped_host_bytes,
        expansion_bytes=4 << 30,
        draft_bytes=DSPARK_WEIGHT_BYTES,
    )


RECIPE = Recipe(
    name="ergo",
    served_model_name="Amazon-Ergo",
    sampling_defaults=SAMPLING_DEFAULTS,
    prepare=prepare,
    usage=usage,
    checkpoints=(
        Checkpoint(
            alias="ergo",
            repository="Amazon-FMR/Ergo",
            revision="5700ec7df58ec686f71aff5705e640c03aa530f9",
            architecture="ErgoForCausalLM",
            stored_bytes=625_993_710_592,
            device_bytes=625_993_710_592 + DSPARK_WEIGHT_BYTES,
            expansion_bytes=4 << 30,
            draft_bytes=DSPARK_WEIGHT_BYTES,
        ),
        Checkpoint(
            alias="ergo-tfq",
            repository="TensorFold/Ergo-TFQ-Balanced",
            revision="b0216c7e58790f32e7d213788f59328027bd6e36",
            architecture="ErgoForCausalLM",
            stored_bytes=457_843_000_000,
            device_bytes=315_500_000_000 + DSPARK_WEIGHT_BYTES,
            mapped_host_bytes=405_874_409_472,
            expansion_bytes=4 << 30,
            draft_bytes=DSPARK_WEIGHT_BYTES,
        ),
        Checkpoint(
            alias="ergo-mxfp8",
            repository="Amazon-FMR/Ergo-mxfp8",
            revision="badd2eca7a6b08fac13d11766c3b207084f7737c",
            architecture="ErgoForCausalLM",
            stored_bytes=1_171_460_423_680,
            device_bytes=1_171_460_423_680 + DSPARK_WEIGHT_BYTES,
            expansion_bytes=4 << 30,
            draft_bytes=DSPARK_WEIGHT_BYTES,
        ),
        Checkpoint(
            alias="ergo-exlr8-k2",
            repository="kindlingai/amazon-ergo-exlr8-k2-k3-k4",
            revision="1.0",
            architecture="ErgoForCausalLM",
            stored_bytes=296_000_000_000,
            device_bytes=296_000_000_000 + DSPARK_WEIGHT_BYTES // 2,
            mapped_host_bytes=8_589_934_592,
            expansion_bytes=4 << 30,
            draft_bytes=DSPARK_WEIGHT_BYTES // 2,
        ),
        Checkpoint(
            alias="ergo-exl3-mia",
            repository="Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks",
            revision="main",
            architecture="ErgoForCausalLM",
            stored_bytes=363_000_000_000,
            device_bytes=165_000_000_000 + DSPARK_WEIGHT_BYTES // 2,
            mapped_host_bytes=355_000_000_000,
            expansion_bytes=4 << 30,
            draft_bytes=DSPARK_WEIGHT_BYTES // 2,
        ),
    ),
    context=1048576,
    page_tokens=128,
    verification_rows=0,
    parameters=ErgoParameters(
        max_concurrency=8,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=8,
            max_draft_tokens=8,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
        ),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    ranks=_ERGO_DSPARK_RANKS,
    plain_ranks=_ERGO_PLAIN_RANKS,
    inspect_replacement=_inspect_replacement,
)
