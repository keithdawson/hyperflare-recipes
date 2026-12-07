# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for KindlingAI EXLR8 v4 Ergo manifest, dense, routed, shared, and ignition wiring."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.ergo.config import ModelConfig
from hyperflare_recipes.recipes.ergo.contract import (
    elastic_expert_cache_contract,
    register_elastic_expert_buffers,
)
from hyperflare_recipes.recipes.ergo.dspark_config import DSparkConfig
from hyperflare_recipes.recipes.ergo.exlr8_loader import (
    EXLR8_DOWN_ORDER,
    EXLR8_MUL1_CODEBOOK_ID,
    EXLR8_UP_ORDER,
    dequantize_exlr8_half_cpu,
    is_exlr8_snapshot,
    load_exlr8_dense_layer_tensors,
    load_exlr8_layer_experts,
    load_exlr8_shared_as_bf16,
    load_exlr8_shared_expert,
    load_exlr8_vocab,
    parse_exlr8_manifest,
    resolve_exlr8_elastic_min_slots,
    resolve_exlr8_topology,
)
from hyperflare_recipes.recipes.ergo.frontend import prepare_frontend, runtime_assets
from hyperflare_recipes.recipes.ergo.recipe import RECIPE as ERGO_RECIPE
from hyperflare_recipes.recipes.ergo.weights import MoEFeedForwardWeights
from ignition import planning, registry
from ignition.preparation.checkpoint import inspect_indexed_checkpoint

def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    return Path(raw) if raw else None


EXLR8_ROOT = _env_path("ERGO_EXLR8_MODEL_DIR")
TFQ_ROOT = _env_path("FLARE_ERGO_EXLR8_SHARED_BF16_FROM") or _env_path("ERGO_TFQ_MODEL_DIR")
DSPARK_ROOT = _env_path("FLARE_ERGO_DRAFT_SNAPSHOT")

HAS_EXLR8 = EXLR8_ROOT is not None and EXLR8_ROOT.is_dir() and (EXLR8_ROOT / "manifests" / "exlr8-manifest-k2.json").is_file()
HAS_TFQ = TFQ_ROOT is not None and TFQ_ROOT.is_dir() and (TFQ_ROOT / "model.safetensors.index.json").is_file()
HAS_DSPARK = DSPARK_ROOT is not None and DSPARK_ROOT.is_dir() and (DSPARK_ROOT / "model.safetensors").is_file()


def test_exlr8_and_exl3_contracts_synthetic_cpu(monkeypatch):
    """Pure-CPU contract checks (no local weights required) for EXLR8 mul1 & Mia EXL3 mcg."""
    import dataclasses
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.ergo.exlr8_loader import (
        EXLR8_HADAMARD_BLOCK,
        Exlr8RoutedExpertsWeights,
        Exlr8SharedExpertWeights,
        parse_layer_set_spec,
        resolve_exl3_elastic_slots,
        resolve_exl3_stage_slots,
    )

    for var in (
        "FLARE_ERGO_EXL3_HOT_SLOTS",
        "FLARE_ERGO_EXL3_MIN_SLOTS",
        "FLARE_ERGO_EP8_MAX_SLOTS",
        "FLARE_ERGO_EP8_MIN_SLOTS",
        "FLARE_ERGO_EXL3_STAGE_SLOTS",
        "FLARE_ERGO_EXLR8_TOPOLOGY",
        "FLARE_ERGO_EXLR8_ELASTIC_MIN_SLOTS",
        "FLARE_ERGO_SPEC_CATALOG_V3",
    ):
        monkeypatch.delenv(var, raising=False)

    assert parse_layer_set_spec("1-4,60-63") == frozenset({1, 2, 3, 4, 60, 61, 62, 63})
    assert resolve_exlr8_topology(8, 256) == ("ep8", 8, 1)
    assert resolve_exlr8_elastic_min_slots(
        num_local_experts=32, up_slot_bytes=8 << 20, down_slot_bytes=8 << 20, topology_mode="ep8"
    ) is None
    assert resolve_exl3_elastic_slots(
        num_local_experts=32, up_slot_bytes=8 << 20, down_slot_bytes=12 << 20
    ) == (30, 12)
    assert resolve_exl3_stage_slots(num_local_experts=32, max_slots=30, min_slots=12) == 21

    # E-02 / E-08 materialized shared svh_dn & pruned suh_up fallback
    H, I = 256, 128
    signs_in = torch.ones((H,), dtype=torch.int8)
    signs_in[1::2] = -1
    up_su_blk = torch.full((H // EXLR8_HADAMARD_BLOCK,), 1.5, dtype=torch.float16)
    svh_dn = torch.full((H,), 0.75, dtype=torch.float16)
    sh = Exlr8SharedExpertWeights(
        layer_index=1,
        hidden=H,
        shared_inter=I * 8,
        local_inter=I,
        local_halves=1,
        bits=3,
        up_packed_tiles=torch.zeros((1, H // 16, 8, 48), dtype=torch.int16),
        down_packed_tiles=torch.zeros((1, H // 128, 8, 8, 48), dtype=torch.int16),
        signs_in=signs_in,
        up_su_block=up_su_blk,
        up_svh=torch.ones((I,), dtype=torch.float16),
        down_suh=torch.ones((I,), dtype=torch.float16),
        svh_dn=svh_dn,
        half_indices=(0,),
    )
    assert torch.equal(sh.materialize_down_sv(), svh_dn)
    assert sh.signs_out is None and sh.down_sv_block is None

    rt = Exlr8RoutedExpertsWeights(
        layer_index=1,
        num_global_experts=8,
        num_local_experts=1,
        max_slots=1,
        hidden=H,
        inter=I,
        local_inter=I,
        local_halves=1,
        topology_mode="ep8",
        ep_size=8,
        tp_size=1,
        ep_rank=0,
        tp_rank=0,
        local_experts=(0,),
        half_indices=((0,),),
        bits=2,
        up_slot_bytes=64,
        down_slot_bytes=64,
        w_up=torch.zeros((1, 64), dtype=torch.uint8),
        w_dn=torch.zeros((1, 64), dtype=torch.uint8),
        up_bits=None,
        down_bits=None,
        up_offsets=None,
        down_offsets=None,
        signs_in=signs_in,
        signs_out=None,
        up_su_block=up_su_blk.unsqueeze(0),
        down_sv_block=None,
        suh_up=None,
        svh_up=torch.ones((1, I), dtype=torch.float16),
        suh_dn=torch.ones((1, I), dtype=torch.float16),
        svh_dn=svh_dn.unsqueeze(0),
        out_norm=torch.ones((1, H), dtype=torch.float32),
        global_to_local=torch.tensor([0] + [-1] * 7, dtype=torch.int32),
        sharding_mode="ep",
    )
    su = rt.materialize_up_su(0)
    assert su.shape == (H,) and su.dtype == torch.float16
    assert float(su[0]) == 1.5 and float(su[1]) == -1.5

    # v3b 94-graph speculative catalog contract (budget=28)
    params = dataclasses.replace(
        ERGO_RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=8192,
        speculation=dataclasses.replace(ERGO_RECIPE.parameters.speculation, graph_budget=28, mtp_only=True),
    )
    pc = PreparationConfig(devices=(0, 1, 2, 3, 4, 5, 6, 7), draft_checkpoint="Ergo-dspark", parameters=params)
    shapes = pc.speculative_round_shapes
    assert (1, 4, 4) in shapes and (8, 5, 36) in shapes and (8, 5, 25) not in shapes
    assert (1, 5, 5) not in shapes and (1, 6, 6) not in shapes


def test_exl3_ep4_sm120_contracts_and_planning_cpu(monkeypatch, tmp_path):
    """Pure-CPU verification of 4x RTX PRO 6000 Blackwell (96 GB ECC, EP4 / SM120) Mia EXL3 port."""
    from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89.ergo_exlr8_ep8_sm89 import (
        default_prefill_r_cap,
    )
    from hyperflare_recipes.recipes.ergo.ergo_tfq5_ep8_sm89 import (
        EP8_PLAN_ALL_E2S_OFF,
        EP8_PLAN_BUF_INTS,
        EP8_PLAN_FILL_DST_OFF,
        EP8_PLAN_FILL_SRC_OFF,
        EP8_PLAN_NUM_A_OFF,
        EP8_PLAN_NUM_B_OFF,
        EP8_PLAN_NUM_FILL_OFF,
        EP8_PLAN_PASS1_E2S_OFF,
        EP8_PLAN_PASS2_E2S_OFF,
        EP8_PLAN_STAGE_A_DST_OFF,
        EP8_PLAN_STAGE_A_SRC_OFF,
        EP8_PLAN_STAGE_B_DST_OFF,
        EP8_PLAN_STAGE_B_SRC_OFF,
    )
    from hyperflare_recipes.recipes.ergo.exlr8_loader import (
        Exlr8RoutedExpertsWeights,
        resolve_exl3_elastic_slots,
        resolve_exl3_stage_slots,
    )

    for var in (
        "FLARE_ERGO_EXL3_HOT_SLOTS",
        "FLARE_ERGO_EXL3_MIN_SLOTS",
        "FLARE_ERGO_EP8_MAX_SLOTS",
        "FLARE_ERGO_EP8_MIN_SLOTS",
        "FLARE_ERGO_EXL3_STAGE_SLOTS",
        "FLARE_ERGO_EXLR8_TOPOLOGY",
        "FLARE_ERGO_EXLR8_PREFILL_RCAP_FRAC",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. Topology & slot scaling for EP4 (64 local experts/GPU)
    assert resolve_exlr8_topology(4, 256) == ("ep", 4, 1)
    assert resolve_exlr8_topology(4, 256, topology="ep4") == ("ep", 4, 1)
    assert resolve_exl3_elastic_slots(num_local_experts=64, up_slot_bytes=8 << 20, down_slot_bytes=12 << 20) == (58, 24)
    assert resolve_exl3_stage_slots(num_local_experts=64, max_slots=58, min_slots=24) == 41

    # 2. Widened 64-stride plan_buf layout never overlaps for e_local=64
    offsets = [
        EP8_PLAN_PASS1_E2S_OFF,
        EP8_PLAN_PASS2_E2S_OFF,
        EP8_PLAN_FILL_SRC_OFF,
        EP8_PLAN_FILL_DST_OFF,
        EP8_PLAN_STAGE_A_SRC_OFF,
        EP8_PLAN_STAGE_A_DST_OFF,
        EP8_PLAN_STAGE_B_SRC_OFF,
        EP8_PLAN_STAGE_B_DST_OFF,
        EP8_PLAN_ALL_E2S_OFF,
    ]
    for a, b in zip(offsets, offsets[1:]):
        assert b - a >= 64
    assert EP8_PLAN_NUM_FILL_OFF >= EP8_PLAN_ALL_E2S_OFF + 64
    assert EP8_PLAN_NUM_B_OFF == EP8_PLAN_NUM_A_OFF + 1 < EP8_PLAN_BUF_INTS

    # 3. Prefill r_cap scales with e_local/num_global (0.375 EP8 -> 0.5625 EP4; 2.25x mean for e_local=64)
    assert default_prefill_r_cap(4096, 8, e_local=32, num_global=256) == 12288
    assert default_prefill_r_cap(4096, 8, e_local=64, num_global=256) == 18432

    # 4. EP4 Exlr8RoutedExpertsWeights satisfies is_full_ep / is_ep8 and band_quantum=1 Elastic VMM contract
    H, I = 256, 128
    rt_ep4 = Exlr8RoutedExpertsWeights(
        layer_index=1,
        num_global_experts=256,
        num_local_experts=64,
        max_slots=58,
        hidden=H,
        inter=I,
        local_inter=I,
        local_halves=1,
        topology_mode="ep",
        ep_size=4,
        tp_size=1,
        ep_rank=0,
        tp_rank=0,
        local_experts=tuple(range(64)),
        half_indices=((0,),) * 64,
        bits=None,
        up_slot_bytes=8 << 20,
        down_slot_bytes=12 << 20,
        w_up=torch.empty((58, 1), dtype=torch.uint8),
        w_dn=torch.empty((58, 1), dtype=torch.uint8),
        up_bits=None,
        down_bits=None,
        up_offsets=None,
        down_offsets=None,
        signs_in=torch.ones((H,), dtype=torch.int8),
        signs_out=None,
        up_su_block=None,
        down_sv_block=None,
        suh_up=None,
        svh_up=torch.ones((64, I), dtype=torch.float16),
        suh_dn=torch.ones((64, I), dtype=torch.float16),
        svh_dn=torch.ones((64, H), dtype=torch.float16),
        out_norm=torch.ones((64, H), dtype=torch.float32),
        global_to_local=torch.tensor(list(range(64)) + [-1] * 192, dtype=torch.int32),
        sharding_mode="ep",
        codebook="mcg",
        bits_up=2,
        bits_dn=3,
        host_w_up=torch.empty((64, 1), dtype=torch.uint8),
        host_w_dn=torch.empty((64, 1), dtype=torch.uint8),
        elastic_min_slots=24,
        expert_to_slot=torch.full((64,), -1, dtype=torch.int32),
        slot_to_expert=torch.full((58,), -1, dtype=torch.int32),
        slot_stamp=torch.zeros((58,), dtype=torch.int64),
        active_slots=torch.tensor([58], dtype=torch.int32),
    )
    assert rt_ep4.is_full_ep and rt_ep4.is_ep8
    fake_weights = SimpleNamespace(
        elastic_min_slots=24,
        layers=(
            SimpleNamespace(feed_forward=object()),
            SimpleNamespace(
                feed_forward=MoEFeedForwardWeights(
                    router=None,
                    router_bias=None,
                    experts=rt_ep4,
                    expert_output_norm=None,
                    shared_up=None,
                    shared_down=None,
                    shared_output_norm=None,
                )
            ),
        ),
    )
    contract = elastic_expert_cache_contract(fake_weights, validate_vmm_alignment=True)
    assert contract is not None
    assert contract["num_experts"] == 64
    assert contract["max_slots"] == 58
    assert contract["min_slots"] == 24
    assert len(contract["bands"]) == 34

    # 5. Ignition registry.resolve + planning.fit on 4x RTX PRO 6000 Blackwell (95.6 GiB) with HOT=58, MIN=24
    mia_dir = tmp_path / "Ergo-1.1T-EXL3-4x-DGX-Sparks"
    mia_dir.mkdir()
    (mia_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "ergo",
                "architectures": ["ErgoForCausalLM"],
                "hidden_size": 8192,
                "num_hidden_layers": 64,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "num_dense_blocks": 1,
                "first_dense_intermediate_size": 32768,
                "moe_intermediate_size": 4096,
                "shared_intermediate_size": 8192,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "vocab_size": 262144,
                "max_position_embeddings": 1048576,
                "quantization_config": {
                    "quant_method": "exl3",
                    "codebook": "mcg",
                    "bits_per_projection": {"up_proj": 2, "down_proj": 3},
                },
            }
        )
    )
    (mia_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 363_000_000_000}, "weight_map": {}})
    )
    monkeypatch.setenv("FLARE_ERGO_EXL3_HOT_SLOTS", "58")
    monkeypatch.setenv("FLARE_ERGO_EXL3_MIN_SLOTS", "24")
    resolved = registry.resolve(str(mia_dir), recipes=(ERGO_RECIPE,))
    gpus_4x_pro6000 = tuple(
        planning.Gpu(i, "NVIDIA RTX PRO 6000 Blackwell Server Edition", f"GPU-{i:04d}", int(95.59 * (1 << 30)), int(94.4 * (1 << 30)), (12, 0))
        for i in range(4)
    )
    params = replace(
        ERGO_RECIPE.parameters,
        max_concurrency=8,
        speculation=replace(ERGO_RECIPE.parameters.speculation, draft_tokens=8),
    )
    plan_ep4 = planning.fit(ERGO_RECIPE, resolved.checkpoint, gpus_4x_pro6000, parameters=params, reserve_bytes=0)
    assert plan_ep4.fits
    assert plan_ep4.world_size == 4
    # Routed floor = 63 * 24 * 20 MiB = 30.24 GiB/GPU + ~8.4 GiB non-expert/draft/expansion ~= 38.6 GiB/GPU
    assert 35 << 30 < plan_ep4.weights_bytes < 45 << 30
    assert plan_ep4.pages * 128 >= 2_500_000

    # 6. Tolerant registry.resolve() when HOT_SLOTS is unset and MIN_SLOTS >= 30 (M4 regression guard)
    monkeypatch.delenv("FLARE_ERGO_EXL3_HOT_SLOTS", raising=False)
    monkeypatch.setenv("FLARE_ERGO_EXL3_MIN_SLOTS", "30")
    resolved_unset_hot = registry.resolve(str(mia_dir), recipes=(ERGO_RECIPE,))
    plan_unset_hot = planning.fit(ERGO_RECIPE, resolved_unset_hot.checkpoint, gpus_4x_pro6000, parameters=params, reserve_bytes=0)
    assert plan_unset_hot.fits
    assert plan_unset_hot.world_size == 4
    # Routed floor = 63 * 30 * 20 MiB = 36.91 GiB/GPU + ~8.4 GiB non-expert/draft/expansion ~= 45.3 GiB/GPU
    assert 42 << 30 < plan_unset_hot.weights_bytes < 52 << 30


def test_ep8_plan_buf_cuda_offsets_match_python_constants():
    """Parse ergo_tfq5_ep8_sm89.cu plan_buf offsets and assert 1:1 match with Python EP8_PLAN_* constants."""
    import pathlib
    import re
    from hyperflare_recipes.recipes.ergo import ergo_tfq5_ep8_sm89 as tfq5

    cu_path = pathlib.Path(tfq5.__file__).with_suffix(".cu")
    text = cu_path.read_text(encoding="utf-8")
    ptr_expected = {
        "pass1_g2l": 0,
        "pass2_g2l": 256,
        "pass1_e2s": tfq5.EP8_PLAN_PASS1_E2S_OFF,
        "pass2_e2s": tfq5.EP8_PLAN_PASS2_E2S_OFF,
        "fill_src": tfq5.EP8_PLAN_FILL_SRC_OFF,
        "fill_dst": tfq5.EP8_PLAN_FILL_DST_OFF,
        "stage_a_src": tfq5.EP8_PLAN_STAGE_A_SRC_OFF,
        "stage_a_dst": tfq5.EP8_PLAN_STAGE_A_DST_OFF,
        "stage_b_src": tfq5.EP8_PLAN_STAGE_B_SRC_OFF,
        "stage_b_dst": tfq5.EP8_PLAN_STAGE_B_DST_OFF,
        "all_e2s": tfq5.EP8_PLAN_ALL_E2S_OFF,
    }
    found_ptrs = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"int32_t\*\s+(\w+)\s*=\s*plan_buf\s*\+\s*(\d+)\s*;", text)
    }
    assert found_ptrs == ptr_expected, f"CUDA plan_buf pointer offsets mismatch: {found_ptrs} != {ptr_expected}"

    cnt_expected = {
        "n_fill": tfq5.EP8_PLAN_NUM_FILL_OFF,
        "n_a": tfq5.EP8_PLAN_NUM_A_OFF,
        "n_b": tfq5.EP8_PLAN_NUM_B_OFF,
    }
    found_cnts = {
        m.group(2): int(m.group(1))
        for m in re.finditer(r"plan_buf\[(\d+)\]\s*=\s*static_cast<int32_t>\((\w+)\)\s*;", text)
    }
    assert found_cnts == cnt_expected, f"CUDA plan_buf count offsets mismatch: {found_cnts} != {cnt_expected}"
    assert max(found_cnts.values()) < tfq5.EP8_PLAN_BUF_INTS


@pytest.mark.skipif(not HAS_EXLR8, reason="Set ERGO_EXLR8_MODEL_DIR to an EXLR8 checkpoint directory")
def test_exlr8_manifest_k2_k3_hybrid_and_custom_mixed(tmp_path):
    assert is_exlr8_snapshot(EXLR8_ROOT)

    # 1. Stock K2 manifest (shared K4 falls back cleanly to on-disk K3)
    m_k2 = parse_exlr8_manifest(EXLR8_ROOT, "k2")
    assert m_k2.format == "exlr8-v4-manifest"
    assert m_k2.model == "ErgoForCausalLM"
    assert m_k2.hidden_size == 8192
    assert m_k2.moe_intermediate_size == 4096
    assert m_k2.shared_intermediate_size == 8192
    assert m_k2.num_experts == 256
    assert m_k2.nh == 32 and m_k2.shared_nh == 64
    assert len(m_k2.layers) == 63
    assert m_k2.uniform_routed_bits == 2
    assert m_k2.uniform_shared_bits == 3
    assert m_k2.shared_bits_fallback_from == 4
    assert m_k2.available_widths == frozenset({2, 3})
    assert m_k2.total_routed_bytes == 63 * 256 * 2 * 8192 * 4096 // 4
    assert m_k2.per_gpu_routed_bytes(8) == (31 * 1024 + 512) * (1 << 20)  # exact 31.500 GiB/GPU

    # Strict fallback=False raises FileNotFoundError for missing .k4
    with pytest.raises(FileNotFoundError, match=r"\.k4\.safetensors"):
        parse_exlr8_manifest(EXLR8_ROOT, "k2", allow_shared_fallback=False)

    # 2. Stock K3 manifest
    m_k3 = parse_exlr8_manifest(EXLR8_ROOT, "k3")
    assert m_k3.uniform_routed_bits == 3
    assert m_k3.uniform_shared_bits == 3
    assert m_k3.total_routed_bytes == 63 * 256 * 2 * 8192 * 4096 * 3 // 8

    # 3. Per-layer K2/K3 hybrid (promote 8 sensitive layers: 1-4, 60-63 -> +2.00 GiB/GPU)
    m_hyb = parse_exlr8_manifest(EXLR8_ROOT, "k2", k3_layers="1-4,60-63")
    assert m_hyb.uniform_routed_bits is None
    assert m_hyb.k3_layers == frozenset({1, 2, 3, 4, 60, 61, 62, 63})
    assert m_hyb.layer_bits(1) == 3
    assert m_hyb.layer_bits(5) == 2
    assert m_hyb.layer_bits(63) == 3
    assert m_hyb.per_gpu_routed_bytes(8) - m_k2.per_gpu_routed_bytes(8) == 8 * (256 << 20)  # +2.00 GiB/GPU

    # 4. Custom intra-layer mixed K2/K3 manifest JSON pointing at real shards
    raw_k2 = json.loads((EXLR8_ROOT / "manifests" / "exlr8-manifest-k2.json").read_text())
    raw_k2["name"] = "custom-mixed-k2-k3"
    # Expert 0 uses K3 on even halves of up, K2 on odd halves, and K3 on down; Expert 1 stays K2
    raw_k2["layers"]["1"]["up"][0] = [3 if h % 2 == 0 else 2 for h in range(32)]
    raw_k2["layers"]["1"]["down"][0] = 3
    custom_path = tmp_path / "custom-mixed.json"
    custom_path.write_text(json.dumps(raw_k2))
    m_mix = parse_exlr8_manifest(EXLR8_ROOT, custom_path)
    assert m_mix.layers[1].uniform_routed_bits is None
    assert m_mix.layers[1].required_routed_widths == frozenset({2, 3})


@pytest.mark.skipif(not HAS_EXLR8, reason="real EXLR8 model directory not present")
def test_exlr8_dense_and_vocab_loading_cpu():
    cfg = ModelConfig.load(EXLR8_ROOT)
    assert cfg.expert_quantization == "exlr8"
    shard = TensorParallelShard(rank=0, world_size=8)
    cfg.validate_shard(shard)

    # Vocab: F32 tok_embeddings cast cleanly to BF16 per rank slice; output BF16; norm F32
    emb, norm, head = load_exlr8_vocab(EXLR8_ROOT, cfg, shard, "cpu")
    assert emb.dtype == torch.float32 and tuple(emb.shape) == (262144, 1024)
    assert norm.dtype == torch.float32 and tuple(norm.shape) == (8192,)
    assert head.dtype == torch.bfloat16 and tuple(head.shape) == (32768, 8192)
    assert torch.isfinite(emb).all() and torch.isfinite(norm).all() and torch.isfinite(head).all()

    # Layer 0 (dense MLP)
    l0 = load_exlr8_dense_layer_tensors(EXLR8_ROOT, 0, cfg, shard, "cpu")
    assert l0["wqkv"].dtype == torch.bfloat16 and tuple(l0["wqkv"].shape) == (1280, 8192)
    assert l0["wo"].dtype == torch.bfloat16 and tuple(l0["wo"].shape) == (8192, 1024)
    assert l0["dense_up"].dtype == torch.bfloat16 and tuple(l0["dense_up"].shape) == (4096, 8192)
    assert l0["dense_down"].dtype == torch.bfloat16 and tuple(l0["dense_down"].shape) == (8192, 4096)
    assert l0["q_norm"].dtype == torch.float32 and tuple(l0["q_norm"].shape) == (128,)
    assert l0["post_attention_branch_coef"].dtype == torch.float32 and tuple(l0["post_attention_branch_coef"].shape) == (8192,)

    # Layer 1 (MoE dense tensors + EP8-sharded expert_output_norm [32, 8192] F32)
    l1 = load_exlr8_dense_layer_tensors(EXLR8_ROOT, 1, cfg, shard, "cpu", ep_shard_out_norm=(0, 8))
    assert l1["router"].dtype == torch.bfloat16 and tuple(l1["router"].shape) == (256, 8192)
    assert l1["router_bias"].dtype == torch.float32 and tuple(l1["router_bias"].shape) == (256,)
    assert l1["expert_output_norm"].dtype == torch.float32 and tuple(l1["expert_output_norm"].shape) == (32, 8192)
    assert l1["shared_output_norm"].dtype == torch.float32 and tuple(l1["shared_output_norm"].shape) == (8192,)


@pytest.mark.skipif(not HAS_EXLR8, reason="real EXLR8 model directory not present")
def test_exlr8_routed_ep8_all_vram_and_hybrid_and_secondary_topologies(tmp_path):
    cfg = ModelConfig.load(EXLR8_ROOT)
    m_k2 = parse_exlr8_manifest(EXLR8_ROOT, "k2")

    # Default topology at world_size=8 is EP8 ALL-VRAM
    assert resolve_exlr8_topology(8, 256) == ("ep8", 8, 1)

    # Load EP8 K2 on rank 0 (full 32 experts = 32 x 16 MiB = 512 MiB) & rank 7 (2 experts quick verify)
    shard0 = TensorParallelShard(rank=0, world_size=8)
    l1_dense = load_exlr8_dense_layer_tensors(EXLR8_ROOT, 1, cfg, shard0, "cpu", ep_shard_out_norm=(0, 8))
    ex_ep8 = load_exlr8_layer_experts(
        EXLR8_ROOT, m_k2, 1, shard=shard0, device="cpu", topology="ep8", out_norm_full=None, max_experts_for_test=4
    )
    ex_ep8 = replace(ex_ep8, out_norm=l1_dense["expert_output_norm"][:4])
    assert ex_ep8.is_ep8 and ex_ep8.is_all_resident and ex_ep8.is_zero_offload
    assert ex_ep8.bits == 2 and ex_ep8.mul1_codebook == EXLR8_MUL1_CODEBOOK_ID
    assert ex_ep8.up_order == EXLR8_UP_ORDER and ex_ep8.down_order == EXLR8_DOWN_ORDER
    assert ex_ep8.local_experts == (0, 1, 2, 3)
    assert ex_ep8.local_inter == 4096 and ex_ep8.local_halves == 32
    assert ex_ep8.up_slot_bytes == 8 << 20 and ex_ep8.down_slot_bytes == 8 << 20
    assert tuple(ex_ep8.w_up.shape) == (4, 8 << 20) and ex_ep8.w_up.is_contiguous()
    assert tuple(ex_ep8.w_dn.shape) == (4, 8 << 20) and ex_ep8.w_dn.is_contiguous()
    assert tuple(ex_ep8.up_packed_tiles.shape) == (4, 32, 512, 8, 32)
    assert tuple(ex_ep8.down_packed_tiles.shape) == (4, 32, 64, 8, 8, 32)
    assert ex_ep8.suh_up is None and tuple(ex_ep8.up_su_block.shape) == (4, 64) and ex_ep8.up_su_block.dtype == torch.float16
    assert tuple(ex_ep8.svh_up.shape) == (4, 4096) and ex_ep8.svh_up.dtype == torch.float16
    assert tuple(ex_ep8.suh_dn.shape) == (4, 4096) and ex_ep8.suh_dn.dtype == torch.float16
    assert tuple(ex_ep8.svh_dn.shape) == (4, 8192) and ex_ep8.svh_dn.dtype == torch.float16
    assert tuple(ex_ep8.out_norm.shape) == (4, 8192) and ex_ep8.out_norm.dtype == torch.float32
    assert int(ex_ep8.global_to_local[0]) == 0 and int(ex_ep8.global_to_local[3]) == 3 and int(ex_ep8.global_to_local[32]) == -1

    # Verify rank 7 owns experts [224..255]
    shard7 = TensorParallelShard(rank=7, world_size=8)
    ex_r7 = load_exlr8_layer_experts(
        EXLR8_ROOT, m_k2, 1, shard=shard7, device="cpu", topology="ep8", max_experts_for_test=2
    )
    assert ex_r7.local_experts == (224, 225)
    assert int(ex_r7.global_to_local[224]) == 0 and int(ex_r7.global_to_local[0]) == -1

    # Verify K3 promoted layer (EP8: 12 MiB up + 12 MiB down per expert)
    m_hyb = parse_exlr8_manifest(EXLR8_ROOT, "k2", k3_layers="1")
    ex_k3 = load_exlr8_layer_experts(
        EXLR8_ROOT, m_hyb, 1, shard=shard0, device="cpu", topology="ep8", max_experts_for_test=2
    )
    assert ex_k3.bits == 3 and ex_k3.up_slot_bytes == 12 << 20 and ex_k3.down_slot_bytes == 12 << 20
    assert tuple(ex_k3.up_packed_tiles.shape) == (2, 32, 512, 8, 48)
    assert tuple(ex_k3.down_packed_tiles.shape) == (2, 32, 64, 8, 8, 48)

    # Verify EP2xTP4 (4 MiB/slot) and TP8 (2 MiB/slot) secondary topologies + b12x repack
    ex_ep2 = load_exlr8_layer_experts(
        EXLR8_ROOT, m_k2, 1, shard=TensorParallelShard(rank=5, world_size=8), device="cpu", topology="ep2tp4", max_experts_for_test=2
    )
    assert ex_ep2.is_ep2tp4 and ex_ep2.local_experts == (128, 129) and ex_ep2.local_inter == 1024
    assert ex_ep2.up_slot_bytes == 2 << 20 and ex_ep2.down_slot_bytes == 2 << 20
    up_v, dn_v = ex_ep2.repack_expert_to_b12x_tiles(0)
    assert tuple(up_v.packed_tiles.shape) == (512, 64, 32) and tuple(dn_v.packed_tiles.shape) == (64, 512, 32)

    ex_tp8 = load_exlr8_layer_experts(
        EXLR8_ROOT, m_k2, 1, shard=shard0, device="cpu", topology="tp8", sharding_mode="cyclic", max_experts_for_test=2
    )
    assert ex_tp8.ep_size == 1 and ex_tp8.tp_size == 8 and ex_tp8.local_inter == 512
    assert ex_tp8.up_slot_bytes == 1 << 20 and ex_tp8.down_slot_bytes == 1 << 20

    # Verify custom intra-layer mixed K2/K3 manifest loading
    raw_k2 = json.loads((EXLR8_ROOT / "manifests" / "exlr8-manifest-k2.json").read_text())
    raw_k2["layers"]["1"]["up"][0] = [3 if h % 2 == 0 else 2 for h in range(32)]
    raw_k2["layers"]["1"]["down"][0] = 3
    mix_p = tmp_path / "mix.json"
    mix_p.write_text(json.dumps(raw_k2))
    m_mix = parse_exlr8_manifest(EXLR8_ROOT, mix_p)
    ex_mix = load_exlr8_layer_experts(
        EXLR8_ROOT, m_mix, 1, shard=shard0, device="cpu", topology="ep8", max_experts_for_test=2
    )
    assert not ex_mix.is_uniform and ex_mix.bits is None
    assert int(ex_mix.up_bits[0, 0]) == 3 and int(ex_mix.up_bits[0, 1]) == 2 and int(ex_mix.down_bits[0, 0]) == 3


@pytest.mark.skipif(not (HAS_EXLR8 and HAS_TFQ), reason="real EXLR8 and TFQ BF16 directories required")
def test_exlr8_shared_expert_dequant_parity_and_b12x_contract():
    m_k2 = parse_exlr8_manifest(EXLR8_ROOT, "k2")
    shard = TensorParallelShard(rank=0, world_size=8)

    # Native trellis shared expert + b12x trellis_linear contract
    sh_native = load_exlr8_shared_expert(EXLR8_ROOT, m_k2, 1, shard=shard, device="cpu")
    assert sh_native.bits == 3 and sh_native.local_inter == 1024 and sh_native.mul1_codebook == EXLR8_MUL1_CODEBOOK_ID
    up_lin = sh_native.to_b12x_trellis_linear_up()
    dn_lin = sh_native.to_b12x_trellis_linear_down()
    assert tuple(up_lin.packed_tiles.shape) == (512, 64, 48)
    assert tuple(dn_lin.packed_tiles.shape) == (64, 512, 48)
    assert tuple(up_lin.su.shape) == (8192,) and tuple(up_lin.sv.shape) == (1024,)
    assert tuple(dn_lin.su.shape) == (1024,) and tuple(dn_lin.sv.shape) == (8192,)

    # Day-1 Row-FP8 BF16 paths: self-contained K3 mul1 dequant vs untouched BF16 from Ergo-TFQ-Balanced
    up_bf_gt, dn_bf_gt = load_exlr8_shared_as_bf16(
        EXLR8_ROOT, m_k2, 1, shard=shard, device="cpu", shared_bf16_from=TFQ_ROOT
    )
    assert tuple(up_bf_gt.shape) == (1024, 8192) and up_bf_gt.dtype == torch.bfloat16
    assert tuple(dn_bf_gt.shape) == (8192, 1024) and dn_bf_gt.dtype == torch.bfloat16

    # Check single half parity on CPU (<2s) against exact BF16 ground truth
    h0_up = dequantize_exlr8_half_cpu(
        sh_native.up_packed_tiles[0],
        projection="up",
        bits=3,
        su=sh_native.materialize_up_su(),
        sv=sh_native.up_svh[:128],
    )
    h0_dn = dequantize_exlr8_half_cpu(
        sh_native.down_packed_tiles[0],
        projection="down",
        bits=3,
        su=sh_native.down_suh[:128],
        sv=sh_native.materialize_down_sv(),
    )
    cos_up = torch.nn.functional.cosine_similarity(h0_up.t().flatten(), up_bf_gt[:128].float().flatten(), dim=0).item()
    cos_dn = torch.nn.functional.cosine_similarity(h0_dn.t().flatten(), dn_bf_gt[:, :128].float().flatten(), dim=0).item()
    assert cos_up > 0.98, f"expected shared K3 up cosine > 0.98, got {cos_up}"
    assert cos_dn > 0.98, f"expected shared K3 down cosine > 0.98, got {cos_dn}"


@pytest.mark.skipif(not HAS_EXLR8, reason="real EXLR8 model directory not present")
def test_exlr8_optional_elastic_vmm_contract_max_eq_num_experts():
    m_k2 = parse_exlr8_manifest(EXLR8_ROOT, "k2")
    shard0 = TensorParallelShard(rank=0, world_size=8)
    # EP8 K2: 8 MiB up + 8 MiB dn per expert -> 2 MiB aligned for any min_slots!
    ex_el = load_exlr8_layer_experts(
        EXLR8_ROOT,
        m_k2,
        1,
        shard=shard0,
        device="cpu",
        topology="ep8",
        elastic_min_slots=2,
        max_experts_for_test=4,
    )
    assert not ex_el.is_all_resident
    assert ex_el.max_slots == ex_el.num_local_experts == 4
    assert ex_el.host_w_up is not None and ex_el.host_w_dn is not None

    fake_layer0 = SimpleNamespace(feed_forward=object())
    fake_layer1 = SimpleNamespace(
        feed_forward=MoEFeedForwardWeights(
            router=None,
            router_bias=None,
            experts=ex_el,
            expert_output_norm=None,
            shared_up=None,
            shared_down=None,
            shared_output_norm=None,
        )
    )
    fake_weights = SimpleNamespace(elastic_min_slots=2, layers=(fake_layer0, fake_layer1))
    contract = elastic_expert_cache_contract(fake_weights, validate_vmm_alignment=True)
    assert contract is not None
    assert contract["num_experts"] == 4
    assert contract["max_slots"] == 4
    assert contract["min_slots"] == 2
    assert contract["w13_bytes_per_slot"] == 8 << 20
    assert contract["w2_bytes_per_slot"] == 8 << 20
    assert contract["layers"] == [1]
    assert len(contract["bands"]) == 2

    bufs = {}
    register_elastic_expert_buffers(bufs, fake_weights)
    for field in ("vram_w13", "host_w13", "vram_w2", "host_w2", "expert_to_slot", "slot_to_expert", "slot_last_used", "active_slots"):
        assert f"elastic.L1.{field}" in bufs


@pytest.mark.skipif(not (HAS_EXLR8 and HAS_DSPARK), reason="real EXLR8 and Ergo-dspark directories required")
def test_exlr8_ignition_resolve_inspect_frontend_dspark_and_planning(monkeypatch):
    # 1. ignition registry.resolve + cached + inspect_indexed_checkpoint
    resolved = registry.resolve(str(EXLR8_ROOT), recipes=(ERGO_RECIPE,))
    assert resolved.recipe is ERGO_RECIPE
    assert resolved.cached(Path("/tmp"))
    resolved.verify(Path("/tmp"))
    assert resolved.checkpoint.scale_compressed_device_bytes == {}

    indexed = inspect_indexed_checkpoint(EXLR8_ROOT)
    assert len(indexed.shards) == 65
    assert "tok_embeddings.weight" in indexed.tensors
    assert "output.weight" in indexed.tensors
    assert "layers.0.feed_forward.up.weight" in indexed.tensors
    assert "layers.1.feed_forward.gate_kernel" in indexed.tensors
    assert "layers.63.feed_forward.expert_output_norm.scale" in indexed.tensors

    # 2. Frontend tokenizer + chat_template.jinja fallback SHA-256 verification
    cfg = ModelConfig.load(EXLR8_ROOT, draft_snapshot=DSPARK_ROOT)
    assert cfg.draft is not None and isinstance(cfg.draft, DSparkConfig)
    fe = prepare_frontend(EXLR8_ROOT, eos_token_ids=cfg.text["eos_token_id"])
    assert fe is not None
    if HAS_TFQ:
        assets = runtime_assets(EXLR8_ROOT)
        assert assets["tokenizer"]["sha256"] and assets["chat_template"]["sha256"]

    # 3. planning.fit on 8x RTX 4090 D 48 GB (ECC OFF = 47.45 GiB usable/GPU)
    gpus_4090d = tuple(
        planning.Gpu(i, "NVIDIA GeForce RTX 4090 D", f"GPU-{i:04d}", 48 << 30, int(47.45 * (1 << 30)), (8, 9))
        for i in range(8)
    )
    params = replace(
        ERGO_RECIPE.parameters,
        max_concurrency=8,
        speculation=replace(ERGO_RECIPE.parameters.speculation, draft_tokens=8),
    )
    plan_k2 = planning.fit(ERGO_RECIPE, resolved.checkpoint, gpus_4090d, parameters=params, reserve_bytes=0)
    assert plan_k2.world_size == 8
    assert plan_k2.pages * 128 >= 700_000, f"expected >=700k all-hot KV tokens for K2, got {plan_k2.pages * 128}"

    # 4. Per-layer 8-layer K3 hybrid also fits 100% in VRAM with >=512k KV!
    monkeypatch.setenv("FLARE_ERGO_EXLR8_K3_LAYERS", "1-4,60-63")
    resolved_hyb = registry.resolve(str(EXLR8_ROOT), recipes=(ERGO_RECIPE,))
    assert resolved_hyb.checkpoint.device_bytes > resolved.checkpoint.device_bytes
    plan_hyb = planning.fit(ERGO_RECIPE, resolved_hyb.checkpoint, gpus_4090d, parameters=params, reserve_bytes=0)
    assert plan_hyb.world_size == 8
    assert plan_hyb.pages * 128 >= 512_000, f"expected >=512k all-hot KV tokens for 8L-K3 hybrid, got {plan_hyb.pages * 128}"

    # 5. Per-layer 14-layer K3 hybrid (L1..7 + L57..63) also fits 100% in VRAM!
    monkeypatch.setenv("FLARE_ERGO_EXLR8_K3_LAYERS", "1-7,57-63")
    resolved_hyb14 = registry.resolve(str(EXLR8_ROOT), recipes=(ERGO_RECIPE,))
    assert resolved_hyb14.checkpoint.device_bytes > resolved_hyb.checkpoint.device_bytes
    plan_hyb14 = planning.fit(ERGO_RECIPE, resolved_hyb14.checkpoint, gpus_4090d, parameters=params, reserve_bytes=0)
    assert plan_hyb14.world_size == 8
    assert plan_hyb14.pages * 128 >= 300_000, f"expected >=300k all-hot KV tokens for 14L-K3 hybrid, got {plan_hyb14.pages * 128}"

    # 6. Verify declare_weights + declared_views classifies Exlr8RoutedExpertsWeights & Exlr8SharedExpertWeights cleanly
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views
    from hyperflare_recipes.recipes.ergo.exlr8_loader import (
        load_exlr8_layer_experts,
        load_exlr8_shared_expert,
        parse_exlr8_manifest,
    )
    m_k2 = parse_exlr8_manifest(EXLR8_ROOT, k3_layers="")
    sh0 = SimpleNamespace(rank=0, world_size=8)
    routed = load_exlr8_layer_experts(EXLR8_ROOT, m_k2, 1, shard=sh0, device=torch.device("cpu"), topology="ep8")
    shared = load_exlr8_shared_expert(EXLR8_ROOT, m_k2, 1, shard=sh0, device=torch.device("cpu"))
    decl = declare_weights({"routed": routed, "shared": shared}, components=("routed", "shared"))
    views = list(declared_views(decl))
    view_names = {v[0] for v in views}
    assert "routed.w_up" in view_names
    assert "routed.w_dn" in view_names
    assert "routed.suh_up" not in view_names and "routed.up_su_block" in view_names and "shared.svh_dn" in view_names
    assert "routed.out_norm" in view_names
    assert "shared.up_packed_tiles" in view_names
    assert "shared.down_packed_tiles" in view_names
