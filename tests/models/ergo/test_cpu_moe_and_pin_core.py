# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for Pandora Hybrid CPU-MoE, Improvement 2 overflow cfg, and Improvement 3 pinned core."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hyperflare_recipes.recipes.ergo.contract import register_elastic_expert_buffers
from hyperflare_recipes.recipes.ergo.ergo_exlr8_ep8_sm89 import (
    _resolve_cpu_moe_overflow_cfg,
    resolve_cpu_moe_promote_cfg,
)
from hyperflare_recipes.recipes.ergo.exlr8_loader import (
    Exlr8RoutedExpertsWeights,
    load_ergo_pin_file,
    load_ergo_sensitivity_table,
    resolve_exl3_pin_layout,
)


def test_pin_layout_unset_matches_stock_index_order():
    s2e, e2s, mask, freq = resolve_exl3_pin_layout(
        pin_data=None,
        layer_index=1,
        ep_rank=0,
        e_local=64,
        max_slots=48,
        min_slots=36,
    )
    assert s2e.tolist() == list(range(48))
    assert e2s[:48].tolist() == list(range(48))
    assert all(int(x) == -1 for x in e2s[48:])
    assert mask == 0
    assert int(freq.sum()) == 0


def test_pin_layout_ep4_mapping_fallback_and_warm_freq(tmp_path: Path):
    pin_doc = {
        "format": "ergo-pin-v1",
        "layers": {
            "1": [
                {"expert": 63, "count": 1000},
                {"expert": 5, "count": 500},
                {"expert": 127, "count": 900},  # belongs to rank 1
                {"expert": 12, "count": 250},
            ]
        },
    }
    pin_path = tmp_path / "pin.json"
    raw = json.dumps(pin_doc, sort_keys=True).encode("utf-8")
    pin_path.write_bytes(raw)
    loaded, sha = load_ergo_pin_file(pin_path)
    assert sha == hashlib.sha256(raw).hexdigest()

    # Fallback Hugh counts preferring expert 40 on rank 0
    fb_row = [1] * 256
    fb_row[40] = 5000
    fallback = {"counts_all": [fb_row]}

    s2e, e2s, mask, freq = resolve_exl3_pin_layout(
        pin_data=loaded,
        layer_index=1,
        ep_rank=0,
        e_local=64,
        max_slots=48,
        min_slots=36,
        fallback_counts=fallback,
    )
    assert s2e[:4].tolist() == [63, 5, 12, 40]
    assert int(e2s[63]) == 0
    assert int(e2s[5]) == 1
    assert int(e2s[12]) == 2
    assert int(e2s[40]) == 3
    assert len(set(s2e.tolist())) == 48
    assert mask == (1 << 36) - 1
    assert int(freq[63]) == 64
    assert int(freq[5]) > int(freq[12]) > 0

    # Rank 1 owns global experts 64..127 -> global 127 is local 63
    s2e_r1, e2s_r1, mask_r1, _ = resolve_exl3_pin_layout(
        pin_data=loaded,
        layer_index=1,
        ep_rank=1,
        e_local=64,
        max_slots=48,
        min_slots=36,
    )
    assert int(s2e_r1[0]) == 63
    assert int(e2s_r1[63]) == 0
    assert mask_r1 == (1 << 36) - 1


def test_reset_lru_for_export_preserves_pinned_startup_state():
    init_s2e = tuple(reversed(range(48)))
    init_freq = tuple(10 + (i % 50) for i in range(64))
    ex = Exlr8RoutedExpertsWeights(
        layer_index=1,
        num_global_experts=256,
        num_local_experts=64,
        max_slots=48,
        hidden=128,
        inter=128,
        local_inter=128,
        local_halves=1,
        topology_mode="ep",
        ep_size=4,
        tp_size=1,
        ep_rank=0,
        tp_rank=0,
        local_experts=tuple(range(64)),
        half_indices=((0,),) * 64,
        bits=2,
        up_slot_bytes=64,
        down_slot_bytes=64,
        w_up=torch.zeros((48, 64), dtype=torch.uint8),
        w_dn=torch.zeros((48, 64), dtype=torch.uint8),
        up_bits=None,
        down_bits=None,
        up_offsets=None,
        down_offsets=None,
        signs_in=None,
        signs_out=None,
        up_su_block=None,
        down_sv_block=None,
        suh_up=None,
        svh_up=torch.zeros((64, 128), dtype=torch.float16),
        suh_dn=torch.zeros((64, 128), dtype=torch.float16),
        svh_dn=torch.zeros((64, 128), dtype=torch.float16),
        out_norm=torch.zeros((64, 128), dtype=torch.float32),
        global_to_local=torch.arange(256, dtype=torch.int32),
        elastic_min_slots=36,
        host_w_up=torch.zeros((64, 64), dtype=torch.uint8),
        host_w_dn=torch.zeros((64, 64), dtype=torch.uint8),
        expert_to_slot=torch.full((64,), -1, dtype=torch.int32),
        slot_to_expert=torch.zeros((48,), dtype=torch.int32),
        slot_stamp=torch.zeros((48,), dtype=torch.int64),
        active_slots=torch.tensor([36], dtype=torch.int32),
        lru_clock=torch.tensor([99], dtype=torch.int64),
        freq_table=torch.zeros((64,), dtype=torch.int16),
        pinned_mask=torch.tensor([(1 << 36) - 1], dtype=torch.int64),
        initial_slot_to_expert=init_s2e,
        initial_freq_seed=init_freq,
    )
    ex.reset_lru_for_export()
    assert tuple(ex.slot_to_expert.tolist()) == init_s2e
    for slot, le in enumerate(init_s2e):
        assert int(ex.expert_to_slot[le]) == slot
    assert int(ex.active_slots[0]) == 48
    assert tuple(ex.freq_table.tolist()) == init_freq


def test_sensitivity_table_json_and_binary_roundtrip(tmp_path: Path):
    src = np.zeros((63, 256), dtype=np.float32)
    src[0, 3] = 0.42
    src[62, 255] = 1.25
    bin_p = tmp_path / "sens.bin"
    bin_p.write_bytes(src.tobytes())
    arr_bin, sha_bin = load_ergo_sensitivity_table(bin_p)
    assert sha_bin == hashlib.sha256(src.tobytes()).hexdigest()
    assert np.allclose(arr_bin, src)

    json_p = tmp_path / "sens.json"
    json_p.write_text(
        json.dumps({"layers": {"1": src[0].tolist(), "63": src[62].tolist()}}),
        encoding="utf-8",
    )
    arr_json, _ = load_ergo_sensitivity_table(json_p)
    assert np.allclose(arr_json, src)


def test_overflow_cfg_defaults_off_and_honors_env(monkeypatch: pytest.MonkeyPatch):
    for k in (
        "FLARE_ERGO_CPU_MOE_OVERFLOW",
        "FLARE_ERGO_CPU_MOE_OVERFLOW_MAX",
        "FLARE_ERGO_CPU_MOE_A_CPU",
    ):
        monkeypatch.delenv(k, raising=False)
    ovf_max, a_gpu, b_gpu, a_cpu, b_cpu, sync_us = _resolve_cpu_moe_overflow_cfg()
    assert ovf_max == 0
    assert a_gpu > 0 and b_gpu > 0 and a_cpu >= 55.0 and b_cpu > 0 and sync_us >= 15.0

    monkeypatch.setenv("FLARE_ERGO_CPU_MOE_OVERFLOW", "1")
    monkeypatch.setenv("FLARE_ERGO_CPU_MOE_OVERFLOW_MAX", "3")
    monkeypatch.setenv("FLARE_ERGO_CPU_MOE_A_CPU", "54.8")
    ovf_max2, _, _, a_cpu2, _, _ = _resolve_cpu_moe_overflow_cfg()
    assert ovf_max2 == 3
    assert abs(a_cpu2 - 54.8) < 1e-6


def test_promote_cfg_caps_h2d_under_hybrid_m1(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("FLARE_ERGO_CPU_MOE_MAX_PROMOTE", raising=False)
    monkeypatch.delenv("FLARE_ERGO_CPU_MOE_ADMIT_THRESHOLD", raising=False)
    mp, ad = resolve_cpu_moe_promote_cfg(4, 2)
    assert mp == 1 and ad == 8
    monkeypatch.setenv("FLARE_ERGO_CPU_MOE_MAX_PROMOTE", "0")
    monkeypatch.setenv("FLARE_ERGO_CPU_MOE_ADMIT_THRESHOLD", "12")
    mp2, ad2 = resolve_cpu_moe_promote_cfg(4, 2)
    assert mp2 == 0 and ad2 == 12


def test_contract_exports_freq_table_as_helios_safe_uint8_c0():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.ergo.weights import MoEFeedForwardWeights

    ex = Exlr8RoutedExpertsWeights(
        layer_index=1,
        num_global_experts=256,
        num_local_experts=64,
        max_slots=48,
        hidden=128,
        inter=128,
        local_inter=128,
        local_halves=1,
        topology_mode="ep",
        ep_size=4,
        tp_size=1,
        ep_rank=0,
        tp_rank=0,
        local_experts=tuple(range(64)),
        half_indices=((0,),) * 64,
        bits=2,
        up_slot_bytes=64,
        down_slot_bytes=64,
        w_up=torch.zeros((48, 64), dtype=torch.uint8),
        w_dn=torch.zeros((48, 64), dtype=torch.uint8),
        up_bits=None,
        down_bits=None,
        up_offsets=None,
        down_offsets=None,
        signs_in=None,
        signs_out=None,
        up_su_block=None,
        down_sv_block=None,
        suh_up=None,
        svh_up=torch.zeros((64, 128), dtype=torch.float16),
        suh_dn=torch.zeros((64, 128), dtype=torch.float16),
        svh_dn=torch.zeros((64, 128), dtype=torch.float16),
        out_norm=torch.zeros((64, 128), dtype=torch.float32),
        global_to_local=torch.arange(256, dtype=torch.int32),
        elastic_min_slots=36,
        host_w_up=torch.zeros((64, 64), dtype=torch.uint8),
        host_w_dn=torch.zeros((64, 64), dtype=torch.uint8),
        expert_to_slot=torch.zeros((64,), dtype=torch.int32),
        slot_to_expert=torch.zeros((48,), dtype=torch.int32),
        slot_stamp=torch.zeros((48,), dtype=torch.int64),
        active_slots=torch.tensor([48], dtype=torch.int32),
        freq_table=torch.zeros((64,), dtype=torch.int16),
        pinned_mask=torch.tensor([0], dtype=torch.int64),
    )
    ffn = MoEFeedForwardWeights(
        router=torch.zeros((1,), dtype=torch.float32),
        router_bias=None,
        experts=ex,
        expert_output_norm=None,
        shared_up=None,
        shared_down=None,
        shared_output_norm=None,
    )
    fake_weights = SimpleNamespace(
        elastic_min_slots=36,
        layers=(SimpleNamespace(feed_forward=SimpleNamespace()), SimpleNamespace(feed_forward=ffn)),
        route_log_table=torch.zeros((63, 256), dtype=torch.int32),
        sensitivity_table=torch.zeros((63, 256), dtype=torch.float32),
    )
    bufs: dict = {}
    register_elastic_expert_buffers(bufs, fake_weights)
    assert bufs["elastic.L1.freq_table"].dtype == torch.uint8
    assert bufs["elastic.L1.freq_table"].nbytes == 64 * 2
    assert bufs["elastic.L1.pinned_mask"].dtype == torch.int64
    assert bufs["ergo.route_log_counts"].dtype == torch.int32
    assert bufs["ergo.cpu_moe_sensitivity"].dtype == torch.float32


def test_elastic_contract_supports_per_layer_k4_slot_bytes_override():
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.ergo.contract import elastic_expert_cache_contract
    from hyperflare_recipes.recipes.ergo.weights import MoEFeedForwardWeights

    def _make_layer(layer_idx: int, up_sb: int, dn_sb: int, bits_up: int):
        ex = Exlr8RoutedExpertsWeights(
            layer_index=layer_idx,
            num_global_experts=256,
            num_local_experts=64,
            max_slots=48,
            hidden=8192,
            inter=4096,
            local_inter=4096,
            local_halves=32,
            topology_mode="ep8",
            ep_size=4,
            tp_size=1,
            ep_rank=0,
            tp_rank=0,
            local_experts=tuple(range(64)),
            half_indices=((0,),) * 64,
            bits=bits_up,
            bits_up=bits_up,
            bits_dn=3,
            up_slot_bytes=up_sb,
            down_slot_bytes=dn_sb,
            w_up=torch.zeros((1,), dtype=torch.uint8),
            w_dn=torch.zeros((1,), dtype=torch.uint8),
            up_bits=None,
            down_bits=None,
            up_offsets=None,
            down_offsets=None,
            signs_in=None,
            signs_out=None,
            up_su_block=None,
            down_sv_block=None,
            suh_up=None,
            svh_up=torch.zeros((1,), dtype=torch.float16),
            suh_dn=torch.zeros((1,), dtype=torch.float16),
            svh_dn=torch.zeros((1,), dtype=torch.float16),
            out_norm=torch.zeros((1,), dtype=torch.float32),
            global_to_local=torch.arange(256, dtype=torch.int32),
            elastic_min_slots=36,
            host_w_up=torch.zeros((1,), dtype=torch.uint8),
            host_w_dn=torch.zeros((1,), dtype=torch.uint8),
            expert_to_slot=torch.zeros((64,), dtype=torch.int32),
            slot_to_expert=torch.zeros((48,), dtype=torch.int32),
            slot_stamp=torch.zeros((48,), dtype=torch.int64),
            active_slots=torch.tensor([48], dtype=torch.int32),
        )
        return SimpleNamespace(
            feed_forward=MoEFeedForwardWeights(
                router=torch.zeros((1,), dtype=torch.float32),
                router_bias=None,
                experts=ex,
                expert_output_norm=None,
                shared_up=None,
                shared_down=None,
                shared_output_norm=None,
            )
        )

    w13_k2 = 8 << 20
    w13_k4 = 16 << 20
    w2_k3 = 12 << 20
    layers = [SimpleNamespace(feed_forward=SimpleNamespace())]
    for li in range(1, 7):
        layers.append(_make_layer(li, w13_k4 if li == 5 else w13_k2, w2_k3, 4 if li == 5 else 2))
    fake_weights = SimpleNamespace(elastic_min_slots=36, layers=tuple(layers))
    c = elastic_expert_cache_contract(fake_weights, validate_vmm_alignment=True)
    assert c["w13_bytes_per_slot"] == w13_k2
    assert c["w2_bytes_per_slot"] == w2_k3
    assert c["layer_w13_bytes_per_slot"] == {"5": w13_k4}
    assert "layer_w2_bytes_per_slot" not in c

