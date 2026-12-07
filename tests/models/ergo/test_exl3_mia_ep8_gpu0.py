# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GPU-0 End-to-End Parity, Contract, and Elastic VMM v2 Gate for Mia-AiLab Ergo-1.1T-EXL3 Wave 2 (EP8)."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89 import (
    ERGO_RMS_EPS,
    ERGO_ROUTED_SCALE,
    decode_tiles_gpu,
    default_prefill_r_cap,
)
from hyperflare_recipes.recipes.ergo.bootstrap import ErgoParameters, PreparationConfig
from hyperflare_recipes.recipes.ergo.config import ModelConfig
from hyperflare_recipes.recipes.ergo.contract import (
    elastic_expert_cache_contract,
    register_elastic_expert_buffers,
)
from hyperflare_recipes.recipes.ergo.ergo_exlr8_ep8_sm89 import (
    PreparedExlr8Ep8RoutedExperts,
    resolve_exl3_ep8_k_spare,
    resolve_exlr8_plan,
)
from hyperflare_recipes.recipes.ergo.ergo_tfq5_ep8_sm89 import ep8_ce_prefetch_join
from hyperflare_recipes.recipes.ergo.exlr8_loader import (
    EXL3_MCG_CODEBOOK_ID,
    EXL3_MCG_CODEBOOK_NAME,
    is_exl3_mcg_snapshot,
    load_exl3_mcg_layer_experts,
    resolve_exl3_elastic_slots,
    resolve_exl3_stage_slots,
)
from hyperflare_recipes.recipes.ergo.frontend import runtime_assets
from hyperflare_recipes.recipes.ergo.recipe import RECIPE, _inspect_replacement
from hyperflare_recipes.recipes.ergo.weights import (
    AttentionWeights,
    LayerWeights,
    MoEFeedForwardWeights,
    residual_coefficients,
)

def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    return Path(raw) if raw else None


MIA_SNAPSHOT = _env_path("ERGO_MIA_EXL3_MODEL_DIR")
CHAT_TEMPLATE_FALLBACK = _env_path("FLARE_ERGO_CHAT_TEMPLATE")
HAS_MIA = MIA_SNAPSHOT is not None and MIA_SNAPSHOT.is_dir()


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _hadamard128(device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(128.0)


def _fwht128_blocks(x: torch.Tensor, h128: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    return (x.reshape(-1, 128) @ h128).reshape(orig_shape)


def _load_real_mia_out_norm(snapshot: Path, layer_idx: int, ep_rank: int, device: torch.device) -> torch.Tensor:
    from safetensors import safe_open

    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    key = f"layers.{layer_idx}.feed_forward.expert_output_norm.scale"
    shard = index["weight_map"][key]
    with safe_open(str(snapshot / shard), framework="pt", device="cpu") as sf:
        full = sf.get_tensor(key)
    lo = ep_rank * 32
    return full[lo : lo + 32].to(dtype=torch.float32, device=device).contiguous()


def _dequant_real_mia_expert_ref(
    snapshot: Path,
    layer_idx: int,
    global_e: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from safetensors import safe_open

    path = snapshot / f"model-experts-{layer_idx:02d}.safetensors"
    pref = f"model.layers.{layer_idx}.mlp.experts.{global_e}"
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        up_tr = sf.get_tensor(f"{pref}.up_proj.trellis").to(device)
        up_suh = sf.get_tensor(f"{pref}.up_proj.suh").to(device=device, dtype=torch.float32)
        up_svh = sf.get_tensor(f"{pref}.up_proj.svh").to(device=device, dtype=torch.float32)
        dn_tr = sf.get_tensor(f"{pref}.down_proj.trellis").to(device)
        dn_suh = sf.get_tensor(f"{pref}.down_proj.suh").to(device=device, dtype=torch.float32)
        dn_svh = sf.get_tensor(f"{pref}.down_proj.svh").to(device=device, dtype=torch.float32)

    def _dec(tr, bits):
        k16, n16, _ = tr.shape
        t_u32 = tr.contiguous().view(torch.int32).reshape(k16 * n16, 8 * bits)
        t_f16, _, _ = decode_tiles_gpu(t_u32, bits, codebook="mcg")
        return t_f16.reshape(k16, n16, 16, 16).permute(0, 3, 1, 2).reshape(k16 * 16, n16 * 16).float()

    return _dec(up_tr, 2), up_suh, up_svh, _dec(dn_tr, 3), dn_suh, dn_svh


def _ref_mia_moe_forward(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    experts_ref: dict[int, tuple[torch.Tensor, ...]],
    out_norm: torch.Tensor,
    h128: torch.Tensor,
    *,
    eps: float = ERGO_RMS_EPS,
) -> torch.Tensor:
    T, H = hidden.shape
    out = torch.zeros((T, H), dtype=torch.float32, device=hidden.device)
    x_f32 = hidden.float()
    ids_cpu = topk_ids.cpu().tolist()
    wts_f32 = topk_weights.float()

    by_e: dict[int, list[tuple[int, int]]] = {}
    for t in range(T):
        for k, g in enumerate(ids_cpu[t]):
            if g in experts_ref:
                by_e.setdefault(g, []).append((t, k))

    for g, pairs in by_e.items():
        up_hat, up_suh, up_svh, dn_hat, dn_suh, dn_svh = experts_ref[g]
        tok_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=hidden.device)
        k_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=hidden.device)
        xg = x_f32[tok_idx]
        x_rot = _fwht128_blocks(xg * up_suh, h128)
        up_pre = x_rot @ up_hat
        up_out = _fwht128_blocks(up_pre, h128) * up_svh
        act = torch.relu(up_out).square()
        act_rot = _fwht128_blocks(act * dn_suh, h128)
        dn_pre = act_rot @ dn_hat
        dn_out = _fwht128_blocks(dn_pre, h128) * dn_svh
        rms = torch.rsqrt(dn_out.square().mean(dim=-1, keepdim=True) + eps)
        normed = (dn_out * rms * out_norm[g]).to(torch.bfloat16).float()
        w = wts_f32[tok_idx, k_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, normed * w)
    return out.to(torch.bfloat16)


def _load_real_mia_layer_weights(layer_idx: int, cfg: ModelConfig, dev: torch.device, shard, *, max_slots: int = 30):
    from safetensors import safe_open
    from hyperflare_recipes.recipes.ergo.row_fp8_sm89 import RowFP8Weight

    index = json.loads((MIA_SNAPSHOT / "model.safetensors.index.json").read_text())["weight_map"]
    open_cache: dict[str, object] = {}

    def _get(key: str):
        fname = index[key]
        sf = open_cache.get(fname)
        if sf is None:
            sf = safe_open(str(MIA_SNAPSHOT / fname), framework="pt", device="cpu")
            open_cache[fname] = sf
        return sf

    pfx = f"layers.{layer_idx}"
    a = cfg.attention(layer_idx)
    dim = a.key_dim
    q0, q1 = shard.partition(a.heads)
    k0, k1 = shard.replicated_partition(a.kv_heads)
    q_total = a.heads * dim
    kv_total = a.kv_heads * dim

    wqkv_s = _get(f"{pfx}.attention.wqkv.weight").get_slice(f"{pfx}.attention.wqkv.weight")
    wqkv_cpu = torch.cat((
        wqkv_s[q0 * dim : q1 * dim, :],
        wqkv_s[q_total + k0 * dim : q_total + k1 * dim, :],
        wqkv_s[q_total + kv_total + k0 * dim : q_total + kv_total + k1 * dim, :],
    ), dim=0)
    wo_s = _get(f"{pfx}.attention.wo.weight").get_slice(f"{pfx}.attention.wo.weight")
    wo_cpu = wo_s[:, q0 * dim : q1 * dim]

    attn = AttentionWeights(
        wqkv=RowFP8Weight.from_bf16(wqkv_cpu.contiguous().to(dev)),
        wo=RowFP8Weight.from_bf16(wo_cpu.contiguous().to(dev)),
        q_norm=_get(f"{pfx}.attention.q_norm.weight").get_tensor(f"{pfx}.attention.q_norm.weight").float().to(dev),
        k_norm=_get(f"{pfx}.attention.k_norm.weight").get_tensor(f"{pfx}.attention.k_norm.weight").float().to(dev),
    )

    gate_raw = _get(f"{pfx}.feed_forward.gate_kernel").get_tensor(f"{pfx}.feed_forward.gate_kernel")
    router_t = gate_raw.t().contiguous().to(dev)
    router_bias = _get(f"{pfx}.feed_forward.router_bias").get_tensor(f"{pfx}.feed_forward.router_bias").float().to(dev)

    s0, s1 = shard.partition(cfg.shared_intermediate_size, alignment=64)
    sh_up_s = _get(f"{pfx}.feed_forward.shared_up_proj").get_slice(f"{pfx}.feed_forward.shared_up_proj")
    sh_dn_s = _get(f"{pfx}.feed_forward.shared_down_proj").get_slice(f"{pfx}.feed_forward.shared_down_proj")
    shared_up = RowFP8Weight.from_bf16(sh_up_s[:, s0:s1].t().contiguous().to(dev))
    shared_down = RowFP8Weight.from_bf16(sh_dn_s[s0:s1, :].t().contiguous().to(dev))
    shared_out_norm = _get(f"{pfx}.feed_forward.shared_expert_output_norm.scale").get_tensor(
        f"{pfx}.feed_forward.shared_expert_output_norm.scale"
    ).float().to(dev)

    e_local = cfg.num_experts // shard.world_size
    eon_s = _get(f"{pfx}.feed_forward.expert_output_norm.scale").get_slice(f"{pfx}.feed_forward.expert_output_norm.scale")
    eon_local = eon_s[shard.rank * e_local : (shard.rank + 1) * e_local, :].float().contiguous().to(dev)

    experts = load_exl3_mcg_layer_experts(
        MIA_SNAPSHOT,
        layer_idx,
        cfg,
        shard=shard,
        device=dev,
        max_slots=max_slots,
        elastic_min_slots=12,
        out_norm_local=eon_local,
        core_storage=None,
        host_arena=None,
    )
    ffn = MoEFeedForwardWeights(
        router=router_t,
        router_bias=router_bias,
        experts=experts,
        expert_output_norm=eon_local,
        shared_up=shared_up,
        shared_down=shared_down,
        shared_output_norm=shared_out_norm,
    )
    pa_b, pa_r = residual_coefficients(_get(f"{pfx}.post_attention_residual.scale").get_tensor(f"{pfx}.post_attention_residual.scale").to(dev))
    pf_b, pf_r = residual_coefficients(_get(f"{pfx}.post_ffn_residual.scale").get_tensor(f"{pfx}.post_ffn_residual.scale").to(dev))
    lw = LayerWeights(
        attention=attn,
        feed_forward=ffn,
        attention_norm=_get(f"{pfx}.attention_norm.weight").get_tensor(f"{pfx}.attention_norm.weight").float().to(dev),
        post_attention_norm=_get(f"{pfx}.post_attention_norm.weight").get_tensor(f"{pfx}.post_attention_norm.weight").float().to(dev),
        post_attention_branch_coef=pa_b.float().to(dev),
        post_attention_residual_coef=pa_r.float().to(dev),
        ffn_norm=_get(f"{pfx}.ffn_norm.weight").get_tensor(f"{pfx}.ffn_norm.weight").float().to(dev),
        post_ffn_norm=_get(f"{pfx}.post_ffn_norm.weight").get_tensor(f"{pfx}.post_ffn_norm.weight").float().to(dev),
        post_ffn_branch_coef=pf_b.float().to(dev),
        post_ffn_residual_coef=pf_r.float().to(dev),
    )
    open_cache.clear()
    return lw


class _TwoLayerElastic2MBForward:
    """Top-level picklable callable for real ignition aot_forward(fullgraph=True) + CUDAGraph."""

    def __init__(self, l2, l3, aux_proj, res_buf, hid_buf, meta, stage_bytes, r_out, h_out, a_out):
        self.l2 = l2
        self.l3 = l3
        self.aux_proj = aux_proj
        self.res_buf = res_buf
        self.hid_buf = hid_buf
        self.meta = meta
        self.stage_bytes = int(stage_bytes)
        self.r_out = r_out
        self.h_out = h_out
        self.a_out = a_out

    def __call__(self):
        dyn_stage = torch.empty((self.stage_bytes,), dtype=torch.uint8, device=self.res_buf.device)
        r0 = self.res_buf.clone()
        r1, h1, _, carry = self.l2(
            r0, self.hid_buf, self.meta, carry=None, next_layer=self.l3,
            accum_d2d_freq=True, run_d2d_install=True, ep8_stage_buf=dyn_stage,
        )
        aux = self.aux_proj(r1.to(torch.bfloat16)).float()
        r2, h2, _, _ = self.l3(
            r1, h1, self.meta, carry=carry, next_layer=None,
            accum_d2d_freq=True, run_d2d_install=True, ep8_stage_buf=dyn_stage,
        )
        self.r_out.copy_(r2)
        self.h_out.copy_(h2)
        self.a_out.copy_(aux)


@pytest.mark.skipif(not HAS_MIA, reason="Set ERGO_MIA_EXL3_MODEL_DIR to a Mia-AiLab EXL3 checkpoint directory")
def test_mia_exl3_config_recipe_and_contract(monkeypatch):
    for var in (
        "FLARE_ERGO_EXL3_HOT_SLOTS", "FLARE_ERGO_EXL3_MIN_SLOTS",
        "FLARE_ERGO_EP8_MAX_SLOTS", "FLARE_ERGO_EP8_MIN_SLOTS",
        "FLARE_ERGO_EXL3_STAGE_SLOTS", "FLARE_ERGO_EP8_K_SPARE",
    ):
        monkeypatch.delenv(var, raising=False)

    assert is_exl3_mcg_snapshot(MIA_SNAPSHOT)
    cfg = ModelConfig.load(MIA_SNAPSHOT)
    assert cfg.expert_quantization == "exl3"
    assert cfg.num_experts == 256
    assert cfg.layers == 64
    assert cfg.hidden == 8192
    assert cfg.moe_intermediate_size == 4096

    if CHAT_TEMPLATE_FALLBACK is not None and CHAT_TEMPLATE_FALLBACK.is_file():
        monkeypatch.setenv("FLARE_ERGO_CHAT_TEMPLATE", str(CHAT_TEMPLATE_FALLBACK))
    has_chat_tmpl = (
        (MIA_SNAPSHOT / "chat_template.jinja").is_file()
        or (CHAT_TEMPLATE_FALLBACK is not None and CHAT_TEMPLATE_FALLBACK.is_file())
        or (MIA_SNAPSHOT.parent / "Ergo-TFQ-Balanced" / "chat_template.jinja").is_file()
    )
    if has_chat_tmpl:
        assets = runtime_assets(MIA_SNAPSHOT)
        assert "tokenizer" in assets
        assert "chat_template" in assets

    # Wave 2 defaults: S = 30 <-> 12, k_spare = 0, dynamic 21-slot stage_buf (420 MiB)
    max_slots, min_slots = resolve_exl3_elastic_slots(
        num_local_experts=32,
        up_slot_bytes=8 << 20,
        down_slot_bytes=12 << 20,
    )
    assert (max_slots, min_slots) == (30, 12)
    assert resolve_exl3_ep8_k_spare(30) == 0
    assert resolve_exl3_stage_slots(num_local_experts=32, max_slots=30, min_slots=12) == 21
    assert default_prefill_r_cap(4096, 8) == 12288

    # Wave 2 dispatch plans (M-06): T<=9 ksplit_up=8, 10..64 dec_fp16, 65..128 dec_fp8 ksplit=(2,2)
    p9 = resolve_exlr8_plan(9, 2, bits_up=2, bits_dn=3, codebook="mcg")
    assert p9["mode"] == "dec_fp16" and p9["ksplit_up"] == 8 and p9["ksplit_dn"] == 4
    p16 = resolve_exlr8_plan(16, 2, bits_up=2, bits_dn=3, codebook="mcg")
    assert p16["mode"] == "dec_fp16"
    p64 = resolve_exlr8_plan(64, 2, bits_up=2, bits_dn=3, codebook="mcg")
    assert p64["mode"] == "dec_fp16"
    p128 = resolve_exlr8_plan(128, 2, bits_up=2, bits_dn=3, codebook="mcg")
    assert p128["mode"] == "dec_fp8" and p128["ksplit_up"] == 2 and p128["ksplit_dn"] == 2
    assert resolve_exlr8_plan(4096, 2, bits_up=2, bits_dn=3, codebook="mcg")["mode"] == "prefill_f32acc"

    # Silicon Override #1: budget=28 -> exact 94-graph catalog (restores (1,4,4), upgrades (8,5,25)->(8,5,36), NO B1 W5/W6)
    import dataclasses
    params = dataclasses.replace(
        RECIPE.parameters,
        max_concurrency=32,
        prefill_chunk=8192,
        speculation=dataclasses.replace(RECIPE.parameters.speculation, graph_budget=28, mtp_only=True),
    )
    pc = PreparationConfig(
        devices=(0, 1, 2, 3, 4, 5, 6, 7),
        draft_checkpoint=os.environ.get("FLARE_ERGO_DRAFT_SNAPSHOT", "").strip() or "Ergo-dspark",
        parameters=params,
    )
    shapes = pc.speculative_round_shapes
    assert (1, 4, 4) in shapes
    assert (8, 5, 36) in shapes
    assert (8, 5, 25) not in shapes
    assert (1, 5, 5) not in shapes and (1, 6, 6) not in shapes
    assert (2, 5, 7) in shapes and (4, 5, 13) in shapes and (16, 4, 47) in shapes

    base_ckpt = RECIPE.checkpoints[-1]
    inspected = _inspect_replacement(MIA_SNAPSHOT, base_ckpt)
    assert inspected is not None
    per_gpu_floor_gib = (inspected.device_bytes / 8) / (1 << 30)
    assert 15.0 < per_gpu_floor_gib < 26.0
    assert inspected.mapped_host_bytes >= 63 * 256 * (20 << 20)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAS_MIA,
    reason="Requires CUDA GPU and ERGO_MIA_EXL3_MODEL_DIR",
)
def test_mia_exl3_wave2_m05_m03_e11_and_cudagraph():
    """Verify M-05 single-copy k_spare=0, M-03 uncapped post-grow refill, E-11 21-slot S=12 0-overflow,
    and S=30 -> 12 -> 30 CUDA Graph + torch.compile(fullgraph=True)."""
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(42)

    cfg = ModelConfig.load(MIA_SNAPSHOT)
    shard = SimpleNamespace(rank=0, world_size=8)
    out_norm = _load_real_mia_out_norm(MIA_SNAPSHOT, layer_idx=1, ep_rank=0, device=device)

    ex = load_exl3_mcg_layer_experts(
        MIA_SNAPSHOT, 1, cfg, shard=shard, device=device,
        max_slots=30, elastic_min_slots=12, out_norm_local=out_norm,
        core_storage=None, host_arena=None,
    )
    assert ex.w_up.shape == (30, 8 << 20)
    assert ex.w_dn.shape == (30, 12 << 20)

    # 1. Verify elastic_expert_cache_contract for S=30<->12
    fake_weights = SimpleNamespace(
        elastic_min_slots=12,
        layers=[
            SimpleNamespace(feed_forward=SimpleNamespace()),
            SimpleNamespace(
                feed_forward=MoEFeedForwardWeights(
                    router=torch.empty(0), router_bias=torch.empty(0),
                    experts=ex, expert_output_norm=out_norm,
                    shared_up=torch.empty(0), shared_down=torch.empty(0), shared_output_norm=torch.empty(0),
                )
            ),
        ],
    )
    c = elastic_expert_cache_contract(fake_weights)
    assert c["num_experts"] == 32 and c["max_slots"] == 30 and c["min_slots"] == 12
    assert c["w13_bytes_per_slot"] == (8 << 20) and c["w2_bytes_per_slot"] == (12 << 20) and len(c["bands"]) == 18
    reg = {}
    register_elastic_expert_buffers(reg, fake_weights)
    assert any("vram_w13" in k for k in reg) and any("vram_w2" in k for k in reg)

    h128 = _hadamard128(device)
    test_experts = [0, 3, 11, 12, 24, 29, 30, 31]
    experts_ref = {g: _dequant_real_mia_expert_ref(MIA_SNAPSHOT, 1, g, device) for g in test_experts}

    # 2. M-05 Single-Copy Promotion (k_spare=0) parity & immediate slot commit BEFORE MoE!
    T_dec = 9
    x_dec = torch.randn((T_dec, 8192), dtype=torch.bfloat16, device=device) * 0.5
    ids_dec = torch.tensor(
        [[test_experts[(t + k) % len(test_experts)] for k in range(8)] for t in range(T_dec)],
        dtype=torch.int32, device=device,
    )
    wts_dec = torch.softmax(torch.randn((T_dec, 8), device=device), dim=-1).to(torch.float32)
    valid_dec = torch.tensor([T_dec], dtype=torch.int32, device=device)
    ref_dec = _ref_mia_moe_forward(x_dec, ids_dec, wts_dec, experts_ref, out_norm, h128)

    prep_dec = PreparedExlr8Ep8RoutedExperts(x_dec, ex, out_norm, ids_dec, eps=ERGO_RMS_EPS)
    assert prep_dec.k_spare == 0
    assert prep_dec.eff_ksplit_up == 8 and prep_dec.eff_ksplit_dn == 4

    # Seed resident slots 0..29 with born=0 so min_tenure passes; experts 30 & 31 are cold (-1)!
    ex.reset_lru_for_export()
    ex.w_up.copy_(ex.host_w_up[:30])
    ex.w_dn.copy_(ex.host_w_dn[:30])
    ex.lfu_meta[0] = 10  # advance step_now past min_tenure=2
    assert int(ex.expert_to_slot[30].item()) == -1
    assert int(ex.expert_to_slot[31].item()) == -1

    # Step 1: expert 30 & 31 have s_counts=9 >= admit_threshold=2 -> M-05 immediately promotes hottest into unhit victim!
    for step in range(4):
        out_dec = prep_dec(x_dec, ids_dec, wts_dec, valid_dec)
        torch.cuda.synchronize()
        cos_d = _cosine(out_dec, ref_dec)
        assert cos_d >= 0.99999, f"M-05 step {step} cos={cos_d:.6f}"
    # Both 30 and 31 must now be resident in [0..29] with zero wasted spare slot!
    assert int(ex.expert_to_slot[30].item()) >= 0, "M-05 failed to promote expert 30!"
    assert int(ex.expert_to_slot[31].item()) >= 0, "M-05 failed to promote expert 31!"
    assert int((ex.slot_to_expert >= 0).sum().item()) == 30, "k_spare=0 must keep all 30/30 slots populated!"
    print(f"[M-05 Single-Copy k_spare=0] 4-step decode cos={cos_d:.6f}, resident=30/30, 30->slot {int(ex.expert_to_slot[30])}, 31->slot {int(ex.expert_to_slot[31])}")

    # 3. M-03 Post-Grow Uncapped Empty-Slot Refill!
    # Shrink 30 -> 12, run 1 step to clear slots 12..29, then grow 12 -> 30 and route 4 cold experts [12, 24, 30, 31]
    ex.active_slots.fill_(12)
    ex.w_up[12:].fill_(0x5A)
    ex.w_dn[12:].fill_(0xA5)
    out_sh = prep_dec(x_dec, ids_dec, wts_dec, valid_dec)
    torch.cuda.synchronize()
    assert _cosine(out_sh, ref_dec) >= 0.9999
    assert int((ex.slot_to_expert[12:] == -1).sum().item()) == 18

    # Grow 12 -> 30: slots 12..29 are empty! One decode step touching cold [12, 24, 29, 30, 31] must refill ALL of them in ONE step!
    ex.active_slots.fill_(30)
    cold_before = [e for e in test_experts if int(ex.expert_to_slot[e].item()) < 0]
    assert len(cold_before) >= 4, f"expected >=4 cold experts before grow refill, got {cold_before}"
    out_gr = prep_dec(x_dec, ids_dec, wts_dec, valid_dec)
    torch.cuda.synchronize()
    cos_gr = _cosine(out_gr, ref_dec)
    assert cos_gr >= 0.99999, f"M-03 post-grow single-step cos={cos_gr:.6f}"
    cold_after = [e for e in test_experts if int(ex.expert_to_slot[e].item()) < 0]
    assert len(cold_after) == 0, f"M-03 uncapped refill should promote ALL routed cold experts in 1 step, left: {cold_after}"
    print(f"[M-03 Post-Grow Uncapped Refill] {len(cold_before)} cold experts refilled in 1 step! cos={cos_gr:.6f}")

    # 4. E-11 21-Slot Dynamic stage_buf at S=12 -> ZERO slot==-1 misses!
    stage_buf_21 = torch.empty((21 * (20 << 20),), dtype=torch.uint8, device=device)
    T_cg = 512
    x_cg = torch.randn((T_cg, 8192), dtype=torch.bfloat16, device=device) * 0.5
    ids_cg = torch.tensor(
        [
            [test_experts[(t + 0) % len(test_experts)], test_experts[(t + 3) % len(test_experts)]]
            + [32 + ((t * 6 + k) % 224) for k in range(6)]
            for t in range(T_cg)
        ],
        dtype=torch.int32, device=device,
    )
    wts_cg = torch.softmax(torch.randn((T_cg, 8), device=device), dim=-1).to(torch.float32)
    valid_cg = torch.tensor([T_cg], dtype=torch.int32, device=device)
    ref_cg = _ref_mia_moe_forward(x_cg, ids_cg, wts_cg, experts_ref, out_norm, h128)
    prep_cg = PreparedExlr8Ep8RoutedExperts(x_cg, ex, out_norm, ids_cg, eps=ERGO_RMS_EPS)

    ex.active_slots.fill_(12)
    ex.w_up[12:].fill_(0x5A)
    ex.w_dn[12:].fill_(0xA5)
    pb, tk = prep_cg.start_dyn_prefetch_all(x_cg, stage_buf_21)
    ep8_ce_prefetch_join(x_cg, tk, stage_buf_21)
    all_e2s = pb[1024 : 1024 + 32].cpu().tolist()
    n_vram = sum(1 for v in all_e2s if v >= 0)
    n_stage = sum(1 for v in all_e2s if v <= -2)
    n_host = sum(1 for v in all_e2s if v == -1)
    assert n_vram == 12 and n_stage == 20 and n_host == 0, f"E-11 S=12 expect 12/20/0, got {n_vram}/{n_stage}/{n_host}"
    y_s12 = prep_cg.run_single_pass_all(x_cg, ids_cg, wts_cg, valid_cg, stage_buf=stage_buf_21, dyn_plan_buf=pb, accum_freq=True)
    prep_cg.run_d2d_install(y_s12, stage_buf=stage_buf_21, dyn_plan_buf=pb)
    torch.cuda.synchronize()
    cos_s12 = _cosine(y_s12, ref_cg)
    assert cos_s12 >= 0.999
    print(f"[E-11 21-Slot Dynamic stage_buf @ S=12] vram={n_vram} stage={n_stage} host_overflow={n_host} (ZERO!), cos={cos_s12:.6f}")

    # 5. CUDA Graph capture + Live Elastic Shrink/Grow (30 -> 12 -> 30) + torch.compile(fullgraph=True)
    ex.active_slots.fill_(30)
    ex.reset_lru_for_export()
    ex.w_up.copy_(ex.host_w_up[:30])
    ex.w_dn.copy_(ex.host_w_dn[:30])

    s_cap = torch.cuda.Stream(device=device)
    g_dec = torch.cuda.CUDAGraph()
    out_dec_g = torch.empty_like(x_dec)
    with torch.cuda.stream(s_cap):
        _ = prep_dec(x_dec, ids_dec, wts_dec, valid_dec)
    torch.cuda.synchronize()
    with torch.cuda.graph(g_dec, stream=s_cap):
        out_dec_g.copy_(prep_dec(x_dec, ids_dec, wts_dec, valid_dec))
    torch.cuda.synchronize()

    g_pf = torch.cuda.CUDAGraph()
    out_pf_g = torch.empty_like(x_cg)
    with torch.cuda.stream(s_cap):
        pb, tk = prep_cg.start_dyn_prefetch_all(x_cg, stage_buf_21)
        ep8_ce_prefetch_join(x_cg, tk, stage_buf_21)
        y_w = prep_cg.run_single_pass_all(x_cg, ids_cg, wts_cg, valid_cg, stage_buf=stage_buf_21, dyn_plan_buf=pb, accum_freq=True)
        prep_cg.run_d2d_install(y_w, stage_buf=stage_buf_21, dyn_plan_buf=pb)
    torch.cuda.synchronize()
    with torch.cuda.graph(g_pf, stream=s_cap):
        pb, tk = prep_cg.start_dyn_prefetch_all(x_cg, stage_buf_21)
        ep8_ce_prefetch_join(x_cg, tk, stage_buf_21)
        y_tmp = prep_cg.run_single_pass_all(x_cg, ids_cg, wts_cg, valid_cg, stage_buf=stage_buf_21, dyn_plan_buf=pb, accum_freq=True)
        prep_cg.run_d2d_install(y_tmp, stage_buf=stage_buf_21, dyn_plan_buf=pb)
        out_pf_g.copy_(y_tmp)
    torch.cuda.synchronize()

    g_dec.replay(); g_pf.replay(); torch.cuda.synchronize()
    assert _cosine(out_dec_g, ref_dec) >= 0.9999 and _cosine(out_pf_g, ref_cg) >= 0.999

    ex.active_slots.fill_(12); ex.w_up[12:].fill_(0x5A); ex.w_dn[12:].fill_(0xA5)
    for _ in range(3):
        g_dec.replay()
    g_pf.replay(); torch.cuda.synchronize()
    assert _cosine(out_dec_g, ref_dec) >= 0.9999 and _cosine(out_pf_g, ref_cg) >= 0.999

    ex.active_slots.fill_(30)
    g_pf.replay(); g_dec.replay(); torch.cuda.synchronize()
    assert _cosine(out_dec_g, ref_dec) >= 0.9999 and _cosine(out_pf_g, ref_cg) >= 0.999
    assert int((ex.slot_to_expert >= 0).sum().item()) == 30, "D2D install with k_spare=0 must fill 30/30 slots!"
    print("[CUDAGraph 30 -> 12 -> 30] PASS (30/30 slots restored!)")

    c_dec = torch.compile(lambda h, i, w, v: prep_dec(h, i, w, v), fullgraph=True)
    yc_dec = c_dec(x_dec, ids_dec, wts_dec, valid_dec)
    torch.cuda.synchronize()
    assert _cosine(yc_dec, ref_dec) >= 0.9999
    print("[torch.compile(fullgraph=True)] PASS")


@pytest.mark.skipif(
    not torch.cuda.is_available() or not HAS_MIA,
    reason="Requires CUDA GPU and ERGO_MIA_EXL3_MODEL_DIR",
)
def test_mia_exl3_wave2_e10_e04_e06_m10(monkeypatch):
    """Verify E-10 causal Half-A carry + dynamic 21-slot stage_buf + in-place residual (L2 SWA -> L3 Global),
    E-04 multi-row SWA commit, E-06 SWA 8-split decode, and M-10 zero-torch.cat [2, T, H] decode."""
    from b12x.preparation import PreparationSession
    from flashinfer.experimental.b12x.attention.paged_decode._tuning import (
        PagedDecodeQuery,
        default_config as pd_default_config,
    )
    from flashinfer.experimental.b12x.attention.paged_decode._sm89_paged_decode import (
        recommended_num_splits,
    )
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.ergo.attention import PreparedAttention
    from hyperflare_recipes.recipes.ergo.decoder import PreparedLayer
    from hyperflare_recipes.recipes.ergo.moe import PreparedMoE
    from hyperflare_recipes.recipes.ergo.row_fp8_sm89 import PreparedRowFP8Projection, RowFP8Weight
    from hyperflare_recipes.recipes.ergo.pool import ContinuationPool
    from ignition.preparation.aot import _save_compiled_function, aot_forward
    from ignition.preparation.device_binding import bind_device
    from ignition.preparation.forward_metadata import dumps, loads
    from ignition.preparation.scratch import ScratchArena
    from ignition.runtime_patches import apply as apply_runtime_patches
    apply_runtime_patches()

    dev = torch.device("cuda:0")
    cfg = ModelConfig.load(MIA_SNAPSHOT)
    shard = TensorParallelShard(rank=0, world_size=8)
    assert cfg.attention(2).window == 512 and cfg.attention(3).window < 0

    # --- E-06 SWA 8-split schedule verification ---
    q_swa = PagedDecodeQuery(
        kv_dtype="float8_e4m3fn",
        num_q_heads=8,
        num_kv_heads=1,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=1,
        max_q_per_req=9,
        window_left=511,
        causal=True,
        has_sinks=False,
        descale_layout="scalar",
        sm_count=114,
        tail_pages_per_request=0,
    )
    pd_cfg = pd_default_config(q_swa)
    rec_sp = recommended_num_splits(q_swa, 1, max_splits_cap=pd_cfg.max_splits, use_tc=True)
    assert pd_cfg.split_kv and pd_cfg.max_splits == 8 and rec_sp == 8, f"E-06 SWA expect 8 splits, got {pd_cfg}, rec={rec_sp}"
    print(f"[E-06 SWA 8-Split] max_splits={pd_cfg.max_splits} recommended={rec_sp} PASS")

    lw2 = _load_real_mia_layer_weights(2, cfg, dev, shard, max_slots=30)
    lw3 = _load_real_mia_layer_weights(3, cfg, dev, shard, max_slots=30)
    unit_scale = torch.ones((1,), dtype=torch.float32, device=dev)
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, device=dev, dtype=torch.float64) / cfg.head_dim))

    # --- M-10 Zero-torch.cat [2, T, H] Decode MoE verification (T=9, T=32) ---
    for T_m10 in (9, 32):
        h_ex = torch.empty((T_m10, cfg.hidden), dtype=torch.bfloat16, device=dev)
        meta_m = SimpleNamespace(live_counts=torch.tensor([T_m10, 1], dtype=torch.int32, device=dev))
        arena_m = ScratchArena(dev, overlap=False)
        moe_m = PreparedMoE(
            lw2.feed_forward, cfg, shard, h_ex, meta_m,
            runtime=None, route_runtime=None, coordinator=None, session=PreparationSession(),
            name=f"m10.t{T_m10}", workspace=arena_m, examples={}, unit_scale=unit_scale,
            overlap=False, two_mb=False,
        )
        arena_m.finalize()
        assert moe_m._shared_supports_out is True
        torch.manual_seed(200 + T_m10)
        h_in = torch.randn((T_m10, cfg.hidden), dtype=torch.bfloat16, device=dev) * 0.2
        rt_out, sh_out = moe_m(h_in, meta_m)
        moe_m._shared_supports_out = False
        rt_ref, sh_ref = moe_m(h_in, meta_m)
        torch.cuda.synchronize()
        cos_rt = _cosine(rt_out, rt_ref)
        cos_sh = _cosine(sh_out, sh_ref)
        assert cos_rt >= 0.99999 and cos_sh >= 0.99999, f"M-10 T={T_m10} cos_rt={cos_rt} cos_sh={cos_sh}"
        print(f"[M-10 Zero-Cat T={T_m10}] cos_rt={cos_rt:.6f} cos_sh={cos_sh:.6f} PASS")

    # --- E-04 Multi-Row SWA Prefill Commit verification (rows=4, T=1024) ---
    pool_e04 = ContinuationPool.allocate(cfg, shard, slots=8, pages=32, device=dev)
    T_mr, ROWS = 1024, 4
    src_mr = torch.empty((T_mr, cfg.hidden), dtype=torch.bfloat16, device=dev)
    lens_list = [120, 300, 520, 84]  # sum=1024, includes >512 wrap!
    starts_list = [0, 200, 400, 50]
    qsl = [0]
    pos_list, req_list = [], []
    for r, (st, ln) in enumerate(zip(starts_list, lens_list)):
        qsl.append(qsl[-1] + ln)
        pos_list.extend(range(st, st + ln))
        req_list.extend([r] * ln)
    meta_mr = SimpleNamespace(
        positions=torch.tensor(pos_list, dtype=torch.int32, device=dev),
        requests=torch.tensor(req_list, dtype=torch.int32, device=dev),
        state_rows=torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev),
        starts=torch.tensor(starts_list, dtype=torch.int32, device=dev),
        lengths=torch.tensor(lens_list, dtype=torch.int32, device=dev),
        query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=dev),
        page_table=torch.zeros((ROWS, 4), dtype=torch.int32, device=dev),
        token_page_table=torch.zeros((T_mr, 4), dtype=torch.int32, device=dev),
        window_pages=torch.zeros((ROWS, 5), dtype=torch.int32, device=dev),
    )
    arena_mr = ScratchArena(dev, overlap=False)
    att_mr = PreparedAttention(
        2, lw2.attention, cfg, shard, src_mr, meta_mr, pool_e04,
        mode="prefill", runtime=None, coordinator=None, session=PreparationSession(),
        name="e04.mr", workspace=arena_mr, examples={}, inv_freq=inv_freq, unit_scale=unit_scale,
    )
    arena_mr.finalize()
    torch.manual_seed(303)
    h_mr = torch.randn((T_mr, cfg.hidden), dtype=torch.bfloat16, device=dev) * 0.2
    pool_e04.backing.zero_()
    out_mr, _ = att_mr.forward_local(h_mr, meta_mr)
    torch.cuda.synchronize()
    kv_mr = pool_e04.cache(2, "key").clone()
    assert torch.isfinite(out_mr).all()
    # Verify all 4 request state rows received non-zero committed keys!
    for r in range(ROWS):
        row_norm = float(kv_mr[r].float().abs().max().item())
        assert row_norm > 0.0, f"E-04 state_row {r} got zero committed SWA KV!"
    print("[E-04 Multi-Row SWA Commit (rows=4)] ALL 4 state rows populated & finite PASS")

    # --- E-10 Causal Half-A Carry + E-11 Dynamic 21-slot stage_buf + aot_forward + CUDAGraph ---
    T = 4096
    MAX_PAGES = 72
    stage_bytes = 21 * (20 << 20)
    dyn_stage = torch.empty((stage_bytes,), dtype=torch.uint8, device=dev)
    pool = ContinuationPool.allocate(cfg, shard, slots=2, pages=MAX_PAGES, device=dev)

    def make_meta(start_val: int, live_val: int):
        positions = torch.arange(start_val, start_val + T, dtype=torch.int32, device=dev)
        if live_val < T:
            positions[live_val:] = -1
        pt_row = torch.arange(MAX_PAGES, dtype=torch.int32, device=dev).unsqueeze(0)
        return SimpleNamespace(
            live_counts=torch.tensor([live_val, 1], dtype=torch.int32, device=dev),
            positions=positions,
            state_rows=torch.tensor([0], dtype=torch.int32, device=dev),
            starts=torch.tensor([start_val], dtype=torch.int32, device=dev),
            lengths=torch.tensor([live_val], dtype=torch.int32, device=dev),
            query_start_loc=torch.tensor([0, live_val], dtype=torch.int32, device=dev),
            page_table=pt_row,
            token_page_table=pt_row.expand(T, MAX_PAGES).contiguous(),
            window_pages=torch.zeros((1, 5), dtype=torch.int32, device=dev),
        )

    src_ex = torch.empty((T, cfg.hidden), dtype=torch.bfloat16, device=dev)
    res_ex = torch.empty((T, cfg.hidden), dtype=torch.float32, device=dev)
    meta_ex = make_meta(0, T)

    torch.manual_seed(777)
    aux_proj = PreparedRowFP8Projection(
        src_ex,
        RowFP8Weight.from_bf16(torch.randn((1024, cfg.hidden), dtype=torch.bfloat16, device=dev) * 0.02),
        torch.empty((T, 1024), dtype=torch.bfloat16, device=dev),
        unit_scale=unit_scale,
    )

    def build_2layers(min_tokens_env: str):
        monkeypatch.setenv("FLARE_ERGO_EXLR8_2MB_MIN_TOKENS", min_tokens_env)
        arena = ScratchArena(dev, overlap=False)
        session = PreparationSession()
        examples = {}
        l2 = PreparedLayer(
            2, lw2, lw3.attention_norm, cfg, shard, src_ex, res_ex, meta_ex, pool,
            mode="prefill", runtime=None, route_runtime=None, coordinator=None,
            session=session, name=f"l2.{min_tokens_env}", workspace=arena, examples=examples,
            inv_freq=inv_freq, unit_scale=unit_scale, overlap=False, ep8_stage_buf=None,
        )
        l3 = PreparedLayer(
            3, lw3, lw3.attention_norm.clone(), cfg, shard, src_ex, res_ex, meta_ex, pool,
            mode="prefill", runtime=None, route_runtime=None, coordinator=None,
            session=session, name=f"l3.{min_tokens_env}", workspace=arena, examples=examples,
            inv_freq=inv_freq, unit_scale=unit_scale, overlap=False, ep8_stage_buf=None,
        )
        arena.finalize()
        return l2, l3

    l2_seq, l3_seq = build_2layers("0")
    assert l2_seq._ep8_2mb_exlr8_elastic is False and l2_seq._ep8_prefetch is True
    l2_2mb, l3_2mb = build_2layers("4096")
    assert l2_2mb._ep8_2mb_exlr8_elastic is True and l2_2mb.attention.half_attn is True
    assert l3_2mb._ep8_2mb_exlr8_elastic is True and l3_2mb.attention.half_attn is True

    torch.manual_seed(321)
    init_backing = (torch.randn_like(pool.backing.float()) * 0.1).to(pool.backing.dtype)

    for start_val, live_val in ((0, 1500), (0, 4096), (4096, 4096)):
        torch.manual_seed(500 + start_val + live_val)
        res0 = torch.randn((T, cfg.hidden), dtype=torch.float32, device=dev) * 0.2
        hid0 = res0.to(torch.bfloat16)
        meta = make_meta(start_val, live_val)

        pool.backing.copy_(init_backing)
        r1s, h1s, _, _ = l2_seq(res0.clone(), hid0, meta, ep8_stage_buf=dyn_stage)
        a_seq = aux_proj(r1s.to(torch.bfloat16)).float()
        r_seq, h_seq, _, _ = l3_seq(r1s, h1s, meta, ep8_stage_buf=dyn_stage)
        torch.cuda.synchronize()
        kv_seq = pool.backing.clone()

        pool.backing.copy_(init_backing)
        r1m, h1m, _, carry = l2_2mb(res0.clone(), hid0, meta, carry=None, next_layer=l3_2mb, ep8_stage_buf=dyn_stage)
        a_2mb = aux_proj(r1m.to(torch.bfloat16)).float()
        r_2mb, h_2mb, _, _ = l3_2mb(r1m, h1m, meta, carry=carry, next_layer=None, ep8_stage_buf=dyn_stage)
        torch.cuda.synchronize()
        kv_2mb = pool.backing.clone()

        cr = _cosine(r_2mb[:live_val], r_seq[:live_val])
        ch = _cosine(h_2mb[:live_val], h_seq[:live_val])
        ca = _cosine(a_2mb[:live_val], a_seq[:live_val])
        ckv = _cosine(kv_2mb, kv_seq)
        print(f"[E-10 Elastic 2MB start={start_val} live={live_val}] cos_res={cr:.6f} cos_hid={ch:.6f} cos_aux={ca:.6f} kv_cos={ckv:.6f}")
        assert cr >= 0.9999 and ch >= 0.9999 and ca >= 0.9999 and ckv >= 0.99999

    # Real ignition dumps/loads -> aot_forward(fullgraph=True) -> save/load -> multi-stream CUDAGraph replay!
    with torch.no_grad():
        res_buf = torch.randn((T, cfg.hidden), dtype=torch.float32, device=dev) * 0.2
        hid_buf = res_buf.to(torch.bfloat16)
        meta_full = make_meta(4096, T)
        r_out = torch.empty_like(res_buf)
        h_out = torch.empty_like(hid_buf)
        a_out = torch.empty((T, 1024), dtype=torch.float32, device=dev)
        fwd_obj = _TwoLayerElastic2MBForward(l2_2mb, l3_2mb, aux_proj, res_buf, hid_buf, meta_full, stage_bytes, r_out, h_out, a_out)
        with tempfile.TemporaryDirectory() as td:
            art_path = Path(td) / "mia_elastic_2mb.aot"
            with bind_device(dev):
                fwd_meta = loads(dumps(fwd_obj))
            compiled_art = aot_forward(fwd_meta)
            _save_compiled_function(compiled_art, art_path)
            with art_path.open("rb") as fh, bind_device(dev):
                loaded_fn = torch.compiler.load_compiled_function(fh)

            pool.backing.copy_(init_backing)
            loaded_fn(fwd_obj)
            torch.cuda.synchronize(dev)

            from hyperflare_recipes.recipes.ergo.ergo_tfq5_ep8_sm89 import get_ep8_ar_stream, get_ep8_copy_stream
            _, ar_s = get_ep8_ar_stream(dev)
            _, cp_s = get_ep8_copy_stream(dev)
            ev_f1, ev_f2, ev_j1, ev_j2 = torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()
            g = torch.cuda.CUDAGraph()
            pool.backing.copy_(init_backing)
            with torch.cuda.graph(g):
                cur_s = torch.cuda.current_stream(dev)
                ev_f1.record(cur_s); ar_s.wait_event(ev_f1)
                ev_f2.record(cur_s); cp_s.wait_event(ev_f2)
                loaded_fn(fwd_obj)
                ev_j1.record(ar_s); cur_s.wait_event(ev_j1)
                ev_j2.record(cp_s); cur_s.wait_event(ev_j2)
            torch.cuda.synchronize(dev)

        torch.manual_seed(9999)
        res_new = torch.randn((T, cfg.hidden), dtype=torch.float32, device=dev) * 0.2
        hid_new = res_new.to(torch.bfloat16)
        res_buf.copy_(res_new); hid_buf.copy_(hid_new)
        pool.backing.copy_(init_backing)
        g.replay(); torch.cuda.synchronize(dev)
        kv_g = pool.backing.clone()

        pool.backing.copy_(init_backing)
        r1s, h1s, _, _ = l2_seq(res_new.clone(), hid_new, meta_full, ep8_stage_buf=dyn_stage)
        a_ref = aux_proj(r1s.to(torch.bfloat16)).float()
        r_ref, h_ref, _, _ = l3_seq(r1s, h1s, meta_full, ep8_stage_buf=dyn_stage)
        torch.cuda.synchronize(dev)
        kv_ref = pool.backing.clone()

    assert _cosine(r_out, r_ref) >= 0.9999 and _cosine(h_out, h_ref) >= 0.9999
    assert _cosine(a_out, a_ref) >= 0.9999 and _cosine(kv_g, kv_ref) >= 0.99999
    print("[E-10+E-11 aot_forward(fullgraph=True) + Multi-Stream CUDAGraph Replay] PASS")
