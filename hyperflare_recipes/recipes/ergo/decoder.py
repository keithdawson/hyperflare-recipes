# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared functional Ergo decoder with FP32 residual stream and TP-sharded FP32 logits."""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch

from hyperflare_recipes.components.embedding import PreparedShardedEmbedding
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .attention import PreparedAttention, rotary_inv_freq
from .moe import PreparedDenseMLP, PreparedMoE
from .residual import PreparedInitialRMSNorm, PreparedResidualBoundary
from .row_fp8_sm89 import (
    PreparedRowFP8Projection,
    RowFP8Weight,
    is_bf16_logits_enabled,
)


@dataclass(frozen=True)
class Scratch:
    logits: torch.Tensor
    local_logits: torch.Tensor
    tokens: int

    @classmethod
    def allocate(cls, config, shard, tokens: int, samples: int, device, *, examples):
        width = config.vocabulary_partition(shard)[2]
        logits_dtype = torch.bfloat16 if is_bf16_logits_enabled() else torch.float32
        return cls(
            logits=declaration_tensor(examples, "ergo.decoder.logits", (samples, config.vocabulary), logits_dtype, device),
            local_logits=declaration_tensor(examples, "ergo.decoder.local_logits", (samples, width), logits_dtype, device),
            tokens=tokens,
        )

    def rows(self, tokens: int, samples: int) -> Scratch:
        return Scratch(self.logits[:samples], self.local_logits[:samples], tokens)


class PreparedLayer(torch.nn.Module):
    def __init__(
        self,
        index: int,
        weights,
        next_norm_weight: torch.Tensor,
        config,
        shard,
        source: torch.Tensor,
        residual: torch.Tensor,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        route_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples,
        inv_freq: torch.Tensor,
        unit_scale: torch.Tensor,
        overlap: bool = True,
        ep8_stage_buf: torch.Tensor | None = None,
        kv_only: bool = False,
        sock_rs_runtime=None,
        sock_oneshot_runtime=None,
    ):
        super().__init__()
        self.index = index
        self.is_moe = config.is_moe_layer(index)
        self._kv_only = bool(kv_only)
        if self._kv_only:
            self.attention = PreparedAttention(
                index,
                weights.attention,
                config,
                shard,
                source,
                metadata,
                pool,
                mode=mode,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".attention",
                workspace=workspace,
                examples=examples,
                inv_freq=inv_freq,
                unit_scale=unit_scale,
                kv_only=True,
            )
            self.post_attention = None
            self.feed_forward = None
            self.post_ffn = None
            self.ep8_stage_buf = None
            self._ep8_prefetch = False
            self._ep8_2mb_exlr8_all_vram = False
            self._ep8_2mb_exlr8_elastic = False
            self._ep8_2mb_pingpong = False
            self._ep2tp4_prefetch = False
            self._ep2tp4_2mb_pingpong = False
            self._ep2tp4_zs_decode = False
            self._zs_ffn_norm = None
            self._half_tokens = 0
            return

        from .exlr8_loader import Exlr8RoutedExpertsWeights
        from .tfq5_weights import Tfq5Ep2Tp4RoutedExpertsWeights, Tfq5Ep8RoutedExpertsWeights

        # Detect 2-MB Ping-Pong eligibility for EP8 (EXLR8 all-VRAM or TFQ5 dynamic LRU) or EP2xTP4 dynamic LRU prefill
        min_2mb_ep8 = int(os.getenv("FLARE_ERGO_EP8_2MB_MIN_TOKENS", "10240") or "0")
        min_2mb_exlr8 = int(os.getenv("FLARE_ERGO_EXLR8_2MB_MIN_TOKENS", "4096") or "0")
        min_2mb_ep2tp4 = int(os.getenv("FLARE_ERGO_EP2TP4_2MB_MIN_TOKENS", "8192") or "0")
        ex_w = getattr(weights.feed_forward, "experts", None) if self.is_moe else None
        is_exlr8_ep8_all_vram = bool(
            ex_w is not None
            and isinstance(ex_w, Exlr8RoutedExpertsWeights)
            and bool(getattr(ex_w, "is_ep8", False))
            and bool(getattr(ex_w, "is_all_resident", False))
        )
        is_exlr8_ep8_elastic = bool(
            ex_w is not None
            and isinstance(ex_w, Exlr8RoutedExpertsWeights)
            and bool(getattr(ex_w, "is_ep8", False))
            and not bool(getattr(ex_w, "is_all_resident", True))
            and getattr(ex_w, "host_w_up", None) is not None
            and getattr(ex_w, "host_w_dn", None) is not None
        )
        is_dyn_cold = bool(
            ex_w is not None
            and hasattr(ex_w, "vram_w_packed")
            and hasattr(ex_w, "host_w_packed")
            and ex_w.host_w_packed is not None
            and int(getattr(ex_w, "static_hot", 1)) == 0
            and int(getattr(ex_w, "max_slots", 0)) < int(getattr(ex_w, "num_local_experts", 0))
        )
        self._ep8_2mb_exlr8_all_vram = bool(
            min_2mb_exlr8 > 0
            and not kv_only
            and mode == "prefill"
            and self.is_moe
            and is_exlr8_ep8_all_vram
            and source.shape[0] >= min_2mb_exlr8
            and (source.shape[0] % 2 == 0)
            and metadata.starts.numel() == 1
        )
        self._ep8_2mb_exlr8_elastic = bool(
            min_2mb_exlr8 > 0
            and not kv_only
            and mode == "prefill"
            and self.is_moe
            and is_exlr8_ep8_elastic
            and source.shape[0] >= min_2mb_exlr8
            and (source.shape[0] % 2 == 0)
            and metadata.starts.numel() == 1
        )
        self._ep8_2mb_pingpong = bool(
            self._ep8_2mb_exlr8_all_vram
            or self._ep8_2mb_exlr8_elastic
            or (
                min_2mb_ep8 > 0
                and not kv_only
                and mode == "prefill"
                and self.is_moe
                and isinstance(ex_w, Tfq5Ep8RoutedExpertsWeights)
                and ep8_stage_buf is not None
                and is_dyn_cold
                and source.shape[0] >= min_2mb_ep8
                and (source.shape[0] % 2 == 0)
            )
        )
        self._ep2tp4_2mb_pingpong = bool(
            min_2mb_ep2tp4 > 0
            and not kv_only
            and mode == "prefill"
            and self.is_moe
            and isinstance(ex_w, Tfq5Ep2Tp4RoutedExpertsWeights)
            and ep8_stage_buf is not None
            and is_dyn_cold
            and source.shape[0] >= min_2mb_ep2tp4
            and (source.shape[0] % 2 == 0)
        )
        use_2mb = self._ep8_2mb_pingpong or self._ep2tp4_2mb_pingpong
        self._half_tokens = source.shape[0] // 2 if use_2mb else 0
        self._ar_stream_handle = -1 if use_2mb else 0
        ffn_source = source[: self._half_tokens] if use_2mb else source
        ffn_residual = residual[: self._half_tokens] if use_2mb else residual

        self.attention = PreparedAttention(
            index,
            weights.attention,
            config,
            shard,
            source,
            metadata,
            pool,
            mode=mode,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".attention",
            workspace=workspace,
            examples=examples,
            inv_freq=inv_freq,
            unit_scale=unit_scale,
            kv_only=kv_only,
            half_o_proj=use_2mb,
            half_attn=(self._ep8_2mb_exlr8_all_vram or self._ep8_2mb_exlr8_elastic),
        )
        self.post_attention = PreparedResidualBoundary(
            ffn_source,
            ffn_residual,
            post_weight=weights.post_attention_norm,
            branch_coef=weights.post_attention_branch_coef,
            residual_coef=weights.post_attention_residual_coef,
            next_weight=weights.ffn_norm,
            eps=config.eps,
            examples=examples,
        )
        if self.is_moe:
            self.feed_forward = PreparedMoE(
                weights.feed_forward,
                config,
                shard,
                ffn_source,
                metadata,
                runtime=runtime,
                route_runtime=route_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".feed_forward",
                workspace=workspace,
                examples=examples,
                overlap=overlap,
                unit_scale=unit_scale,
                two_mb=use_2mb,
                sock_rs_runtime=sock_rs_runtime,
                sock_oneshot_runtime=sock_oneshot_runtime,
                is_prefill=(mode == "prefill"),
            )
            shared_scale = weights.feed_forward.shared_output_norm
        else:
            self.feed_forward = PreparedDenseMLP(
                weights.feed_forward,
                config,
                shard,
                source,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".feed_forward",
                workspace=workspace,
                examples=examples,
                unit_scale=unit_scale,
            )
            shared_scale = None
        self.post_ffn = PreparedResidualBoundary(
            ffn_source,
            ffn_residual,
            post_weight=weights.post_ffn_norm,
            branch_coef=weights.post_ffn_branch_coef,
            residual_coef=weights.post_ffn_residual_coef,
            next_weight=next_norm_weight,
            eps=config.eps,
            shared_scale=shared_scale,
            examples=examples,
        )
        self.ep8_stage_buf = ep8_stage_buf
        self._ep8_prefetch = bool(
            self.is_moe
            and not kv_only
            and (
                (
                    ep8_stage_buf is not None
                    and getattr(self.feed_forward, "_is_tfq5_ep8", False)
                    and self.feed_forward.experts.has_cold_prefetch
                )
                or (
                    mode == "prefill"
                    and not self._ep8_2mb_pingpong
                    and getattr(self.feed_forward, "_is_exlr8_ep8", False)
                    and self.feed_forward.experts.has_cold_prefetch
                )
            )
        )
        self._ep2tp4_prefetch = (
            self.is_moe
            and ep8_stage_buf is not None
            and getattr(self.feed_forward, "_is_tfq5_ep2tp4", False)
            and self.feed_forward.experts.has_cold_prefetch
            and not self._ep2tp4_2mb_pingpong
        )
        from .ergo_tfq5_ep2tp4_sm89 import is_ep2tp4_zs_global_only

        _zs_layer_ok = (not is_ep2tp4_zs_global_only()) or (not config.is_local_layer(index))
        self._ep2tp4_zs_decode = bool(
            (not kv_only)
            and (mode != "prefill")
            and self.is_moe
            and _zs_layer_ok
            and (ep8_stage_buf is not None)
            and (int(ep8_stage_buf.shape[0]) >= 2)
            and getattr(self.feed_forward, "_is_tfq5_ep2tp4", False)
            and self.feed_forward.experts.has_decode_zs_prefetch
        )
        self._zs_ffn_norm = (
            PreparedInitialRMSNorm(residual, weights.ffn_norm, eps=config.eps, examples=examples)
            if self._ep2tp4_zs_decode
            else None
        )

    def forward(
        self,
        residual: torch.Tensor,
        hidden: torch.Tensor,
        metadata,
        *,
        carry=None,
        next_layer=None,
        accum_d2d_freq: bool = False,
        run_d2d_install: bool = False,
        ep8_stage_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, object]:
        stage_buf = ep8_stage_buf if ep8_stage_buf is not None else self.ep8_stage_buf
        if self._kv_only:
            self.attention.forward_kv_only(hidden, metadata)
            return residual, hidden, None, None
        if self._ep2tp4_2mb_pingpong:
            from hyperflare_recipes.components.collectives import record_stream_event, wait_stream_event
            from .ergo_tfq5_ep2tp4_sm89 import ep2tp4_ce_prefetch_join

            M = self._half_tokens
            ar_ptr = self._ar_stream_handle
            # Step 1 (Window A — H2D ONLY, ZERO P2P!): Copy ALL cold experts || Attn(T) + o_proj(A)
            if carry is not None:
                pre_qkv_a, dyn_plan_buf, tok_all = carry
            else:
                pre_qkv_a = None
                dyn_plan_buf, tok_all = self.feed_forward.experts.start_dyn_prefetch_all(hidden, self.ep8_stage_buf)
            partial_a, attended_b, retained = self.attention.forward_pre_o(hidden, metadata, qkv_a=pre_qkv_a)
            ep2tp4_ce_prefetch_join(partial_a, tok_all, self.ep8_stage_buf)
            # ZERO H2D FROM HERE ON — all P2P collectives run serialized on hi-priority (-3) ar_stream!
            # Step 2: ar_hi attn_ar(A) || main o_proj(B)
            pend_attn_a = self.attention.reduce.start_on_stream(partial_a, ar_ptr)
            partial_b = self.attention.forward_o_b(attended_b)
            attn_a = self.attention.reduce.join_stream(pend_attn_a, partial_b, ar_ptr)
            # Step 3: ar_hi attn_ar(B) || main FFN(A) (post_attn + router + shared + EP2xTP4 MoE)
            pend_attn_b = self.attention.reduce.start_on_stream(partial_b, ar_ptr, dependencies=(attn_a,))
            live = metadata.live_counts[:1]
            live_a = live.clamp(max=M)
            live_b = (live - M).clamp(min=0, max=M)
            r1_a, h1_a = self.post_attention(attn_a, residual[:M])
            routes_a, sh_p_a = self.feed_forward.forward_2mb_pre_moe(h1_a, live_a)
            partial_moe_a, r2p_a = self.feed_forward.forward_2mb_ep2tp4_moe(
                h1_a,
                routes_a,
                live_a,
                stage_buf=self.ep8_stage_buf,
                dyn_plan_buf=dyn_plan_buf,
                accum_freq=accum_d2d_freq,
            )
            attn_b = self.attention.reduce.join_stream(pend_attn_b, partial_moe_a, ar_ptr)
            # Step 4: ar_hi [sh_ar(A), sock_rs(A), (ev0), sh_ar(B)] || main FFN(B)
            pend_sh_a = self.feed_forward.shared_reduce.start_on_stream(sh_p_a, ar_ptr, dependencies=(attn_b,))
            pend_rs_a = self.feed_forward.sock_rs.start_on_stream(
                partial_moe_a, ar_ptr, dependencies=(pend_sh_a.output,)
            )
            ev_a_tok = record_stream_event((pend_sh_a.output, pend_rs_a.output), ar_ptr, slot=0)
            r1_b, h1_b = self.post_attention(attn_b, residual[M:])
            routes_b, sh_p_b = self.feed_forward.forward_2mb_pre_moe(h1_b, live_b)
            pend_sh_b = self.feed_forward.shared_reduce.start_on_stream(
                sh_p_b, ar_ptr, dependencies=(ev_a_tok,)
            )
            partial_moe_b, r2p_b = self.feed_forward.forward_2mb_ep2tp4_moe(
                h1_b,
                routes_b,
                live_b,
                stage_buf=self.ep8_stage_buf,
                dyn_plan_buf=dyn_plan_buf,
                accum_freq=accum_d2d_freq,
            )
            # Step 5: wait(ev0) -> finalize(A) -> ar_hi [rt_ar(A), (ev1), sock_rs(B)] || main [d2d + post_ffn(A) + L+1 QKV(A)]
            wait_stream_event(
                pend_sh_a.output,
                pend_rs_a.output,
                (pend_sh_a.source, pend_rs_a.source),
                ev_a_tok,
                partial_moe_b,
                slot=0,
            )
            rt_p_a = self.feed_forward.experts.run_finalize(
                pend_rs_a.output, routes_a.ids, routes_a.weights, r2p_a, live_a
            )
            pend_rt_a = self.feed_forward.routed_reduce.start_on_stream(
                rt_p_a, ar_ptr, dependencies=(pend_sh_b.source, pend_sh_b.output)
            )
            ev_rta_tok = record_stream_event((pend_rt_a.output, pend_sh_b.output), ar_ptr, slot=1)
            pend_rs_b = self.feed_forward.sock_rs.start_on_stream(
                partial_moe_b, ar_ptr, dependencies=(ev_rta_tok,)
            )
            if run_d2d_install:
                self.feed_forward.run_d2d_install(
                    pend_rs_b.source, stage_buf=self.ep8_stage_buf, dyn_plan_buf=dyn_plan_buf
                )
            res_out = torch.empty_like(residual)
            next_out = torch.empty_like(hidden)
            wait_stream_event(
                pend_rt_a.output,
                pend_sh_b.output,
                (pend_rt_a.source, pend_sh_b.source),
                ev_rta_tok,
                pend_rs_b.output,
                slot=1,
            )
            self.post_ffn(
                pend_rt_a.output,
                r1_a,
                shared=pend_sh_a.output,
                residual_out=res_out[:M],
                next_input=next_out[:M],
            )
            if next_layer is not None:
                next_qkv_a = next_layer.attention.forward_qkv_half(next_out[:M])
                rs_b = self.feed_forward.sock_rs.join_stream(pend_rs_b, next_qkv_a, ar_ptr)
                rt_p_b = self.feed_forward.experts.run_finalize(
                    rs_b, routes_b.ids, routes_b.weights, r2p_b, live_b
                )
                rt_b = self.feed_forward.routed_reduce(rt_p_b)
                # P2P is now 100% DONE -> immediately start L+1 cold H2D BEFORE L post_ffn(B)!
                next_dyn_plan, next_tok_all = next_layer.feed_forward.experts.start_dyn_prefetch_all(
                    rt_b, self.ep8_stage_buf
                )
                self.post_ffn(
                    rt_b,
                    r1_b,
                    shared=pend_sh_b.output,
                    residual_out=res_out[M:],
                    next_input=next_out[M:],
                )
                return res_out, next_out, retained, (next_qkv_a, next_dyn_plan, next_tok_all)
            rs_b = self.feed_forward.sock_rs.join_stream(pend_rs_b, next_out, ar_ptr)
            rt_p_b = self.feed_forward.experts.run_finalize(
                rs_b, routes_b.ids, routes_b.weights, r2p_b, live_b
            )
            rt_b = self.feed_forward.routed_reduce(rt_p_b)
            self.post_ffn(
                rt_b,
                r1_b,
                shared=pend_sh_b.output,
                residual_out=res_out[M:],
                next_input=next_out[M:],
            )
            return res_out, next_out, retained, None
        if self._ep2tp4_prefetch:
            from .ergo_tfq5_ep2tp4_sm89 import ep2tp4_ce_prefetch_join

            dyn_plan_buf, tok_all = self.feed_forward.experts.start_dyn_prefetch_all(hidden, self.ep8_stage_buf)
            partial, retained = self.attention.forward_local(hidden, metadata)
            ep2tp4_ce_prefetch_join(partial, tok_all, self.ep8_stage_buf)
            attn_out = self.attention.reduce(partial)
            residual, ffn_input = self.post_attention(attn_out, residual)
            routed, shared = self.feed_forward(
                ffn_input,
                metadata,
                stage_buf=self.ep8_stage_buf,
                dyn_plan_buf=dyn_plan_buf,
                accum_freq=accum_d2d_freq,
                run_d2d_install=run_d2d_install,
            )
            residual, next_input = self.post_ffn(routed, residual, shared=shared)
            return residual, next_input, retained, None
        if self._ep8_2mb_exlr8_all_vram:
            from hyperflare_recipes.components.collectives import record_stream_event, wait_stream_event

            M = self._half_tokens
            ar_ptr = self._ar_stream_handle
            # Step 1 (E-10 Causal Half-A Carry, ZERO ar_hi bubble!):
            partial_a = (
                carry
                if carry is not None
                else self.attention.forward_half(hidden[:M], metadata, is_second_half=False)
            )
            retained = None
            # Step 2: ar_hi attn_ar(A) || main Half-B (QKV + QKNorm/RoPE + KV + causal Attn + o_proj)
            pend_attn_a = self.attention.reduce.start_on_stream(partial_a, ar_ptr)
            partial_b = self.attention.forward_half(hidden[M:], metadata, is_second_half=True)
            attn_a = self.attention.reduce.join_stream(pend_attn_a, partial_b, ar_ptr)
            # Step 3: ar_hi attn_ar(B) || main FFN(A) (post_attn + router + shared + all-VRAM EXLR8 MoE)
            pend_attn_b = self.attention.reduce.start_on_stream(partial_b, ar_ptr, dependencies=(attn_a,))
            live = metadata.live_counts[:1]
            live_a = live.clamp(max=M)
            live_b = (live - M).clamp(min=0, max=M)
            r1_a, h1_a = self.post_attention(attn_a, residual[:M])
            routes_a, sh_p_a = self.feed_forward.forward_2mb_pre_moe(h1_a, live_a)
            rt_p_a = self.feed_forward.forward_2mb_moe(h1_a, routes_a, live_a)
            attn_b = self.attention.reduce.join_stream(pend_attn_b, rt_p_a, ar_ptr)
            # Step 4: ar_hi [sh_ar(A), rt_ar(A), (evA), sh_ar(B)] || main FFN(B)
            pend_sh_a = self.feed_forward.shared_reduce.start_on_stream(sh_p_a, ar_ptr, dependencies=(attn_b,))
            pend_rt_a = self.feed_forward.routed_reduce.start_on_stream(
                rt_p_a, ar_ptr, dependencies=(pend_sh_a.output,)
            )
            ev_a_tok = record_stream_event((pend_sh_a.output, pend_rt_a.output), ar_ptr, slot=0)
            r1_b, h1_b = self.post_attention(attn_b, residual[M:])
            routes_b, sh_p_b = self.feed_forward.forward_2mb_pre_moe(h1_b, live_b)
            pend_sh_b = self.feed_forward.shared_reduce.start_on_stream(
                sh_p_b, ar_ptr, dependencies=(ev_a_tok,)
            )
            rt_p_b = self.feed_forward.forward_2mb_moe(h1_b, routes_b, live_b)
            # Step 5: ar_hi rt_ar(B) || main [in-place post_ffn(A) + L+1 Causal Half-A Attn+o_proj!]
            pend_rt_b = self.feed_forward.routed_reduce.start_on_stream(
                rt_p_b, ar_ptr, dependencies=(pend_sh_b.source, pend_sh_b.output)
            )
            res_out = residual
            next_out = torch.empty_like(hidden)
            wait_stream_event(
                pend_sh_a.output,
                pend_rt_a.output,
                (pend_sh_a.source, pend_rt_a.source),
                ev_a_tok,
                pend_rt_b.output,
                slot=0,
            )
            self.post_ffn(
                pend_rt_a.output,
                r1_a,
                shared=pend_sh_a.output,
                residual_out=res_out[:M],
                next_input=next_out[:M],
            )
            if next_layer is not None:
                next_partial_a = next_layer.attention.forward_half(next_out[:M], metadata, is_second_half=False)
                rt_b = self.feed_forward.routed_reduce.join_stream(pend_rt_b, next_partial_a, ar_ptr)
                self.post_ffn(
                    rt_b,
                    r1_b,
                    shared=pend_sh_b.output,
                    residual_out=res_out[M:],
                    next_input=next_out[M:],
                )
                return res_out, next_out, retained, next_partial_a
            rt_b = self.feed_forward.routed_reduce.join_stream(pend_rt_b, next_out, ar_ptr)
            self.post_ffn(
                rt_b,
                r1_b,
                shared=pend_sh_b.output,
                residual_out=res_out[M:],
                next_input=next_out[M:],
            )
            return res_out, next_out, retained, None
        if self._ep8_2mb_pingpong:
            from hyperflare_recipes.components.collectives import record_stream_event, wait_stream_event
            from .ergo_tfq5_ep8_sm89 import ep8_ce_prefetch_join

            M = self._half_tokens
            ar_ptr = self._ar_stream_handle
            use_half_attn = self._ep8_2mb_exlr8_elastic
            if use_half_attn:
                # Step 1 (E-10 Causal Half-A Carry + strict H2D-vs-P2P isolation on dynamic 21-slot stage_buf):
                if carry is not None:
                    partial_a, dyn_plan_buf, tok_all = carry
                else:
                    dyn_plan_buf, tok_all = self.feed_forward.experts.start_dyn_prefetch_all(hidden, stage_buf)
                    partial_a = self.attention.forward_half(hidden[:M], metadata, is_second_half=False)
                retained = None
                ep8_ce_prefetch_join(partial_a, tok_all, stage_buf)
                # ZERO H2D FROM HERE ON — all P2P DmaAllReduces run on hi-priority (-3) ar_stream!
                # Step 2: ar_hi attn_ar(A) || main Half-B (QKV + QKNorm/RoPE + KV + causal Attn + o_proj)
                pend_attn_a = self.attention.reduce.start_on_stream(partial_a, ar_ptr)
                partial_b = self.attention.forward_half(hidden[M:], metadata, is_second_half=True)
            else:
                # Step 1 (TFQ5 EP8 2-MB): Copy ALL cold experts || Attn(T) + o_proj(A)
                if carry is not None:
                    pre_qkv_a, dyn_plan_buf, tok_all = carry
                else:
                    pre_qkv_a = None
                    dyn_plan_buf, tok_all = self.feed_forward.experts.start_dyn_prefetch_all(hidden, stage_buf)
                partial_a, attended_b, retained = self.attention.forward_pre_o(hidden, metadata, qkv_a=pre_qkv_a)
                ep8_ce_prefetch_join(partial_a, tok_all, stage_buf)
                pend_attn_a = self.attention.reduce.start_on_stream(partial_a, ar_ptr)
                partial_b = self.attention.forward_o_b(attended_b)
            attn_a = self.attention.reduce.join_stream(pend_attn_a, partial_b, ar_ptr)
            # Step 3: ar_hi attn_ar(B) || main FFN(A) (post_attn + router + shared + Single-Pass 32-exp MoE!)
            pend_attn_b = self.attention.reduce.start_on_stream(partial_b, ar_ptr, dependencies=(attn_a,))
            live = metadata.live_counts[:1]
            live_a = live.clamp(max=M)
            live_b = (live - M).clamp(min=0, max=M)
            r1_a, h1_a = self.post_attention(attn_a, residual[:M])
            routes_a, sh_p_a = self.feed_forward.forward_2mb_pre_moe(h1_a, live_a)
            rt_p_a = self.feed_forward.forward_2mb_moe(
                h1_a,
                routes_a,
                live_a,
                stage_buf=stage_buf,
                dyn_plan_buf=dyn_plan_buf,
                accum_freq=accum_d2d_freq,
            )
            attn_b = self.attention.reduce.join_stream(pend_attn_b, rt_p_a, ar_ptr)
            # Step 4: ar_hi [sh_ar(A), rt_ar(A), (evA), sh_ar(B)] || main FFN(B)
            pend_sh_a = self.feed_forward.shared_reduce.start_on_stream(sh_p_a, ar_ptr, dependencies=(attn_b,))
            pend_rt_a = self.feed_forward.routed_reduce.start_on_stream(
                rt_p_a, ar_ptr, dependencies=(pend_sh_a.output,)
            )
            ev_a_tok = record_stream_event((pend_sh_a.output, pend_rt_a.output), ar_ptr, slot=0)
            r1_b, h1_b = self.post_attention(attn_b, residual[M:])
            routes_b, sh_p_b = self.feed_forward.forward_2mb_pre_moe(h1_b, live_b)
            pend_sh_b = self.feed_forward.shared_reduce.start_on_stream(
                sh_p_b, ar_ptr, dependencies=(ev_a_tok,)
            )
            rt_p_b = self.feed_forward.forward_2mb_moe(
                h1_b,
                routes_b,
                live_b,
                stage_buf=stage_buf,
                dyn_plan_buf=dyn_plan_buf,
                accum_freq=accum_d2d_freq,
            )
            # Step 5: ar_hi rt_ar(B) || main [D2D install (0 B PCIe!) + in-place post_ffn(A) + L+1 Causal Half-A]
            pend_rt_b = self.feed_forward.routed_reduce.start_on_stream(
                rt_p_b, ar_ptr, dependencies=(pend_sh_b.source, pend_sh_b.output)
            )
            if run_d2d_install:
                self.feed_forward.run_d2d_install(
                    pend_rt_b.source, stage_buf=stage_buf, dyn_plan_buf=dyn_plan_buf
                )
            res_out = residual if use_half_attn else torch.empty_like(residual)
            next_out = torch.empty_like(hidden)
            wait_stream_event(
                pend_sh_a.output,
                pend_rt_a.output,
                (pend_sh_a.source, pend_rt_a.source),
                ev_a_tok,
                pend_rt_b.output,
                slot=0,
            )
            self.post_ffn(
                pend_rt_a.output,
                r1_a,
                shared=pend_sh_a.output,
                residual_out=res_out[:M],
                next_input=next_out[:M],
            )
            if next_layer is not None:
                if use_half_attn:
                    next_carry_attn = next_layer.attention.forward_half(next_out[:M], metadata, is_second_half=False)
                else:
                    next_carry_attn = next_layer.attention.forward_qkv_half(next_out[:M])
                rt_b = self.feed_forward.routed_reduce.join_stream(pend_rt_b, next_carry_attn, ar_ptr)
                # P2P is now 100% DONE -> immediately start L+1 cold H2D BEFORE L post_ffn(B)!
                next_dyn_plan, next_tok_all = next_layer.feed_forward.experts.start_dyn_prefetch_all(
                    rt_b, stage_buf
                )
                self.post_ffn(
                    rt_b,
                    r1_b,
                    shared=pend_sh_b.output,
                    residual_out=res_out[M:],
                    next_input=next_out[M:],
                )
                return res_out, next_out, retained, (next_carry_attn, next_dyn_plan, next_tok_all)
            rt_b = self.feed_forward.routed_reduce.join_stream(pend_rt_b, next_out, ar_ptr)
            self.post_ffn(
                rt_b,
                r1_b,
                shared=pend_sh_b.output,
                residual_out=res_out[M:],
                next_input=next_out[M:],
            )
            return res_out, next_out, retained, None
        if self._ep8_prefetch:
            from .ergo_tfq5_ep8_sm89 import ep8_ce_prefetch_join, ep8_ce_prefetch_start

            if getattr(self.feed_forward, "_is_exlr8_ep8", False):
                dyn_plan_buf, tok_all = self.feed_forward.experts.start_dyn_prefetch_all(hidden, stage_buf)
                partial, retained = self.attention.forward_local(hidden, metadata)
                ep8_ce_prefetch_join(partial, tok_all, stage_buf)
                attn_out = self.attention.reduce(partial)
                residual, ffn_input = self.post_attention(attn_out, residual)
                routed, shared = self.feed_forward(
                    ffn_input,
                    metadata,
                    stage_buf=stage_buf,
                    dyn_plan_buf=dyn_plan_buf,
                    accum_freq=accum_d2d_freq,
                    run_d2d_install=run_d2d_install,
                )
                residual, next_input = self.post_ffn(routed, residual, shared=shared)
                return residual, next_input, retained, None

            if self.feed_forward.experts.is_dynamic_lru:
                dyn_plan_buf, tok_a = self.feed_forward.experts.start_dyn_prefetch_a(hidden, self.ep8_stage_buf)
                partial, retained = self.attention.forward_local(hidden, metadata)
                ep8_ce_prefetch_join(partial, tok_a, self.ep8_stage_buf)
                attn_out = self.attention.reduce(partial)
                tok_b = self.feed_forward.experts.start_dyn_prefetch_b(attn_out, self.ep8_stage_buf, dyn_plan_buf)
                residual, ffn_input = self.post_attention(attn_out, residual)
                routed, shared = self.feed_forward(
                    ffn_input,
                    metadata,
                    stage_buf=self.ep8_stage_buf,
                    prefetch_tok_b=tok_b,
                    dyn_plan_buf=dyn_plan_buf,
                    accum_freq=accum_d2d_freq,
                    run_d2d_install=run_d2d_install,
                )
                residual, next_input = self.post_ffn(routed, residual, shared=shared)
                return residual, next_input, retained, None

            (off_a, bytes_a), (off_b, bytes_b) = self.feed_forward.experts.split_prefetch_ranges()
            host_w = self.feed_forward.experts.experts.host_w_packed
            tok_a = (
                ep8_ce_prefetch_start(hidden, host_w, self.ep8_stage_buf, off_a, bytes_a)
                if bytes_a > 0
                else None
            )
            partial, retained = self.attention.forward_local(hidden, metadata)
            if tok_a is not None:
                ep8_ce_prefetch_join(partial, tok_a, self.ep8_stage_buf)
            attn_out = self.attention.reduce(partial)
            tok_b = (
                ep8_ce_prefetch_start(attn_out, host_w, self.ep8_stage_buf, off_b, bytes_b)
                if bytes_b > 0
                else None
            )
            residual, ffn_input = self.post_attention(attn_out, residual)
            routed, shared = self.feed_forward(
                ffn_input, metadata, stage_buf=self.ep8_stage_buf, prefetch_tok_b=tok_b
            )
            residual, next_input = self.post_ffn(routed, residual, shared=shared)
            return residual, next_input, retained, None

        if self._ep2tp4_zs_decode:
            from .ergo_tfq5_ep2tp4_sm89 import ep2tp4_ce_prefetch_join

            # Wave 9A k=0.5 Zero-Shot Predictive Prefetch (strict zero-H2D||P2P):
            #   1. Normalize post-FFN residual with THIS layer's ffn_norm (66.5% top-8 recall, 81-97% precision)
            #   2. Project through THIS layer's router_proj + exact sigmoid(logit) + router_bias
            #   3. Overlap async SM-Copy (16 CTAs on copy_stream) strictly with attention.forward_local
            #   4. Join BEFORE attention.reduce (wo_reduce) -> ZERO H2D||P2P & ZERO H2D||H2D contention!
            pred_ffn_in = self._zs_ffn_norm(residual)
            pred_logits = self.feed_forward.predict_router_logits(pred_ffn_in)
            zs_plan_buf = self.feed_forward.experts.start_zs_prefetch(
                hidden,
                pred_logits,
                metadata.live_counts[:1],
                stage_buf=self.ep8_stage_buf,
            )
            partial, retained = self.attention.forward_local(hidden, metadata)
            ep2tp4_ce_prefetch_join(partial, zs_plan_buf, self.ep8_stage_buf)
            attn_out = self.attention.reduce(partial)
            residual, ffn_input = self.post_attention(attn_out, residual)
            routed, shared = self.feed_forward(
                ffn_input,
                metadata,
                stage_buf=self.ep8_stage_buf,
                zs_plan_buf=zs_plan_buf,
            )
            residual, next_input = self.post_ffn(routed, residual, shared=shared)
            return residual, next_input, retained, None

        attn_out, retained = self.attention(hidden, metadata)
        residual, ffn_input = self.post_attention(attn_out, residual)
        if self.is_moe:
            if getattr(self.feed_forward, "_is_tfq5_ep2tp4", False):
                routed, shared = self.feed_forward(ffn_input, metadata, stage_buf=self.ep8_stage_buf)
            else:
                routed, shared = self.feed_forward(ffn_input, metadata)
            residual, next_input = self.post_ffn(routed, residual, shared=shared)
        else:
            dense_out = self.feed_forward(ffn_input)
            residual, next_input = self.post_ffn(dense_out, residual)
        return residual, next_input, retained, None

    def commit(self, retained, counts, metadata):
        self.attention.commit(retained, counts, metadata)


class PreparedDecoder:
    """Functional Ergo decoder returning sampled normalized BF16 hidden state and FP32 logits."""

    sample: bool = True

    def __init__(
        self,
        weights,
        scratch: Scratch,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        route_runtime,
        embedding_runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        examples=None,
        overlap: bool = True,
        scoring=None,
        vocabulary_parallel: bool = False,
        compact_logits: bool = False,
        sample: bool = True,
        sock_rs_runtime=None,
        sock_oneshot_runtime=None,
    ):
        if compact_logits and not vocabulary_parallel:
            raise ValueError("Ergo compact_logits requires vocabulary_parallel=True")
        if not sample and mode != "prefill":
            raise ValueError("Ergo non-sampling decoder requires prefill mode")
        self.weights = weights
        self.scratch = scratch
        self.pool = pool
        self.mode = mode
        self.sample = bool(sample)
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.compact_logits = bool(compact_logits)
        config = weights.config
        shard = weights.shard
        tokens = scratch.tokens
        samples = scratch.logits.shape[0]
        device = weights.embedding.device
        examples = {} if examples is None else examples

        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "ergo.decoder." + role, shape, dtype, device)

        local_emb_ex = example("local_embedding", (tokens, config.hidden // shard.world_size), torch.float32)
        residual_ex = example("residual", (tokens, config.hidden), torch.float32)
        hidden_ex = example("hidden", (tokens, config.hidden), torch.bfloat16)
        sampled_ex = example("sampled_hidden", (samples, config.hidden), torch.bfloat16)

        self.auxiliary_layers = () if weights.draft is None else config.draft.auxiliary_layers
        local_hidden = config.hidden // shard.world_size
        self.auxiliary = (
            example("auxiliary", (tokens, local_hidden), torch.bfloat16)
            if self.auxiliary_layers
            else None
        )
        inv_freq = rotary_inv_freq(config.head_dim, config.rope_theta, device)
        unit_scale = persistent_empty((1,), torch.float32, device).fill_(1.0)
        record_numeric_tensor(inv_freq)
        record_numeric_tensor(unit_scale)

        self.auxiliary_projections = {}
        if self.auxiliary_layers:
            aux_part_ex = example("auxiliary_part", (tokens, local_hidden), torch.bfloat16)
            for slot, layer_index in enumerate(self.auxiliary_layers):
                w_aux = weights.draft.projection[slot]
                if isinstance(w_aux, RowFP8Weight):
                    self.auxiliary_projections[layer_index] = PreparedRowFP8Projection(
                        hidden_ex,
                        w_aux,
                        aux_part_ex,
                        unit_scale=unit_scale,
                        session=session,
                        name=f"{name}.aux_fc{slot}",
                    ).functional(session=session)
                else:
                    self.auxiliary_projections[layer_index] = UnquantizedProjection(
                        hidden_ex,
                        w_aux,
                        aux_part_ex,
                        session=session,
                        name=f"{name}.aux_fc{slot}",
                    ).functional(session=session)

        self.embedding = PreparedShardedEmbedding(
            weights.embedding,
            metadata.token_ids,
            local_emb_ex,
            residual_ex,
            runtime=embedding_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".embedding",
            num_rows=metadata.live_counts[:1],
        ).functional(session=session, dynamic_inputs=True)
        self.initial_norm = PreparedInitialRMSNorm(
            residual_ex,
            weights.layers[0].attention_norm,
            eps=config.eps,
            examples=examples,
        )

        skip_last_nonterm = (
            os.getenv("FLARE_ERGO_SKIP_L63_NONTERM", "1").strip().lower()
            not in ("0", "false", "no", "off")
        )
        self.layers = []
        for index, layer_weights in enumerate(weights.layers):
            next_norm = weights.layers[index + 1].attention_norm if index + 1 < config.layers else weights.norm
            is_kv_only = bool(
                skip_last_nonterm
                and index == config.layers - 1
                and mode == "prefill"
                and not self.sample
                and scoring is None
                and index not in self.auxiliary_projections
            )
            self.layers.append(
                PreparedLayer(
                    index,
                    layer_weights,
                    next_norm,
                    config,
                    shard,
                    hidden_ex,
                    residual_ex,
                    metadata,
                    pool,
                    mode=mode,
                    runtime=runtime,
                    route_runtime=route_runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.layer{index}",
                    workspace=workspace,
                    examples=examples,
                    inv_freq=inv_freq,
                    unit_scale=unit_scale,
                    overlap=overlap,
                    ep8_stage_buf=weights.ep8_stage_buf,
                    kv_only=is_kv_only,
                    sock_rs_runtime=sock_rs_runtime,
                    sock_oneshot_runtime=sock_oneshot_runtime,
                )
            )

        self._exl3_dynamic_stage_bytes = 0
        if mode == "prefill" and weights.ep8_stage_buf is None:
            from .exlr8_loader import Exlr8RoutedExpertsWeights, resolve_exl3_stage_slots

            for lw in weights.layers:
                ex_w = getattr(lw.feed_forward, "experts", None)
                if (
                    isinstance(ex_w, Exlr8RoutedExpertsWeights)
                    and bool(getattr(ex_w, "is_ep8", False))
                    and not bool(getattr(ex_w, "is_all_resident", True))
                ):
                    el_min = int(weights.elastic_min_slots or 12)
                    st_slots = resolve_exl3_stage_slots(
                        num_local_experts=int(ex_w.num_local_experts),
                        max_slots=int(ex_w.max_slots),
                        min_slots=el_min,
                    )
                    layer_stage_bytes = st_slots * (int(ex_w.up_slot_bytes) + int(ex_w.down_slot_bytes))
                    if layer_stage_bytes > self._exl3_dynamic_stage_bytes:
                        self._exl3_dynamic_stage_bytes = layer_stage_bytes

        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                hidden_ex,
                weights.head,
                vocabulary=config.vocabulary,
                session=session,
                coordinator=coordinator,
                name=name + ".prompt",
                logits_dtype=torch.float32,
            )
        )
        compact_head_env = os.getenv("FLARE_ERGO_COMPACT_HEAD_ALLGATHER", "1").strip().lower() not in (
            "0", "false", "no", "off"
        )
        self._compact_head_allgather = bool(
            self.sample
            and compact_head_env
            and (not self.compact_logits)
            and (not self.vocabulary_parallel)
            and (tokens < int(sampled_ex.shape[0]))
        )
        if self.sample:
            use_compact_head = self.compact_logits or self._compact_head_allgather
            head_source = hidden_ex if use_compact_head else sampled_ex
            head_local = scratch.local_logits[:tokens] if use_compact_head else scratch.local_logits
            if self.vocabulary_parallel:
                head_output = head_local
            elif self._compact_head_allgather:
                head_output = scratch.logits[:tokens]
            else:
                head_output = scratch.logits
            self.local_logits = head_local if self.compact_logits else scratch.local_logits
            self.head = PreparedVocabularyProjection(
                head_source,
                weights.head,
                head_local,
                head_output,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".head",
                workspace=workspace,
                gather=not self.vocabulary_parallel,
            ).functional(session=session)
        else:
            self.local_logits = None
            self.head = None

    def release_outputs(self):
        self.scratch = self.local_logits = self.auxiliary = None

    def __call__(self, metadata):
        residual = self.embedding(token_ids=metadata.token_ids, num_rows=metadata.live_counts[:1])
        hidden = self.initial_norm(residual)
        records = []
        auxiliary_accum = None
        carry = None
        is_prefill = self.mode == "prefill"
        run_d2d = bool(is_prefill and self.sample)
        dyn_stage_buf = (
            torch.empty((self._exl3_dynamic_stage_bytes,), dtype=torch.uint8, device=residual.device)
            if self._exl3_dynamic_stage_bytes > 0
            else None
        )
        n_layers = len(self.layers)
        for index, layer in enumerate(self.layers):
            nxt = (
                self.layers[index + 1]
                if (
                    (layer._ep8_2mb_pingpong or layer._ep2tp4_2mb_pingpong)
                    and index + 1 < n_layers
                    and (
                        (layer._ep8_2mb_exlr8_all_vram and self.layers[index + 1]._ep8_2mb_exlr8_all_vram)
                        or (layer._ep8_2mb_exlr8_elastic and self.layers[index + 1]._ep8_2mb_exlr8_elastic)
                        or (
                            layer._ep8_2mb_pingpong
                            and not layer._ep8_2mb_exlr8_all_vram
                            and not layer._ep8_2mb_exlr8_elastic
                            and self.layers[index + 1]._ep8_2mb_pingpong
                            and not self.layers[index + 1]._ep8_2mb_exlr8_all_vram
                            and not self.layers[index + 1]._ep8_2mb_exlr8_elastic
                            and index not in self.auxiliary_projections
                        )
                        or (
                            layer._ep2tp4_2mb_pingpong
                            and self.layers[index + 1]._ep2tp4_2mb_pingpong
                            and index not in self.auxiliary_projections
                        )
                    )
                )
                else None
            )
            residual, hidden, retained, carry = layer(
                residual,
                hidden,
                metadata,
                carry=carry,
                next_layer=nxt,
                accum_d2d_freq=is_prefill,
                run_d2d_install=run_d2d,
                ep8_stage_buf=dyn_stage_buf,
            )
            if self.mode == "verify":
                records.append(retained)
            proj = self.auxiliary_projections.get(index)
            if proj is not None:
                part = proj(residual.to(torch.bfloat16)).float()
                auxiliary_accum = part if auxiliary_accum is None else auxiliary_accum + part
        auxiliary = None if auxiliary_accum is None else auxiliary_accum.to(torch.bfloat16)
        # After the final layer, post_ffn has already applied the final `norm` into BF16 `hidden`.
        if self.scoring is not None:
            self.scoring(hidden)
        if not self.sample:
            return None, None, auxiliary, tuple(records)
        if self.compact_logits:
            logits = self.head(hidden)
            return hidden, logits, auxiliary, tuple(records)
        sampled_hidden = hidden[metadata.sample_indices].contiguous()
        if self._compact_head_allgather:
            compact_logits = self.head(hidden)
            logits = compact_logits[metadata.sample_indices]
            return sampled_hidden, logits, auxiliary, tuple(records)
        logits = self.head(sampled_hidden)
        return sampled_hidden, logits, auxiliary, tuple(records)

    def commit(self, counts, records, metadata):
        for layer, retained in zip(self.layers, records, strict=True):
            layer.commit(retained, counts, metadata)
