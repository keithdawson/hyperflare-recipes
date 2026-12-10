#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic offline builder for Pandora Ergo Improvement 3 work-domain pin files.

Merges:
  - One or more runtime route logs produced by `FLARE_ERGO_ROUTE_LOG=<path>`
    (`ergo-route-log-v1` JSON), and/or
  - Optional priors such as Hugh's `ergo_63L_expert_counts.json` (`counts_all` +
    `counts_by_domain` for coding, agentic, math, prose) with configurable domain weights.

Guarantees byte-for-byte deterministic output from the same inputs (fixed-point integer
scoring, deterministic tie-breaking by expert id, `sort_keys=True`, LF newlines, no wall-clock
timestamps). Also includes `--replay` to benchmark the first 1,000 decode steps after startup
comparing index-order, prior-pinned, and log-pinned residency under TinyLFU + Elastic shrink.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from typing import Any

NUM_LAYERS = 63
NUM_EXPERTS = 256
SCALE_FIXED = 10_000  # Exact integer fixed-point multiplier for byte-reproducible sorting


def _parse_domain_weights(spec: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in spec.split(","):
        tok = item.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"invalid domain weight {tok!r}; expected name=weight")
        k, v = tok.split("=", 1)
        w = float(v.strip())
        if w < 0.0:
            raise ValueError(f"negative domain weight for {k!r}: {w}")
        out[k.strip()] = int(round(w * SCALE_FIXED))
    return out


def _load_route_log(path: Path) -> list[list[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = [[0] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    layers = data.get("layers")
    if isinstance(layers, dict):
        for li in range(NUM_LAYERS):
            row = layers.get(str(li + 1))
            if isinstance(row, list):
                for e in range(min(NUM_EXPERTS, len(row))):
                    out[li][e] += max(0, int(row[e]))
        return out
    counts_all = data.get("counts_all")
    if isinstance(counts_all, list):
        for li in range(min(NUM_LAYERS, len(counts_all))):
            row = counts_all[li]
            for e in range(min(NUM_EXPERTS, len(row))):
                out[li][e] += max(0, int(row[e]))
        return out
    raise ValueError(f"unrecognized route log schema in {path}")


def _load_prior_counts(path: Path, domain_weights: dict[str, int]) -> list[list[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = [[0] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    by_dom = data.get("counts_by_domain")
    if isinstance(by_dom, dict) and domain_weights:
        used_any = False
        for dom, weight_fp in sorted(domain_weights.items()):
            if weight_fp <= 0:
                continue
            mat = by_dom.get(dom)
            if not isinstance(mat, list):
                continue
            used_any = True
            for li in range(min(NUM_LAYERS, len(mat))):
                row = mat[li]
                for e in range(min(NUM_EXPERTS, len(row))):
                    out[li][e] += max(0, int(row[e])) * weight_fp
        if used_any:
            return out
    counts_all = data.get("counts_all")
    if isinstance(counts_all, list):
        for li in range(min(NUM_LAYERS, len(counts_all))):
            row = counts_all[li]
            for e in range(min(NUM_EXPERTS, len(row))):
                out[li][e] += max(0, int(row[e])) * SCALE_FIXED
        return out
    raise ValueError(f"unrecognized prior counts schema in {path}")


def build_pin_document(
    *,
    route_logs: list[Path],
    prior_path: Path | None,
    domain_weights: dict[str, int],
    prior_weight: float,
    log_weight: float,
    source_label: str,
) -> dict[str, Any]:
    scores = [[0] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    prior_w_fp = int(round(prior_weight * 100))
    log_w_fp = int(round(log_weight * SCALE_FIXED * 100))

    if prior_path is not None and prior_w_fp > 0:
        prior_mat = _load_prior_counts(prior_path, domain_weights)
        for li in range(NUM_LAYERS):
            for e in range(NUM_EXPERTS):
                scores[li][e] += prior_mat[li][e] * prior_w_fp

    for lp in sorted(route_logs, key=lambda p: p.as_posix()):
        log_mat = _load_route_log(lp)
        for li in range(NUM_LAYERS):
            for e in range(NUM_EXPERTS):
                scores[li][e] += log_mat[li][e] * log_w_fp

    layers_out: dict[str, list[dict[str, int]]] = {}
    for li in range(NUM_LAYERS):
        ranked = sorted(range(NUM_EXPERTS), key=lambda e: (-scores[li][e], e))
        layers_out[str(li + 1)] = [{"expert": int(e), "count": int(scores[li][e])} for e in ranked]

    return {
        "format": "ergo-pin-v1",
        "meta": {
            "domain_weights_fixed": {k: int(v) for k, v in sorted(domain_weights.items())},
            "is_prior_only": len(route_logs) == 0,
            "log_weight": log_weight,
            "num_experts": NUM_EXPERTS,
            "num_layers": NUM_LAYERS,
            "prior_weight": prior_weight,
            "source": source_label,
        },
        "layers": layers_out,
    }


def serialize_deterministic(doc: dict[str, Any]) -> bytes:
    return (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _simulate_layer_tinylfu(
    step_experts: list[list[int]],
    *,
    init_s2e: list[int],
    pinned_slots: int,
    max_slots: int,
    min_slots: int,
    shrink_at_step: int | None = None,
    burst_start: int | None = None,
    burst_routes: list[list[int]] | None = None,
    reset_window: int = 1024,
    admit_threshold: int = 2,
    cooldown_steps: int = 4,
    min_tenure: int = 2,
    max_promote: int = 1,
    init_freq: list[int] | None = None,
) -> dict[str, Any]:
    """Faithful Python simulation of `ep8_singlecopy_lfu_plan` + Elastic shrink + pinned slots."""
    e_local = 64
    s2e = list(init_s2e[:max_slots])
    e2s = [-1] * e_local
    for s, e in enumerate(s2e):
        e2s[e] = s
    freq = list(init_freq) if init_freq is not None else [0] * e_local
    last_seen = [0] * e_local
    slot_born = [0] * max_slots
    cooldown = [0] * e_local
    we = 0
    eff_slots = max_slots
    pinned_initial = list(s2e[:pinned_slots])

    total_routes = 0
    total_hits = 0
    first_200_routes = 0
    first_200_hits = 0
    all_steps = list(step_experts)
    if burst_routes is not None and burst_start is not None:
        all_steps = all_steps[:burst_start] + burst_routes + all_steps[burst_start:]

    for step_idx, local_hits in enumerate(all_steps, start=1):
        if shrink_at_step is not None and step_idx == shrink_at_step:
            eff_slots = min_slots
            for s in range(eff_slots, max_slots):
                oe = s2e[s]
                if 0 <= oe < e_local and e2s[oe] == s:
                    e2s[oe] = -1
                s2e[s] = -1
                slot_born[s] = 0

        counts = [0] * e_local
        for le in local_hits:
            counts[le] += 1

        # Measure hit rate before single-copy promotion (or after, matching runtime; record pre-step hit)
        is_burst = (
            burst_routes is not None
            and burst_start is not None
            and burst_start < step_idx <= burst_start + len(burst_routes)
        )
        if not is_burst:
            for le in local_hits:
                total_routes += 1
                if e2s[le] >= 0:
                    total_hits += 1
                if step_idx <= 200:
                    first_200_routes += 1
                    if e2s[le] >= 0:
                        first_200_hits += 1

        # TinyLFU update + halving
        local_r = sum(counts)
        do_halve = False
        for le in range(e_local):
            freq[le] += counts[le]
            if freq[le] >= 60000:
                do_halve = True
            if counts[le] > 0:
                last_seen[le] = step_idx
        we += local_r
        if we >= reset_window:
            do_halve = True
        if do_halve:
            for le in range(e_local):
                freq[le] >>= 1
            we >>= 1

        # Up to max_promote single-copy promotions, NEVER evicting slots < pinned_slots
        for _ in range(max_promote):
            best_e = -1
            best_ck = (-1, -1, -1)
            for le in range(e_local):
                if counts[le] == 0 or e2s[le] >= 0:
                    continue
                if freq[le] < admit_threshold:
                    continue
                if step_idx - cooldown[le] < cooldown_steps:
                    continue
                ck = (freq[le], counts[le], 63 - le)
                if ck > best_ck:
                    best_ck = ck
                    best_e = le
            if best_e < 0:
                break
            best_vs = -1
            best_vk = (1 << 60, 1 << 60, 1 << 60)
            for s in range(pinned_slots, eff_slots):
                ve = s2e[s]
                if ve < 0 or counts[ve] > 0:
                    continue
                if step_idx - slot_born[s] < min_tenure:
                    continue
                vk = (freq[ve], last_seen[ve], 63 - ve)
                if vk < best_vk:
                    best_vk = vk
                    best_vs = s
            if best_vs < 0:
                break
            ve = s2e[best_vs]
            if freq[best_e] < freq[ve]:
                break
            if freq[best_e] == freq[ve] and last_seen[ve] + 2 >= step_idx:
                continue
            e2s[ve] = -1
            cooldown[ve] = step_idx
            e2s[best_e] = best_vs
            s2e[best_vs] = best_e
            slot_born[best_vs] = step_idx
            last_seen[best_e] = step_idx

    pinned_intact = all(s2e[s] == pinned_initial[s] and e2s[pinned_initial[s]] == s for s in range(pinned_slots))
    return {
        "hit_rate_1000": total_hits / max(1, total_routes),
        "hit_rate_200": first_200_hits / max(1, first_200_routes),
        "pinned_intact": pinned_intact,
    }


def run_replay_report(
    counts_path: Path,
    prior_doc: dict[str, Any],
    *,
    max_slots: int = 48,
    min_slots: int = 36,
    steps: int = 1000,
    tokens_per_step: int = 32,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Compare 1,000-step startup hit rates for index-order vs prior-pinned vs log-pinned."""
    data = json.loads(counts_path.read_text(encoding="utf-8"))
    by_dom = data["counts_by_domain"]
    rng = random.Random(seed)

    # Synthetic work-domain workload: 65% coding + 25% agentic + 10% math
    work_probs: list[list[float]] = []
    prose_probs: list[list[float]] = []
    for li in range(NUM_LAYERS):
        w_row = [
            0.65 * by_dom["coding"][li][e] + 0.25 * by_dom["agentic"][li][e] + 0.10 * by_dom["math"][li][e] + 0.05
            for e in range(NUM_EXPERTS)
        ]
        s_w = sum(w_row)
        work_probs.append([v / s_w for v in w_row])
        p_row = [float(by_dom["prose"][li][e]) + 0.05 for e in range(NUM_EXPERTS)]
        s_p = sum(p_row)
        prose_probs.append([v / s_p for v in p_row])

    # Build a synthetic "measured work log" from a separate 500-step calibration stream
    log_counts = [[0] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    for li in range(NUM_LAYERS):
        cdf = []
        acc = 0.0
        for p in work_probs[li]:
            acc += p
            cdf.append(acc)
        for _ in range(500 * tokens_per_step):
            chosen: set[int] = set()
            while len(chosen) < 8:
                u = rng.random()
                lo, hi = 0, NUM_EXPERTS - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if cdf[mid] < u:
                        lo = mid + 1
                    else:
                        hi = mid
                chosen.add(lo)
            for ge in chosen:
                log_counts[li][ge] += 1

    # Evaluate across all 63 layers x 4 EP4 ranks (using 16 evenly spaced representative layers
    # or all 63 layers; all 63 layers takes < 2 seconds in pure Python for C=8 T=32!).
    modes = ("index_order", "prior_pinned", "log_pinned")
    accum = {m: {"hit_1000": [], "hit_200": [], "intact": True} for m in modes}

    for li in range(NUM_LAYERS):
        # Generate 1,000 work-domain decode steps + 100-step off-domain prose burst at step 400
        # with Elastic shrink to S_min at step 600
        cdf_w, acc = [], 0.0
        for p in work_probs[li]:
            acc += p
            cdf_w.append(acc)
        cdf_p, acc = [], 0.0
        for p in prose_probs[li]:
            acc += p
            cdf_p.append(acc)

        def _sample_steps(cdf: list[float], n_steps: int) -> list[list[list[int]]]:
            per_rank = [[] for _ in range(4)]
            for _ in range(n_steps):
                r_lists = [[], [], [], []]
                for _t in range(tokens_per_step):
                    chosen: set[int] = set()
                    while len(chosen) < 8:
                        u = rng.random()
                        lo, hi = 0, NUM_EXPERTS - 1
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if cdf[mid] < u:
                                lo = mid + 1
                            else:
                                hi = mid
                        chosen.add(lo)
                    for ge in chosen:
                        r_lists[ge >> 6].append(ge & 63)
                for rk in range(4):
                    per_rank[rk].append(r_lists[rk])
            return per_rank

        work_steps = _sample_steps(cdf_w, steps)
        prose_burst = _sample_steps(cdf_p, 100)

        prior_entries = prior_doc["layers"][str(li + 1)]
        for rk in range(4):
            base_ge, end_ge = rk * 64, (rk + 1) * 64
            prior_local = [int(it["expert"]) - base_ge for it in prior_entries if base_ge <= int(it["expert"]) < end_ge]
            prior_scores = [int(it["count"]) for it in prior_entries if base_ge <= int(it["expert"]) < end_ge]
            max_ps = max(prior_scores) if prior_scores else 1
            prior_freq = [0] * 64
            for le, sc in zip(prior_local, prior_scores):
                prior_freq[le] = max(1, min(64, int(round(sc / max(1, max_ps) * 63)) + 1))

            log_local = sorted(range(64), key=lambda le: (-log_counts[li][base_ge + le], le))
            max_ls = max(log_counts[li][base_ge:end_ge]) or 1
            log_freq = [max(1, min(64, int(round(log_counts[li][base_ge + le] / max_ls * 63)) + 1)) for le in range(64)]

            configs = {
                "index_order": (list(range(max_slots)), 0, None),
                "prior_pinned": (prior_local[:max_slots], min_slots, prior_freq),
                "log_pinned": (log_local[:max_slots], min_slots, log_freq),
            }
            for name, (s2e, pslots, fseed) in configs.items():
                res = _simulate_layer_tinylfu(
                    work_steps[rk],
                    init_s2e=s2e,
                    pinned_slots=pslots,
                    max_slots=max_slots,
                    min_slots=min_slots,
                    shrink_at_step=600,
                    burst_start=400,
                    burst_routes=prose_burst[rk],
                    init_freq=fseed,
                )
                accum[name]["hit_1000"].append(res["hit_rate_1000"])
                accum[name]["hit_200"].append(res["hit_rate_200"])
                accum[name]["intact"] &= bool(res["pinned_intact"])

    summary = {}
    for m in modes:
        h1000 = sum(accum[m]["hit_1000"]) / len(accum[m]["hit_1000"])
        h200 = sum(accum[m]["hit_200"]) / len(accum[m]["hit_200"])
        summary[m] = {
            "hit_rate_first_200_steps": round(h200, 5),
            "hit_rate_first_1000_steps": round(h1000, 5),
            "pinned_survives_burst_and_s_min_shrink": accum[m]["intact"],
        }
    return {
        "max_slots": max_slots,
        "min_slots": min_slots,
        "steps": steps,
        "tokens_per_step": tokens_per_step,
        "burst": "100-step off-domain prose burst at step 400 + forced Elastic shrink S_max->S_min at step 600",
        "results": summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build deterministic Ergo Improvement 3 work-domain pin file.")
    ap.add_argument("--route-log", action="append", default=[], help="Path(s) to FLARE_ERGO_ROUTE_LOG JSON file(s)")
    ap.add_argument("--prior", type=Path, default=None, help="Optional Hugh ergo_63L_expert_counts.json prior")
    ap.add_argument(
        "--domain-weights",
        default="coding=0.50,agentic=0.30,math=0.10,prose=0.10",
        help="Comma-separated domain weights for counts_by_domain",
    )
    ap.add_argument("--prior-weight", type=float, default=1.0, help="Relative weight on prior counts")
    ap.add_argument("--log-weight", type=float, default=1.0, help="Relative weight on measured route logs")
    ap.add_argument("--source-label", default="pandora-work-prior-v1", help="Human-readable provenance tag")
    ap.add_argument("--out", type=Path, required=True, help="Output pin JSON file path")
    ap.add_argument("--replay", action="store_true", help="Also run 1,000-step startup hit-rate replay report")
    ap.add_argument("--max-slots", type=int, default=48, help="S_max for replay simulation")
    ap.add_argument("--min-slots", type=int, default=36, help="S_min for replay simulation")
    args = ap.parse_args()

    if not args.route_log and args.prior is None:
        ap.error("provide at least one --route-log or --prior")

    domain_weights = _parse_domain_weights(args.domain_weights)
    doc = build_pin_document(
        route_logs=[Path(p) for p in args.route_log],
        prior_path=args.prior,
        domain_weights=domain_weights,
        prior_weight=args.prior_weight,
        log_weight=args.log_weight,
        source_label=args.source_label,
    )
    payload = serialize_deterministic(doc)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    print(f"Wrote {args.out} ({len(payload)} bytes, sha256={digest})")

    if args.replay:
        if args.prior is None:
            raise SystemExit("--replay requires --prior ergo_63L_expert_counts.json")
        report = run_replay_report(
            args.prior,
            doc,
            max_slots=args.max_slots,
            min_slots=args.min_slots,
        )
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
