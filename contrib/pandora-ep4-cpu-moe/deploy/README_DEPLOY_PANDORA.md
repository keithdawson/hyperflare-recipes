# Pandora Deployment Runbook: Hybrid GPU (EXL3) + Dual-Socket CPU (MXFP4) MoE

## 1. Pre-Flight Checks, Hardware & Node-0 Memory Budget (H4, R2-P2-3)

Pandora has **4× RTX PRO 6000 Blackwell SM120 (GPUs `0,1,2,3` strictly — NEVER GPU 4 Ada)** and **2× EPYC 9655** (~1,073 GiB usable RAM per NUMA socket, ~2,150 GiB total).

### Pre-flight before first launch
1. **Preserve executable bits** when copying off the transfer HDD (prefer a tarball, or verify `chmod +x built/flare built/ergo-cpu-moe deploy/load_and_run.sh`).
2. **Isolate GPUs by PCI bus order / UUID** so GPU 4 Ada can never map into `0..3`:
   ```bash
   export CUDA_DEVICE_ORDER=PCI_BUS_ID
   nvidia-smi -L   # copy the 4 Blackwell RTX PRO 6000 UUIDs ONLY
   export BLACKWELL_UUIDS="GPU-aaaa...,GPU-bbbb...,GPU-cccc...,GPU-dddd..."
   ```
3. **Run `flare doctor`** before first serve to verify NVIDIA driver parameters & IOMMU for PCIe TP4:
   ```bash
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$BLACKWELL_UUIDS" \
     ./built/flare doctor --gpus 0,1,2,3
   ```

### NUMA Memory Budget & Actual Node-1 Placement for Selene (R2-P2-3)
| Component | NUMA Node 0 | NUMA Node 1 | Notes |
|---|---:|---:|---|
| Usable RAM | ~1,073 GiB | ~1,073 GiB | Per Pandora runbook (`numactl -H`) |
| Flare reserved huge pages (host EXL3 + embeddings) | 352.1 GiB | 0 GiB | Explicit `mbind(MPOL_PREFERRED, node 0)` in Helios (`+1 GiB` w/ 3-bit L5, `+2 GiB` w/ 4-bit L5) |
| `ergo-cpu-moe` MXFP4 split arenas (`2048 + 2048`) | 267.8 GiB | 267.8 GiB | Strict `MPOL_BIND` + `--require-mlock` + `fadvise DONTNEED` |
| Selene prefix cache (`--prefix-cache-memory 384G`) | **0 GiB** | **384.0 GiB** | Placed on Node 1 by `numactl --preferred=1` in `load_and_run.sh` |
| OS + page cache + tmpfs mailboxes (256 MiB max) | ~40 GiB | ~10 GiB | `POSIX_FADV_DONTNEED` prevents 535 GiB cache bloat |
| **Free Headroom** | **~413 GiB** | **~411 GiB** | Fallback without `numactl`: cap `--prefix-cache-memory 192G` (~221 GiB free on Node 0) |

- **`load_and_run.sh`** launches Flare under `numactl --preferred=1 --physcpubind="${FLARE_CPUS}"` so Selene's anonymous 384 GiB prefix cache allocates on **NUMA Node 1**, while Helios's explicit `mbind(MPOL_PREFERRED, node 0)` keeps GPU weight arenas (`MappedHost`) and mailboxes on **NUMA Node 0**. If `numactl` is unavailable (or in `docker-compose.pandora.yml` by default), `--prefix-cache-memory` caps at `192G` to guarantee >200 GiB Node-0 headroom.
- **Verify actual placement after warmup:**
  ```bash
  numastat -p $(pidof flare)
  numastat -p $(pidof ergo-cpu-moe)
  ```
- **Memlock:** Always ensure `ulimit -l unlimited` (or `--ulimit memlock=-1:-1` + `CAP_IPC_LOCK` + `CAP_SYS_NICE`) so `ergo-cpu-moe` (`--require-mlock`) and `flare` (`cuMemHostRegister_v2` + `mbind`) never fail or swap.

### Optional: cold experts from the Mia EXL3 weights instead of MXFP4 (added 2026-12-09)
`ergo-cpu-moe --format exl3 --weights <Mia dir>` computes cold experts from the **same** ExLlamaV3 `mcg` files the GPUs use (`model-experts-NN.safetensors`, per-layer bit widths detected, so the re-quantized 3- or 4-bit Layer 5 shard works). The mailbox ABI, the 2048 + 2048 socket split, and the GPU side are unchanged; `ErgoCpuMoeStats.weight_format` (stats offset 40) reports `2` for EXL3, `1` for MXFP4.
- **RAM:** ~158 GiB per node (Mia 2/3 bpw; +0.5 GiB with the 3-bit L5 shard, +1 GiB with the 4-bit one) instead of 267.8 GiB, which frees ~110 GiB on each node.
- **Consistency:** an expert now gives the same result on GPU and CPU (no MXFP4/EXL3 switch when Elastic moves it). For the same reason `FLARE_ERGO_CPU_MOE_FORCE_COLD` no longer swaps an expert onto a different quantization.
- **Speed is unmeasured on Pandora: A/B it before switching.**
  - Expected on the EPYC 9655 (confirmed 2026-12-10: Zen 5, 4.1 GHz rated all-core, 400 W), per socket:
    - EXL3: about 1,100–1,250 G weights/s, at or near the RAM limit.
    - MXFP4: about 610–735 G weights/s, RAM-bound.
    - That makes a cold expert about 27–30 µs on EXL3 versus about 46 µs on MXFP4.
  - Basis: a clean 2026-12-10 desktop measurement of about 4.0–4.6 G weights/s per GHz per core with SMT, times about 0.87 daemon efficiency, scaled to 88 cores at 3.6–4.1 GHz. The RAM side assumes about 390 GB/s per socket. Measure it here:
  ```bash
  ./built/ergo-cpu-moe --bench --format mxfp4 --numa0-cpus 8-95 --numa1-cpus 96-191
  ./built/ergo-cpu-moe --bench --format exl3  --numa0-cpus 8-95 --numa1-cpus 96-191
  # SMT adds ~1.3x to EXL3 decode on Zen 5 (all cores loaded); check sibling numbering with `lscpu -e`, then also try e.g.
  ./built/ergo-cpu-moe --bench --format exl3  --numa0-cpus 8-95,200-287 --numa1-cpus 96-191,288-383
  ```
  Compare the `4 experts, DRAM rotate` line: it streams 64 distinct experts from RAM. The other patterns repeat the same experts and partly run from L3, which flatters MXFP4. The `--bench` arenas are synthetic, so this needs no weights.
- **Kernel-only microbenchmark (`built/exl3-variants-bench`, source `cpu_moe/exl3_variants_bench.cpp`):** this separates per-core decode speed from RAM bandwidth, so you can see which one limits Pandora.
  ```bash
  ./built/exl3-variants-bench check                                      # every variant matches the scalar reference
  ./built/exl3-variants-bench bench cache 8,200 2,3 1 mcg,mul1           # one core, both SMT threads (check siblings in /sys first)
  ./built/exl3-variants-bench bench dram 8-95,200-287 2,3 1 mcg,mul1     # socket 0 sidecar set, weights streamed from RAM
  ```
  **Never give the sidecar every CPU.** Its workers synchronize on every pass, so one worker preempted by the OS, IRQs or Flare's host threads stalls the whole socket. On the desktop, adding the last core (the one WSL/Windows also uses) dropped `--bench` from 126 to 16 G weights/s for both formats. Keep the default lists (`8-95,200-287` / `96-191,288-383`), which leave cores 0-7 and their SMT siblings 192-199 free.
  If the `dram` total is well below `88 x` the per-core `cache` figure, the socket is RAM-bound. At 2.5 bpw that is expected at roughly 1,000–1,300 G weights/s per socket. `mul1` is the HawkBearPig codebook, included for comparison only.
- **Real-checkpoint check:** `./built/ergo-cpu-moe --parity --format exl3 --weights <Mia dir> --first-layer 5 --experts 0,37,128,200,255 --no-mlock` loads one layer through the production loader and compares the mailbox path with a reference decoded straight from the raw checkpoint tensors (expect `REAL_CHECKPOINT_PARITY_OK`, rel_l2 ~2e-3, which is bf16 output rounding).
- **Switch:** `CPU_MOE_FORMAT=exl3 MIA_DIR=<Mia dir> ./deploy/load_and_run.sh` (compose: `CPU_MOE_FORMAT=exl3 CPU_MOE_WEIGHTS_DIR=<Mia dir>`). If you enable overflow (`FLARE_ERGO_CPU_MOE_OVERFLOW=1`), re-measure the CPU cost-model constants (`a_cpu`/`b_cpu`) for EXL3, because the CPU per-expert cost changes.
- `--exl3-exact-f16` rounds each decoded weight to fp16 exactly as exllamav3 does (bit-exact weights, about 35% slower). The default differs by at most 0.5 fp16 ulp per weight.

## 2. Core Partitioning & Wake Latency (H2, R2-P2-1, R2-P2-2)

Verify Pandora's NUMA CPU layout first with `lscpu | grep -E "NUMA node|CPU\(s\):"` (defaults assume NPS1 sequential socket numbering):
- **Cores `0-7`:** Reserved for Flare (`FLARE_CPUS=0-7`) — graph launches, B12X/NCCL proxy, Selene copies, tokenizer, OS.
- **Cores `8-95`:** `ergo-cpu-moe` NUMA 0 (master on core 8, workers on 9–95; requires `>= 2` CPUs).
- **Cores `96-191`:** `ergo-cpu-moe` NUMA 1 (workers on 96–191).
- **Parallel load (R2-P2-2):** All 16 I/O loader threads explicitly spread across `cpus0 ∪ cpus1` during weight load; master pins to core 8 *after* load and *before* half-0 scratch allocation (preserving L4 locality).
- **Low-latency spin + idle park (R2-P2-1):** Master stays spinning while any rank is attached with `enabled == 1` (zero 200–1000 µs sleep jitter between decode steps). Worker pools spin for `--idle-spin-us 20000` (20 ms, bridging inter-step gaps at ~1–3 µs wake) and park via `FUTEX_WAIT_PRIVATE` during prefills and idle (~0% CPU when idle).

## 3. Tmpfs Shared Mailboxes, Single-Instance Lock & Offline Compose (H5, R2-P0-2, R2-P1-1, R2-P1-3, R2-P2-4)

- **Mailboxes MUST be on `tmpfs` (R2-P1-3):** Never place `/srv/ergo_cpu_moe` on disk-backed XFS/ext4 (NVIDIA `cuMemHostRegister` pinning long-lived regular files violates Linux `pin_user_pages` and causes root-disk writeback). Both `ergo-cpu-moe` and `flare` call `statfs()` and abort when `FLARE_ERGO_CPU_MOE_REQUIRE_TMPFS=1` (default) if `f_type != TMPFS_MAGIC (0x01021994)`.
- **Do NOT use Docker's default 64 MiB `/dev/shm`** (4 × 20 MiB mailboxes + 4 KiB `hot_masks.bin` exceed 64 MiB -> `SIGBUS`). Mount a dedicated 256 MiB tmpfs on the host before starting Docker Compose (automated by `load_and_run.sh`):
  ```bash
  sudo mkdir -p /srv/ergo_cpu_moe
  sudo mount -t tmpfs -o size=256m,mode=1770 tmpfs /srv/ergo_cpu_moe
  ```
- **Single-instance guard (R2-P1-1):** `ergo-cpu-moe` acquires an exclusive non-blocking `flock` on `/srv/ergo_cpu_moe/.ergo-cpu-moe.lock` *before* loading weights (refusing duplicate 535 GiB launches within <1 s and printing the holder PID). `load_and_run.sh` runs Flare as a supervised child (never `exec`) so the `EXIT` trap always terminates the daemon even if Flare dies via `kill -9`.
- **Offline Docker Compose prerequisites (R2-P0-2, R2-P2-4):**
  1. Load the bundled offline base image (or set `PANDORA_BASE_IMAGE=flare:v0.6.2`):
     ```bash
     docker load -i deploy/rockylinux-9.6.tar
     ```
  2. Copy optional runtime JSONs into `/srv/ergo_cpu_moe` *only* if you uncomment their env vars in `docker-compose.pandora.yml`:
     ```bash
     cp -f prior_work_pin_v1.json ergo_sensitivity_v1.json /srv/ergo_cpu_moe/
     ```
  3. **Publisher trust (R2-P2-4):** Local development `.core` files validate against `~/.config/flare/{development-publisher.json,trust.toml}`. `docker-compose.pandora.yml` bind-mounts `${FLARE_CONFIG_DIR:-/root/.config/flare}` read-only into both `/root/.config/flare` and `/home/flare/.config/flare` (or pass `--publisher-keys` / `--trust-store` explicitly to `flare run`).

## 4. Exporting the Hybrid `.core` on Pandora (R2-P1-4, M1, M6, L2, L3)

Existing pre-hybrid `.core` files must be re-exported once so `bootstrap.py` records `exl3_cpu_moe_hybrid: true` in the model identity payload and registers `ergo_cpu_moe_mailbox` (20 MiB) and `ergo_cpu_moe_hot_masks` (4 KiB) with `stored_bytes == 0`.

### 4.1 Offline Python Environment Verification
The base Flare v0.6.2 offline kit (`Flare-Source-Offline-Kit-v0.6.2-6de4d16/wheelhouse/wheels`, staged from `out/wheels` on the build workstation) supplies `torch`, `cuda-python`, `nvidia-cutlass-dsl`, `apache-tvm-ffi`, `nccl4py`, `nccl-extensions`, `cuda-tile`, `einops`, `nvidia-cudnn-frontend`, and `portalocker`. Verify offline resolution before installing:
```bash
pip install --no-index --dry-run \
  --find-links /opt/flare/wheelhouse/wheels \
  --find-links /opt/pandora-ep4-cpu-moe/airgap_deps/wheels-cp312 \
  --find-links /opt/pandora-ep4-cpu-moe/built/wheels \
  flashinfer-python hyperflare-recipes ignition flare-heliopause
```
Install into an isolated Python 3.12 venv (leaving `/opt/flare/venv` untouched):
```bash
/opt/flare-pandora-cpu-moe/venv/bin/pip install --no-index \
  --find-links /opt/flare/wheelhouse/wheels \
  --find-links /opt/pandora-ep4-cpu-moe/airgap_deps/wheels-cp312 \
  --find-links /opt/pandora-ep4-cpu-moe/built/wheels \
  flashinfer-python hyperflare-recipes ignition flare-heliopause nvidia-cuda-cccl
```

### 4.2 Exact Hybrid `.core` Export Command (Install the 3-Bit Layer 5 Shard First — §6)
> **Note (R2-P1-4):** `FLARE_ERGO_EP8_PARALLAX_LFU`, `FLARE_ERGO_EP8_K_SPARE`, `FLARE_ERGO_EP8_STATIC_HOT`, `FLARE_ERGO_CPU_MOE_MAX_PROMOTE`, and `FLARE_ERGO_CPU_MOE_ADMIT_THRESHOLD` are **export-time** settings baked into the CUDA graphs — they have no effect if set only at `flare run` time.

```bash
mkdir -p /root/.config/flare /data/cores
cat > /root/.config/flare/config.toml <<'EOF'
[paths]
core_cache = "/data/cores"
EOF

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$BLACKWELL_UUIDS"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Required hybrid CPU-MoE + Parallax LFU export settings (M1, L2, L3):
export FLARE_ERGO_EXL3_HOT_SLOTS=56
export FLARE_ERGO_EXL3_MIN_SLOTS=36            # 36 pinned slots (use 38 or --pin-slots 34 for 2 adaptive slots at S_min)
export FLARE_ERGO_EXL3_STAGE_SLOTS=32
export FLARE_ERGO_EP8_PARALLAX_LFU=1
export FLARE_ERGO_EP8_D2D_INSTALL=1
export FLARE_ERGO_EP8_K_SPARE=0
export FLARE_ERGO_EP8_STATIC_HOT=0
export FLARE_ERGO_CPU_MOE_SHM_DIR=/srv/ergo_cpu_moe
export FLARE_ERGO_CPU_MOE_MAX_PROMOTE=1        # M1: caps H2D promotion under hybrid CPU-MoE
export FLARE_ERGO_CPU_MOE_ADMIT_THRESHOLD=8    # M1: prevents missed CPU experts from saturating PCIe
export FLARE_ERGO_EP8_PREFILL_COPY_CTAS=8
export FLARE_ERGO_EXLR8_2MB_MIN_TOKENS=4096
export FLARE_ERGO_EXLR8_PREFILL_ACC=f32acc
export FLARE_ERGO_EXLR8_PREFILL_RCAP_FRAC=0.5625
export FLARE_ERGO_EXLR8_DECODE_MODE=auto
export FLARE_ERGO_SPEC_CATALOG_V3=1
export FLARE_ERGO_ROW_FP8=1
export FLARE_ERGO_ROW_FP8_ROUTER=0
export FLARE_ERGO_FUSED_ROUTER=1
export FLARE_ERGO_FUSED_ROUTER_MAX_TOKENS=16
export FLARE_ERGO_FUSED_ROUTER_SPLIT_K=4
export FLARE_ERGO_HOST_EMBEDDING=1
export FLARE_ERGO_HOST_MARKOV_EMBEDDING=1
export FLARE_ERGO_FP8_MARKOV=1
export FLARE_ERGO_BF16_LOGITS=1
export FLARE_ERGO_FUSED_KV_STAGE=1
export FLARE_ERGO_COMPACT_HEAD_ALLGATHER=1
export FLARE_ERGO_CLAMP_PACKED_WIDTH=1
export FLARE_ERGO_SKIP_L63_NONTERM=1
export FLARE_ERGO_EP8_DMA_PREFILL_MIN_TOKENS=512
export FLARE_ERGO_DMA_ROUTE_MIN_TOKENS=36
export FLARE_ERGO_DMA_MAX_MB=96
export B12X_PCIE_DMA_PIECES=1
export B12X_PCIE_DMA_FP8=i6_ring
unset B12X_ONESHOT_HIER4X2_QUANT B12X_PCIE_DMA_TWIN_PAIRS B12X_PCIE_DMA_RING_ORDER
export FLARE_MAPPED_HOST_HUGETLB=1
export FLARE_ERGO_DRAFT_SNAPSHOT=/data/models/Ergo-dspark
export FLARE_ERGO_CHAT_TEMPLATE=/data/models/chat_template.jinja
# Optional initial pin / sensitivity tables (also hot-swappable at `flare run` without re-export):
export FLARE_ERGO_EXL3_PIN_FILE=/opt/pandora-ep4-cpu-moe/prior_work_pin_v1.json
export FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE=/opt/pandora-ep4-cpu-moe/ergo_sensitivity_v1.json

numactl --cpunodebind=0 --membind=0 \
  /opt/flare-pandora-cpu-moe/venv/bin/python -m hyperflare_recipes.cli export \
    /data/models/Ergo-1.1T-EXL3-4x-DGX-Sparks \
    --gpus 0,1,2,3 \
    --max-concurrency 8 \
    --prefill-chunk-size 8192 \
    --mtp-draft-tokens 8 --mtp-only \
    --speculative-token-capacity 128 \
    --speculative-graph-budget 28 \
    --autotune-effort default

chmod -R a+rX /data/cores
# Verify exported identity & Layer 5 4-bit contract override:
./built/flare inspect /data/cores/.../model.safetensors | grep -E "exl3_cpu_moe_hybrid|layer_w13_bytes_per_slot"
```

- **Runtime-toggleable without re-export:** `FLARE_ERGO_CPU_MOE_SHM_DIR`, `FLARE_ERGO_CPU_MOE_REQUIRE_TMPFS`, `FLARE_ERGO_CPU_MOE_FORCE_COLD`, `FLARE_ERGO_CPU_MOE_OVERFLOW` (`0` default until Pandora A/B passes), `FLARE_ERGO_CPU_MOE_OVERFLOW_MAX`, `FLARE_ERGO_EXL3_PIN_FILE`, `FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE`, and `FLARE_ERGO_ROUTE_LOG`.
- **Overflow nondeterminism caveat (P3):** When `FLARE_ERGO_CPU_MOE_OVERFLOW=1`, peer hot masks are read without an inter-rank barrier (`hot_masks.bin`), so ranks/runs can make slightly different overflow splits between EXL3 and MXFP4. Keep `FLARE_ERGO_CPU_MOE_OVERFLOW=0` (default) when strict reproducibility is required, and run `--sample-check` on `ergo_sensitivity_v1.json` before enabling the 2.6 tie-breaker.

## 5. ABI v3 Watchdog, Timeout & Health Check (B1, B2, M5, R2-P1-2)

- **ABI v3 explicit abandonment (`abandoned_seq`, R2-P1-2):** On GPU wait timeout (`250 ms` default, `480×` below Helios's 120 s frame watchdog), `exlr8_cpu_moe_wait` release-stores `ctrl.abandoned_seq = want` (offset 48) *before* clearing `enabled = 0`. The daemon syncs `ready_seq` **only** up to `abandoned_seq` (never blindly to `req_seq`), eliminating any race against a post-rearm active request.
- **Dead-daemon early disable (P3):** Helios's watchdog polls every `25 ms` and proactively disables a rank if the daemon's `heartbeat_ns` goes stale for `> 50 ms` (or `daemon_state != ATTACHED`), preventing a dead daemon from stalling the next cold layer for 250 ms. Live attach state feeds directly into `ElasticGoodputController` priors.
- **Health check (ABI v3):**
  ```bash
  python3 -c '
  import struct
  for r in range(4):
      b = open(f"/srv/ergo_cpu_moe/rank_{r}.bin","rb").read(256)
      mg, ver, en = struct.unpack_from("<III", b, 0)
      sid, to_ns, aband = struct.unpack_from("<QQQ", b, 32)
      rseq = struct.unpack_from("<Q", b, 64)[0]
      dseq, st = struct.unpack_from("<QI", b, 128)
      asid, hb, done, to, err, rearm, dst = struct.unpack_from("<QQQIIII", b, 192)
      print(f"rank{r}: v={ver} en={en} attached={asid==sid} state={dst} req={rseq} ready={dseq} aband={aband} st={st} done={done} timeouts={to} errs={err} rearms={rearm} hb_ms={hb//1000000}")
  '
  ```

## 6. Layer 5 Outlier Fix: Re-quantized `up_proj` (3-bit default, 4-bit alternative) + Optional `FORCE_COLD`

Full 63 × 256 (16,128-expert) weight-space parity + `svh` scan confirmed **`L05/E206` (Rank 3, local expert `14`)** is the **sole** EXL3 quantization outlier in Mia's checkpoint (`err_up=0.8155`, `max|up_svh|=130.75` vs `10.70` #2 and `1.43` median; end-to-end `y` cosine `0.41–0.83`; all other 62 layers have normal 2-bit `up_proj` / 3-bit `down_proj`).

Bit widths are per layer in every loader, so the fix re-quantizes the `up_proj` of **all 256 Layer 5 experts** from the official BF16 weights.

| Layer 5 `up_proj` | mean err vs BF16 | E206 | host RAM vs Mia | VRAM/GPU at `S=48` | runs on |
|---|---|---|---|---|---|
| Mia 2-bit original | ~0.25–0.35 (estimated) | 0.8155 | — | — | everything |
| **3-bit kit (`patched_exl3_k3/`, default)** | 0.134 (max 0.1375) | 0.1316 | +1 GiB | +192 MiB | this port **and** Hugh's `sm120-ergo` (kernels accept 2/3-bit only) |
| 4-bit (`patched_exl3/`) | 0.069 (max 0.0728) | 0.0692 | +2 GiB | +384 MiB | this port only (Gemini's K=4 kernels, never run on GPU hardware) |
| Amazon MXFP4 (reference) | ~0.116–0.125 | 0.1248 | | | |

**Default: install the 3-bit kit** (on Pandora's local copy of the Mia directory, never the HDD/NAS original), then export the `.core`:
```bash
cd /opt/pandora-ep4-cpu-moe/patched_exl3_k3
sha256sum -c SHA256SUMS
./install_layer5_k3.sh --dry-run /data/models/Ergo-1.1T-EXL3-4x-DGX-Sparks
./install_layer5_k3.sh           /data/models/Ergo-1.1T-EXL3-4x-DGX-Sparks
# undo: ./install_layer5_k3.sh --rollback /data/models/Ergo-1.1T-EXL3-4x-DGX-Sparks
```
The installer verifies the payload first, keeps the replaced shard in `<dir>/_superseded/` (it never deletes), and updates the `model-experts-05` line of the directory's `SHA256SUMS` if one exists. Both loaders detect `bits_up=3` (12 MiB/slot) from the trellis shape; no `config.json` edit. Checked on 2026-12-09:
- the sidecar's `--parity` against the real shard gives `REAL_CHECKPOINT_PARITY_OK` (worst rel_l2 2.2e-3, experts 0/109/206/255);
- the installer's dry-run, install, re-run, rollback and corrupted-payload cases were tested in a Rocky container.

The 3-bit shard is slightly worse than MXFP4 on this one layer but about 2× better than Mia's 2-bit `up_proj` on every other layer, and E206 is no longer an outlier.

1. **Alternative: re-quantized Layer 5 4-bit EXL3 `up_proj` shard (this port only):**
   - Artifact: `patched_exl3/model-experts-05.safetensors` (`7.012 GiB` / `7,529,017,368` bytes; `sha256=3954d74bdd68c979fa6d372d76e9e9bc4b1fd181415864cf3beb467dcb1cbb55`).
   - Re-quantized directly from official `Amazon-FMR/Ergo-bf16` BF16 weights (`K=4`, `mcg 0xCBAC1FED`), preserving Mia's bit-identical shared `up_proj.suh` and untouched 3-bit `down_proj` across all 256 experts (`mean err_vs_BF16 = 0.06911`, `max = 0.07281`, `L05/E206 = 0.06920`, live RTX 4090 `K4 -> K3` decode GEMM `y` cosine `0.9954` on `E206` and `0.9994–0.9997` on normal experts).
   - **Swap-in before `.core` export (on Pandora's local copy ONLY — never modify NAS originals):**
     ```bash
     sha256sum /opt/pandora-ep4-cpu-moe/patched_exl3/model-experts-05.safetensors
     # Must match: 3954d74bdd68c979fa6d372d76e9e9bc4b1fd181415864cf3beb467dcb1cbb55
     cp -f /opt/pandora-ep4-cpu-moe/patched_exl3/model-experts-05.safetensors \
           /data/models/Ergo-1.1T-EXL3-4x-DGX-Sparks/model-experts-05.safetensors
     ```
   - `exlr8_loader.py` auto-detects `bits_up=4` (`16 MiB/slot`) for Layer 5 directly from the shard and emits `"layer_w13_bytes_per_slot": {"5": 16777216}` in the Elastic VMM contract (no `config.json` edit needed). Memory delta: `+2 GiB` host RAM (256 experts × 8 MiB; the earlier `+512 MiB` figure was wrong) and `+384 MiB/GPU` VRAM at `S=48`.
2. **Why `FLARE_ERGO_CPU_MOE_FORCE_COLD` defaults to `""` (empty) with either re-quantized Layer 5 shard:** with the 3-bit shard, E206 (0.1316) is about as close to BF16 as MXFP4 (0.1248), so routing it to the CPU gains nothing. With the CPU sidecar in `--format exl3` it would also compute the same 3-bit weights. The 4-bit reasoning was:
   - Measured directly against official BF16 on Layer 5, **4-bit EXL3 `up_proj` (`err=0.0691`) has 1.68× LOWER L2 error (~4.5 dB higher SNR) than official Amazon MXFP4 (`err=0.1163`)**, with zero CPU round-trip latency!
   - Therefore, once the 4-bit Layer 5 shard is swapped in, **do NOT force-route `L05/E206` to CPU** — keep `FLARE_ERGO_CPU_MOE_FORCE_COLD=""` (default).
   - If you ever run an unpatched 2-bit Mia Layer 5 `.core` (or discover a future outlier on Pandora), `FLARE_ERGO_CPU_MOE_FORCE_COLD="5:206"` remains available at runtime without `.core` re-export.
