#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Pandora Hybrid GPU (4x RTX PRO 6000 SM120 EXL3) + Dual-Socket EPYC 9655 CPU-expert Launcher.
#
# Usage (cold experts from Amazon MXFP4, default):
#   MXFP4_DIR=/data/Ergo-MXFP4 CORE_PATH=/data/cores/.../model.safetensors ./load_and_run.sh
# Usage (cold experts from the SAME Mia EXL3 weights the GPUs use; ~315 GiB RAM instead of ~535 GiB):
#   CPU_MOE_FORMAT=exl3 MIA_DIR=/data/models/Ergo-1.1T-EXL3-4x-DGX-Sparks CORE_PATH=... ./load_and_run.sh
#   (MIA_DIR must hold the same model-experts-NN.safetensors the .core was exported from, incl. the 4-bit L5 shard.)
#   A/B first on Pandora: built/ergo-cpu-moe --bench --format exl3   vs   --bench --format mxfp4
#
# Strict Hardware & Safety Rules:
#   - GPUs 0,1,2,3 ONLY (NEVER GPU 4 Ada!). Set BLACKWELL_UUIDS from `nvidia-smi -L` for UUID pinning.
#   - Shared mailbox directory MUST be on tmpfs (mounted automatically if needed; NEVER disk-backed XFS!).
#   - Single-instance flock guard prevents a second 535 GiB sidecar from launching or corrupting mailboxes.
#   - ulimit -l unlimited (--ulimit memlock=-1:-1) for mlock() + cuMemHostRegister_v2().
#   - Export-time variables (FLARE_ERGO_EP8_PARALLAX_LFU, FLARE_ERGO_EP8_K_SPARE, FLARE_ERGO_CPU_MOE_MAX_PROMOTE,
#     FLARE_ERGO_CPU_MOE_ADMIT_THRESHOLD) are baked at `ignition export` time — see README_DEPLOY_PANDORA.md §4.
set -euo pipefail

SHM_DIR="${FLARE_ERGO_CPU_MOE_SHM_DIR:-/srv/ergo_cpu_moe}"
CPU_MOE_FORMAT="${CPU_MOE_FORMAT:-mxfp4}"
case "${CPU_MOE_FORMAT}" in
  exl3)  CPU_MOE_WEIGHTS="${MIA_DIR:?Set MIA_DIR to the Mia-AiLab EXL3 dir (model-experts-NN.safetensors) for CPU_MOE_FORMAT=exl3}" ;;
  mxfp4) CPU_MOE_WEIGHTS="${MXFP4_DIR:?Set MXFP4_DIR to Amazon-FMR/Ergo MXFP4 safetensors dir}" ;;
  *)     echo "[deploy] FATAL: CPU_MOE_FORMAT must be mxfp4 or exl3 (got ${CPU_MOE_FORMAT})"; exit 2 ;;
esac
CORE_PATH="${CORE_PATH:-${CORE_DIR:?Set CORE_PATH (or CORE_DIR) to exported Ergo EXL3 hybrid .core / model.safetensors}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUNDLE_DIR="${BUNDLE_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
BIN_DIR="${BIN_DIR:-${BUNDLE_DIR}/built}"
SIDECAR_BIN="${SIDECAR_BIN:-${BIN_DIR}/ergo-cpu-moe}"
FLARE_BIN="${FLARE_BIN:-${BIN_DIR}/flare}"

# Core partitioning (verify with `lscpu` on Pandora — assumes NPS1: node0=0-95, node1=96-191):
#   Cores 0-7   : Reserved for Flare host threads (graph launch, B12X/NCCL, Selene, tokenizer, OS)
#   Cores 8-95  : Sidecar NUMA 0 worker pool (master on core 8, workers on 9-95)
#   Cores 96-191: Sidecar NUMA 1 worker pool
FLARE_CPUS="${FLARE_CPUS:-0-7}"
NUMA0_CPUS="${NUMA0_CPUS:-8-95}"
NUMA1_CPUS="${NUMA1_CPUS:-96-191}"
IDLE_SPIN_US="${IDLE_SPIN_US:-20000}"
FLARE_HOST="${FLARE_HOST:-0.0.0.0}"
FLARE_PORT="${FLARE_PORT:-8000}"

# Verify memlock limit for mlock() + cuMemHostRegister_v2()
ulimit -l unlimited 2>/dev/null || echo "[deploy] WARN: could not raise ulimit -l unlimited; set LimitMEMLOCK=infinity or --ulimit memlock=-1:-1"

# R2-P1-3: Ensure mailbox directory sits on tmpfs (never disk-backed XFS/ext4 for GPU pin_user_pages!)
mkdir -p "${SHM_DIR}"
FS_TYPE="$(stat -f -c %T "${SHM_DIR}" 2>/dev/null || echo unknown)"
if [ "${FS_TYPE}" != "tmpfs" ]; then
  echo "[deploy] Mounting 256 MiB tmpfs at ${SHM_DIR} (was ${FS_TYPE})..."
  mount -t tmpfs -o size=256m,mode=1770 tmpfs "${SHM_DIR}"
fi
chmod 1770 "${SHM_DIR}"

# R2-P1-1: Refuse to start if another ergo-cpu-moe instance already holds the lock file
LOCK_FILE="${SHM_DIR}/.ergo-cpu-moe.lock"
if command -v flock >/dev/null 2>&1 && [ -e "${LOCK_FILE}" ]; then
  if ! flock -n "${LOCK_FILE}" true 2>/dev/null; then
    HOLDER="$(cat "${LOCK_FILE}" 2>/dev/null || echo unknown)"
    echo "[deploy] FATAL: ${LOCK_FILE} is already held by running ergo-cpu-moe (pid=${HOLDER}). Refusing to start duplicate daemon."
    exit 1
  fi
fi

# R2-P0-2: Stage optional runtime JSON files from bundle into ${SHM_DIR} if present
for fname in prior_work_pin_v1.json ergo_sensitivity_v1.json; do
  if [ -f "${BUNDLE_DIR}/${fname}" ] && [ ! -f "${SHM_DIR}/${fname}" ]; then
    cp -f "${BUNDLE_DIR}/${fname}" "${SHM_DIR}/${fname}"
    chmod 0644 "${SHM_DIR}/${fname}"
  fi
done

SIDECAR_LOG="${SIDECAR_LOG:-${SHM_DIR}/ergo-cpu-moe.log}"
export FLARE_ERGO_CPU_MOE_REQUIRE_TMPFS="${FLARE_ERGO_CPU_MOE_REQUIRE_TMPFS:-1}"

SIDECAR_ARGS=(
  --weights "${CPU_MOE_WEIGHTS}"
  --format "${CPU_MOE_FORMAT}"
  --shm-dir "${SHM_DIR}"
  --world-size 4
  --layers 63
  --numa0-cpus "${NUMA0_CPUS}"
  --numa1-cpus "${NUMA1_CPUS}"
  --idle-spin-us "${IDLE_SPIN_US}"
  --io-threads 16
  --require-tmpfs
)
if [ "${NO_MLOCK:-0}" != "1" ]; then
  SIDECAR_ARGS+=(--require-mlock)
else
  SIDECAR_ARGS+=(--no-mlock)
fi

echo "[deploy] Starting ergo-cpu-moe sidecar (format=${CPU_MOE_FORMAT}, weights=${CPU_MOE_WEIGHTS}, SHM=${SHM_DIR}, idle_spin_us=${IDLE_SPIN_US})..."
"${SIDECAR_BIN}" "${SIDECAR_ARGS[@]}" >"${SIDECAR_LOG}" 2>&1 &
SIDECAR_PID=$!
FLARE_PID=""

cleanup() {
  local rc=$?
  if [ -n "${FLARE_PID}" ] && kill -0 "${FLARE_PID}" 2>/dev/null; then
    kill -TERM "${FLARE_PID}" 2>/dev/null || true
    wait "${FLARE_PID}" 2>/dev/null || true
  fi
  if kill -0 "${SIDECAR_PID}" 2>/dev/null; then
    echo "[deploy] Stopping ergo-cpu-moe (pid=${SIDECAR_PID})..."
    kill -TERM "${SIDECAR_PID}" 2>/dev/null || true
    wait "${SIDECAR_PID}" 2>/dev/null || true
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "[deploy] Waiting for sidecar 'Ready!' (tail -f ${SIDECAR_LOG})..."
while kill -0 "${SIDECAR_PID}" 2>/dev/null; do
  if grep -q "Ready!" "${SIDECAR_LOG}" 2>/dev/null; then
    grep -E "filesystem|Verified checkpoint|Residency|UE8M0|Loaded|Ready!" "${SIDECAR_LOG}" || true
    break
  fi
  sleep 2
done
if ! kill -0 "${SIDECAR_PID}" 2>/dev/null; then
  echo "[deploy] FATAL: ergo-cpu-moe exited prematurely:"
  tail -n 50 "${SIDECAR_LOG}" || true
  exit 1
fi

# Strictly GPUs 0,1,2,3 (NEVER GPU 4 Ada!). Prefer PCI_BUS_ID + exact BLACKWELL_UUIDS when set.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${BLACKWELL_UUIDS:-0,1,2,3}"
export CUDA_DISABLE_JIT="${CUDA_DISABLE_JIT:-1}"
export FLARE_MAPPED_HOST_HUGETLB="${FLARE_MAPPED_HOST_HUGETLB:-1}"
export FLARE_ERGO_CPU_MOE_SHM_DIR="${SHM_DIR}"
export FLARE_ERGO_CPU_MOE_WORLD_SIZE=4
export FLARE_ERGO_CPU_MOE_TIMEOUT_MS="${FLARE_ERGO_CPU_MOE_TIMEOUT_MS:-250}"
export FLARE_ERGO_CPU_MOE_REQUIRE_ATTACH="${FLARE_ERGO_CPU_MOE_REQUIRE_ATTACH:-1}"
export FLARE_ERGO_CPU_MOE_OVERFLOW="${FLARE_ERGO_CPU_MOE_OVERFLOW:-0}"
export FLARE_ERGO_CPU_MOE_OVERFLOW_MAX="${FLARE_ERGO_CPU_MOE_OVERFLOW_MAX:-4}"
# Default OFF with the re-quantized Layer 5 4-bit EXL3 shard (4-bit EXL3 err=0.069 beats MXFP4 0.116 on up_proj
# with zero CPU round-trip latency). Set FLARE_ERGO_CPU_MOE_FORCE_COLD=5:206 ONLY if running unpatched Mia Layer 5.
export FLARE_ERGO_CPU_MOE_FORCE_COLD="${FLARE_ERGO_CPU_MOE_FORCE_COLD:-}"

# Optional runtime files (only exported when present so Flare never fails on absent optional JSONs):
if [ -n "${FLARE_ERGO_EXL3_PIN_FILE:-}" ]; then
  export FLARE_ERGO_EXL3_PIN_FILE
elif [ -f "${SHM_DIR}/prior_work_pin_v1.json" ]; then
  export FLARE_ERGO_EXL3_PIN_FILE="${SHM_DIR}/prior_work_pin_v1.json"
fi
if [ -n "${FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE:-}" ]; then
  export FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE
elif [ -f "${SHM_DIR}/ergo_sensitivity_v1.json" ]; then
  export FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE="${SHM_DIR}/ergo_sensitivity_v1.json"
fi

# R2-P2-3: Place Selene prefix cache on NUMA node 1 via `numactl --preferred=1` (Helios's explicit
# mbind(MPOL_PREFERRED, node 0) keeps MappedHost GPU weight arenas & mailboxes pinned on NUMA 0!).
# If numactl is unavailable, cap default prefix cache to 192G so NUMA 0 retains >200 GiB headroom.
if command -v numactl >/dev/null 2>&1; then
  PREFIX_CACHE_MEMORY="${PREFIX_CACHE_MEMORY:-384G}"
  LAUNCH_PREFIX=(numactl --preferred=1 --physcpubind="${FLARE_CPUS}")
  echo "[deploy] Launching Flare on GPUs 0,1,2,3 (CPUs ${FLARE_CPUS}, numactl --preferred=1, prefix-cache=${PREFIX_CACHE_MEMORY})..."
else
  PREFIX_CACHE_MEMORY="${PREFIX_CACHE_MEMORY:-192G}"
  LAUNCH_PREFIX=(taskset -c "${FLARE_CPUS}")
  echo "[deploy] WARN: numactl not found; capping default prefix-cache to ${PREFIX_CACHE_MEMORY} to protect NUMA-0 headroom."
fi

# R2-P0-1 + R2-P1-1: Use `flare run` with valid flags, and DO NOT `exec` so EXIT trap always reaps sidecar!
"${LAUNCH_PREFIX[@]}" "${FLARE_BIN}" run "${CORE_PATH}" \
  --gpus 0,1,2,3 \
  --host "${FLARE_HOST}" \
  --port "${FLARE_PORT}" \
  --prefix-cache-memory "${PREFIX_CACHE_MEMORY}" \
  "$@" &
FLARE_PID=$!

# Forward signals cleanly and wait for Flare; EXIT trap stops ergo-cpu-moe even on `kill -9 $FLARE_PID`.
wait "${FLARE_PID}"
