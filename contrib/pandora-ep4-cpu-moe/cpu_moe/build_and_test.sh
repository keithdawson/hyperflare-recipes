#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
g++ -std=c++20 -O3 -Wall -Wextra -Werror -pthread -static-libstdc++ -static-libgcc \
    "${SCRIPT_DIR}/ergo_cpu_moe_daemon.cpp" -o "${SCRIPT_DIR}/ergo-cpu-moe"
g++ -std=c++20 -O3 -Wall -Wextra -Werror \
    "${SCRIPT_DIR}/exl3_unit_test.cpp" -o "${SCRIPT_DIR}/exl3-unit-test"
echo "=== EXL3 kernel unit test (add fixture dirs from tools/exl3ref as arguments for real-expert checks) ==="
"${SCRIPT_DIR}/exl3-unit-test" ${EXL3_FIXTURES:-}
echo "=== Single-pool --self-test (MXFP4 + EXL3) ==="
"${SCRIPT_DIR}/ergo-cpu-moe" --self-test
echo "=== Dual-pool --self-test --fake-numa (MXFP4 + EXL3) ==="
"${SCRIPT_DIR}/ergo-cpu-moe" --self-test --fake-numa ${EXL3_FIXTURES:+--exl3-fixtures "${EXL3_FIXTURES// /,}"}
echo "=== Dual-pool --bench --fake-numa (MXFP4) ==="
"${SCRIPT_DIR}/ergo-cpu-moe" --bench --format mxfp4 --fake-numa --numa0-cpus 0-7 --numa1-cpus none
echo "=== Dual-pool --bench --fake-numa (EXL3) ==="
"${SCRIPT_DIR}/ergo-cpu-moe" --bench --format exl3 --fake-numa --numa0-cpus 0-7 --numa1-cpus none
