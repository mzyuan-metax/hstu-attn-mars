#!/usr/bin/env bash
# One-click functional test entry for hstu-attn-mars (Mars HTHPCC).
#
# Run conditions:
#   - Mars GPU machine with the Mars torch + hcTriton stack (HPCC_PATH
#     auto-exported below; each test script also self-exports it).
#   - GPU card selection via CUDA_VISIBLE_DEVICES (default 1 on the test
#     machine; GPU0 may host external services — do not touch).
#   - Track B (vendor oracle comparison) runs only when the vendor oracle
#     venv exists; otherwise it is skipped.
#   - hcTriton JIT compiles kernels on first run (heavy): the toolchain
#     program timeout is raised below.
#
# Usage (from anywhere):
#   bash mars/tests/run_all.sh [our-venv-python] [vendor-venv-python]
# Defaults: /home/test/venv-hstu/bin/python  /home/test/venv-hstu-vendor/bin/python
#
# SPDX-License-Identifier: Apache-2.0
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export PATH="$HPCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONDONTWRITEBYTECODE=1

# The dedicated venvs borrow torch/hcTriton from a shared environment via
# PYTHONPATH (see AGENTS.md §4.5); auto-add the known shared location when
# PYTHONPATH is unset.
if [ -z "${PYTHONPATH:-}" ] && [ -d "$HOME/fa-venv/lib/python3.12/site-packages" ]; then
  export PYTHONPATH="$HOME/fa-venv/lib/python3.12/site-packages"
fi

OURS_PY="${1:-/home/test/venv-hstu/bin/python}"
VENDOR_PY="${2:-/home/test/venv-hstu-vendor/bin/python}"
WORK="${HSTU_TEST_WORK:-/tmp/hstu-test}"
mkdir -p "$WORK"

rc=0
step() { echo; echo "==== [run_all] $* ===="; }

step "1/4 CPU unit tests (reference semantics; no GPU needed)"
"$OURS_PY" "$HERE/test_reference_cpu.py" || rc=1

step "2/4 GPU track A: kernels vs fp32 torch reference"
"$OURS_PY" "$HERE/test_gpu_track_a.py" || rc=1

step "3/4 GPU track B: dump battery (this port)"
"$OURS_PY" "$HERE/dump_hstu.py" --out "$WORK/dump-ours" || rc=1

if [ -x "$VENDOR_PY" ]; then
  step "4/4 GPU track B: dump battery (vendor oracle) + compare"
  "$VENDOR_PY" "$HERE/dump_hstu.py" --out "$WORK/dump-vendor" || rc=1
  "$OURS_PY" "$HERE/compare_dumps.py" "$WORK/dump-vendor" "$WORK/dump-ours" || rc=1
else
  step "4/4 skipped: vendor oracle venv not found at $VENDOR_PY"
fi

echo
if [ "$rc" -eq 0 ]; then
  echo "[run_all] ALL TRACKS PASSED"
else
  echo "[run_all] FAILURES PRESENT (rc=$rc) — see logs above"
fi
exit "$rc"