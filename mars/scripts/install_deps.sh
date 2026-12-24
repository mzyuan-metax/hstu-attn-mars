#!/usr/bin/env bash
# Install hstu-attn-mars dependencies (offline-aware).
#
# Usage:
#   bash mars/scripts/install_deps.sh [wheelhouse-dir] [python]
#
# Modes:
#   - wheelhouse-dir given (or ./wheelhouse exists next to the tree root):
#     offline install — pip --no-index --find-links <wheelhouse> (air-gapped
#     real-card machines).
#   - otherwise: fall back to the configured pip index (online).
#
# Dependencies (mars/requirements.txt): Mars-build torch + hcTriton triton,
# provided as platform wheels; on a provisioned machine they are usually
# already present (shared environment) — the script is idempotent and will
# report "already satisfied" without changes.
#
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WH="${1:-}"
PY="${2:-python3}"

if [ -z "$WH" ] && [ -d "$ROOT/wheelhouse" ]; then
  WH="$ROOT/wheelhouse"
fi

REQ="$ROOT/mars/requirements.txt"

if [ -n "$WH" ] && [ -d "$WH" ]; then
  echo "[install_deps] offline mode: wheelhouse=$WH"
  "$PY" -m pip install --no-index --find-links "$WH" -r "$REQ"
else
  echo "[install_deps] online mode: using configured pip index"
  "$PY" -m pip install -r "$REQ"
fi

echo "[install_deps] done"