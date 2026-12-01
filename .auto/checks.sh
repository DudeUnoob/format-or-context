#!/bin/bash
# Backpressure: tests pass AND the metric/detectors were not edited (anti reward-hacking).
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c --quiet .auto/protected.sha256 || { echo "Protected file changed (metric or detectors) -- revert it."; exit 1; }
PYTHONPATH=src ${PYTHON:-python} -m pytest -q -x 2>&1 | tail -15
