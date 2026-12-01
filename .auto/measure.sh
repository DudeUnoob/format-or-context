#!/bin/bash
# Benchmark for pi-autoresearch: build the 2x2 set, then score the manipulation.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
if [[ -n "${PYTHON:-}" ]]; then
    PY="$PYTHON"
elif [[ -x .venv/bin/python ]]; then
    PY=.venv/bin/python
else
    PY=python
fi
$PY -c "import foc.data.build, foc.data.quality" # fast syntax/import pre-check
printf 'TIMING start build\n'
$PY -m foc build --config configs/autoresearch.yaml > /dev/null
printf 'TIMING end build\n'
printf 'TIMING start quality\n'
$PY -m foc quality --config configs/autoresearch.yaml
printf 'TIMING end quality\n'
