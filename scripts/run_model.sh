#!/bin/bash
# End-to-end run for one subject model on a GPU node.
#   bash scripts/run_model.sh Qwen/Qwen3-8B [extra --set overrides...]
# Assumes the dataset was already built (python -m foc build) and, if judge.model is set,
# that a judge endpoint is serving at $JUDGE_BASE_URL.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
MODEL=${1:?model name}; shift || true
SET=(model.name="$MODEL" "$@")
python -m foc generate  --set "${SET[@]}"
python -m foc verbalize --set "${SET[@]}"
python -m foc acts      --set "${SET[@]}" --which all
python -m foc sweep     --set "${SET[@]}" --split dev
python -m foc report    --set "${SET[@]}"
echo "Dev results done. When the pre-registration is frozen, run:"
echo "  python -m foc sweep --set ${SET[*]} --split test --final && python -m foc report --set ${SET[*]}"
