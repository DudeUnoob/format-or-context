#!/bin/bash
# Serve the rewriter (and/or judge) as an OpenAI-compatible endpoint with vLLM.
#   bash scripts/serve_rewriter.sh meta-llama/Llama-3.3-70B-Instruct 8000 4
set -euo pipefail
MODEL=${1:-meta-llama/Llama-3.3-70B-Instruct}; PORT=${2:-8000}; TP=${3:-4}
exec vllm serve "$MODEL" --port "$PORT" --tensor-parallel-size "$TP" --max-model-len 8192
