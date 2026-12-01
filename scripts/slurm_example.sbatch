#!/bin/bash
# Example SLURM job (edit partition/account for your cluster, e.g. TACC).
#SBATCH -J foc-qwen3-8b
#SBATCH -p gpu-a100            # <-- your GPU partition
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HOME=${HF_HOME:-$SCRATCH/hf}
bash scripts/run_model.sh Qwen/Qwen3-8B
