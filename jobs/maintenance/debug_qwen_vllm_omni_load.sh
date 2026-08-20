#!/usr/bin/env bash
set -Eeuo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

umask 0000
log_path="${QWEN_VLLM_OMNI_LOAD_LOG:?QWEN_VLLM_OMNI_LOAD_LOG is required}"
mkdir -p "$(dirname -- "$log_path")"
exec > >(tee -a "$log_path") 2>&1

export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
model="${QWEN_VLLM_OMNI_MODEL:-Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice}"
revision="${QWEN_VLLM_OMNI_REVISION:?QWEN_VLLM_OMNI_REVISION is required}"
python_bin="${WORKSPACE_PYTHON:?WORKSPACE_PYTHON is required}"

echo "started=$(date -u +%FT%TZ)"
echo "python=$python_bin"
echo "model=$model"
echo "revision=$revision"
echo "HF_HOME=${HF_HOME:-}"
echo "HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-}"

export QWEN_VLLM_OMNI_MODEL="$model"
export QWEN_VLLM_OMNI_REVISION="$revision"
timeout --kill-after=30s 3600s "$python_bin" \
  "$WORKSPACE_ROOT/scripts/tts/debug_qwen_vllm_omni_load.py"

echo "finished=$(date -u +%FT%TZ)"
