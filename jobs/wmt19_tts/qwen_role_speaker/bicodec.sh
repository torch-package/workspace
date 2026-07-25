#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

export HF_HOME="${HF_HOME:-${STATIC_HOME}/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export ANYTRAIN_HOME="${ANYTRAIN_HOME:-${STATIC_HOME}/.anytrain}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,6}"

INPUT_DIR="${WMT19_QWEN_TTS_ROLE_SPEAKER_ROOT:-${DYNAMIC_HOME}/datasets/wmt19_qwen_tts_role_speaker/train_0_1000}"
OUTPUT_DIR="${WMT19_QWEN_TTS_ROLE_SPEAKER_BICODEC_ROOT:-${DYNAMIC_HOME}/datasets/wmt19_qwen_tts_role_speaker_bicodec/train_0_1000}"

cd "$WORKSPACE_ROOT"

args=(
  --input-dir "$INPUT_DIR"
  --output-dir "$OUTPUT_DIR"
  --device "${BICODEC_DEVICE:-cuda}"
)

if [[ -n "${BICODEC_LIMIT:-}" ]]; then
  args+=(--limit "$BICODEC_LIMIT")
fi

"$WORKSPACE_PYTHON" scripts/prepare_store_bicodec_sidecar.py "${args[@]}" "$@"
