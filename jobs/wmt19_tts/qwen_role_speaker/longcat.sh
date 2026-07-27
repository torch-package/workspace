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
OUTPUT_DIR="${WMT19_QWEN_TTS_ROLE_SPEAKER_LONGCAT_ROOT:-${DYNAMIC_HOME}/datasets/wmt19_qwen_tts_role_speaker_longcat/train_0_1000}"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" scripts/prepare_qwen_tts_codec_view.py \
  --input-root "$INPUT_DIR" \
  --output-root "$OUTPUT_DIR" \
  --codec longcat \
  --batch-size "${WMT19_QWEN_TTS_LONGCAT_BATCH_SIZE:-1}" \
  --devices "${WMT19_QWEN_TTS_LONGCAT_DEVICES:-auto}" \
  "$@"
