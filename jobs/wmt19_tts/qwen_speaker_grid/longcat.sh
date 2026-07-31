#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

OFFSET="${WMT19_QWEN_TTS_OFFSET:-0}"
LIMIT="${WMT19_QWEN_TTS_LIMIT:-10000}"
DATASET_VARIANT="train_${OFFSET}_${LIMIT}"
INPUT_DIR="${WMT19_QWEN_TTS_SPEAKER_GRID_ROOT:-${WMT19_QWEN_TTS_DATASETS_HOME}/wmt19_qwen_tts_speaker_grid/${DATASET_VARIANT}}"
OUTPUT_DIR="${WMT19_QWEN_TTS_SPEAKER_GRID_LONGCAT_ROOT:-${WMT19_QWEN_TTS_DATASETS_HOME}/wmt19_qwen_tts_speaker_grid_longcat/${DATASET_VARIANT}}"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" scripts/prepare_qwen_tts_codec_view.py \
  --input-root "$INPUT_DIR" \
  --output-root "$OUTPUT_DIR" \
  --codec longcat \
  --batch-size "${WMT19_QWEN_TTS_LONGCAT_BATCH_SIZE:-1}" \
  --num-workers "${WMT19_QWEN_TTS_LONGCAT_NUM_WORKERS:-4}" \
  --read-prefetch "${WMT19_QWEN_TTS_LONGCAT_READ_PREFETCH:-2}" \
  --write-workers "${WMT19_QWEN_TTS_LONGCAT_WRITE_WORKERS:-4}" \
  --write-prefetch "${WMT19_QWEN_TTS_LONGCAT_WRITE_PREFETCH:-8}" \
  --devices "${WMT19_QWEN_TTS_LONGCAT_DEVICES:-auto}" \
  "$@"
