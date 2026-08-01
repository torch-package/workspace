#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
source "${JOB_DIR}/env.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" scripts/prepare_qwen_tts_codec_view.py \
  --codec longcat \
  --variant "$QWEN_TTS_SPEAKER_GRID_VARIANT" \
  --batch-size "${WMT19_QWEN_TTS_LONGCAT_BATCH_SIZE:-1}" \
  --num-workers "${WMT19_QWEN_TTS_LONGCAT_NUM_WORKERS:-4}" \
  --read-prefetch "${WMT19_QWEN_TTS_LONGCAT_READ_PREFETCH:-2}" \
  --write-workers "${WMT19_QWEN_TTS_LONGCAT_WRITE_WORKERS:-4}" \
  --write-prefetch "${WMT19_QWEN_TTS_LONGCAT_WRITE_PREFETCH:-8}" \
  --devices "${WMT19_QWEN_TTS_LONGCAT_DEVICES:-auto}" \
  "$@"
