#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
source "${JOB_DIR}/env.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" scripts/prepare_wmt19_qwen_tts_speaker_grid.py \
  --offset "$QWEN_TTS_SPEAKER_GRID_OFFSET" \
  --limit "$QWEN_TTS_SPEAKER_GRID_LIMIT" \
  --speaker-id "${WMT19_QWEN_TTS_SPEAKER_A:-vivian}" \
  --speaker-id "${WMT19_QWEN_TTS_SPEAKER_B:-ryan}" \
  --audio-format "${WMT19_QWEN_TTS_AUDIO_FORMAT:-opus}" \
  --opus-compression-level "${WMT19_QWEN_TTS_OPUS_COMPRESSION_LEVEL:-0.8}" \
  --batch-size "${WMT19_QWEN_TTS_BATCH_SIZE:-32}" \
  --num-workers "${WMT19_QWEN_TTS_NUM_WORKERS:-4}" \
  --prefetch-factor "${WMT19_QWEN_TTS_PREFETCH_FACTOR:-2}" \
  --write-workers "${WMT19_QWEN_TTS_WRITE_WORKERS:-2}" \
  --write-prefetch "${WMT19_QWEN_TTS_WRITE_PREFETCH:-4}" \
  --commit-samples "${WMT19_QWEN_TTS_COMMIT_SAMPLES:-64}" \
  --devices "${WMT19_QWEN_TTS_DEVICES:-auto}" \
  --dtype "${WMT19_QWEN_TTS_DTYPE:-bfloat16}" \
  --attn-implementation "${WMT19_QWEN_TTS_ATTN_IMPLEMENTATION:-flash_attention_2}" \
  "$@"
