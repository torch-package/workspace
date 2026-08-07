#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
source "${JOB_DIR}/env.sh"


cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.wmt19_speaker_grid \
  --offset "$QWEN_TTS_SPEAKER_GRID_OFFSET" \
  --limit "$QWEN_TTS_SPEAKER_GRID_LIMIT" \
  --speaker-id "${QWEN_TTS_SPEAKER_A:-vivian}" \
  --speaker-id "${QWEN_TTS_SPEAKER_B:-ryan}" \
  --audio-format "${QWEN_TTS_AUDIO_FORMAT:-opus}" \
  --opus-compression-level "${QWEN_TTS_OPUS_COMPRESSION_LEVEL:-0.8}" \
  --batch-size "${QWEN_TTS_BATCH_SIZE:-32}" \
  --num-workers "${QWEN_TTS_NUM_WORKERS:-4}" \
  --prefetch-factor "${QWEN_TTS_PREFETCH_FACTOR:-2}" \
  --write-workers "${QWEN_TTS_WRITE_WORKERS:-2}" \
  --write-prefetch "${QWEN_TTS_WRITE_PREFETCH:-4}" \
  --commit-samples "${QWEN_TTS_COMMIT_SAMPLES:-64}" \
  --devices "${QWEN_TTS_DEVICES:-auto}" \
  --dtype "${QWEN_TTS_DTYPE:-bfloat16}" \
  --attn-implementation "${QWEN_TTS_ATTN_IMPLEMENTATION:-flash_attention_2}" \
  "$@"
