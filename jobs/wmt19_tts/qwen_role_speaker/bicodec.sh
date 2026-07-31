#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

OFFSET="${WMT19_QWEN_TTS_OFFSET:-0}"
LIMIT="${WMT19_QWEN_TTS_LIMIT:-10000}"
DATASET_VARIANT="train_${OFFSET}_${LIMIT}"
INPUT_ROOT="${WMT19_QWEN_TTS_ROLE_SPEAKER_ROOT:-${WMT19_QWEN_TTS_DATASETS_HOME}/wmt19_qwen_tts_role_speaker/${DATASET_VARIANT}}"
OUTPUT_ROOT="${WMT19_QWEN_TTS_ROLE_SPEAKER_BICODEC_ROOT:-${WMT19_QWEN_TTS_DATASETS_HOME}/wmt19_qwen_tts_role_speaker_bicodec/${DATASET_VARIANT}}"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" scripts/prepare_qwen_tts_codec_view.py \
  --input-root "$INPUT_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --codec bicodec \
  --batch-size "${WMT19_QWEN_TTS_BICODEC_BATCH_SIZE:-8}" \
  --num-workers "${WMT19_QWEN_TTS_BICODEC_NUM_WORKERS:-4}" \
  --read-prefetch "${WMT19_QWEN_TTS_BICODEC_READ_PREFETCH:-2}" \
  --write-workers "${WMT19_QWEN_TTS_BICODEC_WRITE_WORKERS:-4}" \
  --write-prefetch "${WMT19_QWEN_TTS_BICODEC_WRITE_PREFETCH:-8}" \
  --devices "${WMT19_QWEN_TTS_BICODEC_DEVICES:-auto}" \
  "$@"
