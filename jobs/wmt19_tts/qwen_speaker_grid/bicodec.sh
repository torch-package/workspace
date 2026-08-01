#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
source "${JOB_DIR}/env.sh"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" scripts/prepare_qwen_tts_codec_view.py \
  --codec bicodec \
  --variant "$QWEN_TTS_SPEAKER_GRID_VARIANT" \
  --batch-size "${WMT19_QWEN_TTS_BICODEC_BATCH_SIZE:-8}" \
  --num-workers "${WMT19_QWEN_TTS_BICODEC_NUM_WORKERS:-4}" \
  --read-prefetch "${WMT19_QWEN_TTS_BICODEC_READ_PREFETCH:-2}" \
  --write-workers "${WMT19_QWEN_TTS_BICODEC_WRITE_WORKERS:-4}" \
  --write-prefetch "${WMT19_QWEN_TTS_BICODEC_WRITE_PREFETCH:-8}" \
  --devices "${WMT19_QWEN_TTS_BICODEC_DEVICES:-auto}" \
  "$@"
