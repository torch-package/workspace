#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

INPUT_ROOT="${WMT19_QWEN_TTS_ROLE_SPEAKER_ROOT:-${DYNAMIC_HOME}/datasets/wmt19_qwen_tts_role_speaker/train_0_1000}"
OUTPUT_ROOT="${QWEN_FIXED_SPEAKER_CODEC_ROOT:-${DYNAMIC_HOME}/datasets/qwen_fixed_speaker_codec}"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" scripts/prepare_qwen_fixed_speaker_codec.py \
  --input-root "$INPUT_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --codec bicodec \
  --speaker-id "${BICODEC_SPEAKER_ID:-vivian}" \
  --role "${BICODEC_ROLE:-target}" \
  --limit "${BICODEC_LIMIT:-1000}" \
  --device "${BICODEC_DEVICE:-cuda}" \
  "$@"
