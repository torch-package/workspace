#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

INPUT_ROOT="${WMT19_QWEN_TTS_ROLE_SPEAKER_ROOT:-${DYNAMIC_HOME}/datasets/wmt19_qwen_tts_role_speaker/train_0_1000}"
OUTPUT_ROOT="${WMT19_QWEN_TTS_ROLE_SPEAKER_BICODEC_ROOT:-${DYNAMIC_HOME}/datasets/wmt19_qwen_tts_role_speaker_bicodec/train_0_1000}"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" scripts/prepare_qwen_tts_codec_view.py \
  --input-root "$INPUT_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --codec bicodec \
  --devices "${WMT19_QWEN_TTS_BICODEC_DEVICES:-auto}" \
  "$@"
