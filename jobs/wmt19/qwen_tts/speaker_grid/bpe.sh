#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=()
if [[ -n "${QWEN_TTS_SPEAKER_GRID_BICODEC_ROOT:-}" ]]; then
  arguments+=(--root "$QWEN_TTS_SPEAKER_GRID_BICODEC_ROOT")
fi

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.bpe train \
  --variant "$QWEN_TTS_SPEAKER_GRID_VARIANT" \
  ${arguments[@]+"${arguments[@]}"} \
  "$@"
