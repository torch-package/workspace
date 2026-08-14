#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/wmt19/qwen_tts/speaker_grid/bpe.sh" "bicodec"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=()
if [[ -n "${QWEN_TTS_SPEAKER_GRID_BICODEC_ROOT:-}" ]]; then
  arguments+=(--root "$QWEN_TTS_SPEAKER_GRID_BICODEC_ROOT")
fi
if [[ -n "${QWEN_TTS_SPEAKER_GRID_VARIANT:-}" ]]; then
  arguments+=(--variant "$QWEN_TTS_SPEAKER_GRID_VARIANT")
fi

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.bpe train \
  ${arguments[@]+"${arguments[@]}"} \
  "$@"
