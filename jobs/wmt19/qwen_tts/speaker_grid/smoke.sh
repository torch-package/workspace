#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=()
if [[ -n "${QWEN_TTS_SPEAKER_GRID_SMOKE_ROOT:-}" ]]; then
  arguments+=(--root "$QWEN_TTS_SPEAKER_GRID_SMOKE_ROOT")
fi

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.speaker_grid \
  "${arguments[@]}" \
  --speaker-id vivian \
  --speaker-id ryan \
  --batch-size 2 \
  --devices "${QWEN_TTS_DEVICES:-auto}" \
  --overwrite \
  "$@"
