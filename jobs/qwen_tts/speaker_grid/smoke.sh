#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

SMOKE_ROOT="${QWEN_TTS_SPEAKER_GRID_SMOKE_ROOT:-${DYNAMIC_HOME}/debug/qwen_tts_speaker_grid_smoke}"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" scripts/prepare_qwen_tts_speaker_grid.py \
  --output-dir "${SMOKE_ROOT}/store" \
  --export-dir "${SMOKE_ROOT}/wavs" \
  --speaker-id vivian \
  --speaker-id ryan \
  --batch-size 2 \
  --devices "${QWEN_TTS_DEVICES:-auto}" \
  --overwrite \
  "$@"
