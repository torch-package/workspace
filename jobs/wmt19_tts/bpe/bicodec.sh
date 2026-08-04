#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
source "${JOB_DIR}/../qwen_speaker_grid/env.sh"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" -m scripts.qwen_tts.bpe \
  --variant "$QWEN_TTS_SPEAKER_GRID_VARIANT" \
  "$@"
