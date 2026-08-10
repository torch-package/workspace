#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.bpe \
  --variant "$QWEN_TTS_SPEAKER_GRID_VARIANT" \
  "$@"
