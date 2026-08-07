#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
source "${JOB_DIR}/../../wmt19/qwen_tts/speaker_grid/env.sh"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.bpe \
  --variant "$QWEN_TTS_SPEAKER_GRID_VARIANT" \
  "$@"
