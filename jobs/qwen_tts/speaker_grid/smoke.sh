#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/qwen_tts/speaker_grid/smoke.sh" "qwen_torch"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=()
if [[ -n "${QWEN_TTS_SPEAKER_GRID_SMOKE_ROOT:-}" ]]; then
  arguments+=(--root "$QWEN_TTS_SPEAKER_GRID_SMOKE_ROOT")
fi

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.qwen_tts.speaker_grid_smoke \
  ${arguments[@]+"${arguments[@]}"} \
  --speaker-id vivian \
  --speaker-id ryan \
  --batch-size 2 \
  "$@"
