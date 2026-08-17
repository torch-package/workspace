#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/qwen_tts/speaker_grid/smoke.sh" "qwen_torch"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.qwen_tts.speaker_grid_smoke \
  --speaker-id vivian \
  --speaker-id ryan \
  --batch-size 2 \
  "$@"
