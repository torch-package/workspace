#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/common_voice/tokenizer/longcat.sh" "longcat"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.common_voice.tokenizer_view produce longcat \
  --batch-size "${COMMON_VOICE_LONGCAT_BATCH_SIZE:-8}" \
  --num-workers "${COMMON_VOICE_LONGCAT_NUM_WORKERS:-8}" \
  --prefetch-factor "${COMMON_VOICE_LONGCAT_PREFETCH_FACTOR:-2}" \
  "$@"
