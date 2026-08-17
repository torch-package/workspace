#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/common_voice/tokenizer/longcat.sh" "longcat"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.common_voice.tokenizer_view produce longcat \
  --batch-size 8 \
  --num-workers 8 \
  --prefetch-factor 2 \
  "$@"
