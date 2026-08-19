#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/unist/performance.sh" "longcat"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.unist.performance \
  --device cuda:0 \
  --samples 1024 \
  --commit-samples 64 \
  --telemetry-interval 1 \
  "$@"
