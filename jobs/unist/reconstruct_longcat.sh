#!/usr/bin/env bash
set -euo pipefail

# Durable modes so non-root readers can consume the shared store (container writes as root).
umask 0000

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/unist/reconstruct_longcat.sh" "longcat"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

if [[ "${WORKSPACE_ACTIVE_PROFILE_ID:-}" != "longcat" ]]; then
  echo "reconstruct_longcat.sh requires the longcat runtime; active profile is ${WORKSPACE_ACTIVE_PROFILE_ID:-unset}" >&2
  exit 2
fi
echo "unist_reconstruction_bootstrap stage=longcat profile=$WORKSPACE_ACTIVE_PROFILE_ID python=$WORKSPACE_PYTHON"
export PYTHONPATH="$WORKSPACE_ROOT:$WORKSPACE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$WORKSPACE_PYTHON" -m scripts.unist.bicodec_reconstruction \
  produce longcat \
  --device cuda:0 \
  --batch-size 1 \
  --commit-samples 1024 \
  --num-workers 2 \
  --write-workers 2 \
  --write-prefetch 4 \
  --follow \
  "$@"
