#!/usr/bin/env bash
set -euo pipefail

# Durable modes so non-root readers can consume the shared store (container writes as root).
umask 0000

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/unist/reconstruct_waveform.sh" "bicodec"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

if [[ "${WORKSPACE_ACTIVE_PROFILE_ID:-}" != "bicodec" ]]; then
  echo "reconstruct_waveform.sh requires the bicodec runtime; active profile is ${WORKSPACE_ACTIVE_PROFILE_ID:-unset}" >&2
  exit 2
fi
if ! "$WORKSPACE_PYTHON" -c 'import sparktts' >/dev/null 2>&1; then
  echo "reconstruct_waveform.sh requires Spark-TTS in the bicodec runtime; do not launch this stage with WORKSPACE_PROFILE_ID=glm4" >&2
  exit 2
fi
echo "unist_reconstruction_bootstrap stage=waveform profile=$WORKSPACE_ACTIVE_PROFILE_ID python=$WORKSPACE_PYTHON"
export PYTHONPATH="$WORKSPACE_ROOT:$WORKSPACE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$WORKSPACE_PYTHON" -m scripts.unist.bicodec_reconstruction \
  produce waveform \
  --device cuda:0 \
  --batch-size 80 \
  --commit-samples 1024 \
  "$@"
