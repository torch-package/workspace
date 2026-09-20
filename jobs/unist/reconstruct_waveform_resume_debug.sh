#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/unist/reconstruct_waveform_resume_debug.sh" "bicodec"
# shellcheck disable=SC1091
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

# The log root depends on the resolved location homes, so it is computed after
# jobs/env.sh has exported them.
LOG_ROOT="${UNIST_RESUME_DEBUG_LOG_ROOT:-${STATIC_HOME}/debug}"
mkdir -p "$LOG_ROOT"
LOG="$LOG_ROOT/unist_resume_dbg_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "unist_resume_debug start $(date -Is)"
echo "host=$(hostname) pwd=$(pwd) user=$(id)"
df -h "$STATIC_HOME" "$DYNAMIC_HOME" "$REPOS_ROOT" || true
df -i "$DYNAMIC_HOME" | tail -n 1 || true
echo "args: $*"

cd "$WORKSPACE_ROOT"
export PYTHONPATH="$WORKSPACE_ROOT:$WORKSPACE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
echo "profile=$WORKSPACE_ACTIVE_PROFILE_ID python=$WORKSPACE_PYTHON"
"$WORKSPACE_PYTHON" -c 'import sparktts, torch; print("sparktts_ok", torch.cuda.is_available(), torch.cuda.device_count())'

ROOT="${1:-${STATIC_HOME}/datasets/unist_reconstructed}"
shift || true
echo "waveform_root=$ROOT"
ls -la "$ROOT" || true

set +e
"$WORKSPACE_PYTHON" -m scripts.unist.bicodec_reconstruction \
  produce waveform \
  --device cuda:0 \
  --waveform-root "$ROOT" \
  --batch-size 8 \
  --commit-samples 64 \
  --max-new-samples 64 \
  "$@"
rc=$?
set -e
echo "produce_exit=$rc"
echo "unist_resume_debug end $(date -Is)"
exit "$rc"
