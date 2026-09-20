#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/unist/profile_waveform.sh" "bicodec"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"
# The platform launcher may inherit WORKSPACE_ENV_INITIALIZED, in which case
# jobs/env.sh intentionally skips its PYTHONPATH setup. Keep this profiler
# bound to the checkout that launched it.
export PYTHONPATH="$WORKSPACE_ROOT:$WORKSPACE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
echo "unist_profile_bootstrap workspace=$WORKSPACE_ROOT python=$WORKSPACE_PYTHON"
echo "unist_profile_bootstrap module=$(test -f "$WORKSPACE_ROOT/src/zhuyin/datasets/unist_reconstruction.py" && echo present || echo missing)"
profile_root_default="$DYNAMIC_HOME/debug/unist-reconstruction-profile/waveform"
profile_root="${UNIST_RECONSTRUCTION_PROFILE_ROOT:-$profile_root_default}"
mkdir -p "$profile_root"
exec "$WORKSPACE_PYTHON" -m scripts.unist.reconstruction_profile waveform \
  --report "$profile_root/report.json" \
  --trace "$profile_root/provider-trace.json" \
  --device cuda:0 \
  --samples 256 \
  --batch-sizes 1,2,4,8 \
  --warmup-batches 2 \
  --measure-batches 8 \
  --telemetry-interval 1 \
  "$@"
