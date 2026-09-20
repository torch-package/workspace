#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
# This job executes the GLM4 tokenizer and must use the verified GLM4 runtime.
# The profiler still prepares its input waveforms from UniST BiCodec views.
jobs_require_profile "jobs/unist/profile_glm4.sh" "glm4"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"
# The platform launcher may inherit WORKSPACE_ENV_INITIALIZED, in which case
# jobs/env.sh intentionally skips its PYTHONPATH setup. Keep this profiler
# bound to the checkout that launched it.
export PYTHONPATH="$WORKSPACE_ROOT:$WORKSPACE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
echo "unist_profile_bootstrap workspace=$WORKSPACE_ROOT python=$WORKSPACE_PYTHON"
echo "unist_profile_bootstrap module=$(test -f "$WORKSPACE_ROOT/src/zhuyin/datasets/unist_reconstruction.py" && echo present || echo missing)"
export GLM4_VOICE_SOURCE_ROOT="${GLM4_VOICE_SOURCE_ROOT:-$REPOS_ROOT/third_party/glm4-voice-source}"
if [[ ! -f "$GLM4_VOICE_SOURCE_ROOT/speech_tokenizer/modeling_whisper.py" ]]; then
  echo "GLM4_VOICE_SOURCE_ROOT is not a valid shared GLM-4-Voice checkout: $GLM4_VOICE_SOURCE_ROOT" >&2
  exit 2
fi
echo "unist_profile_bootstrap glm4_source=$GLM4_VOICE_SOURCE_ROOT"
profile_root_default="$DYNAMIC_HOME/debug/unist-reconstruction-profile/glm4"
profile_root="${UNIST_RECONSTRUCTION_PROFILE_ROOT:-$profile_root_default}"
mkdir -p "$profile_root"
exec "$WORKSPACE_PYTHON" -m scripts.unist.reconstruction_profile glm4 \
  --report "$profile_root/report.json" \
  --trace "$profile_root/provider-trace.json" \
  --device cuda:0 \
  --samples 256 \
  --batch-sizes 1,2,4,8,16,32 \
  --warmup-batches 2 \
  --measure-batches 8 \
  --telemetry-interval 1 \
  --waveform-timeout 1800 \
  "$@"
