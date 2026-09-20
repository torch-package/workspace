#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/unist/reconstruct_glm4.sh" "glm4"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

if [[ "${WORKSPACE_ACTIVE_PROFILE_ID:-}" != "glm4" ]]; then
  echo "reconstruct_glm4.sh requires the glm4 runtime; active profile is ${WORKSPACE_ACTIVE_PROFILE_ID:-unset}" >&2
  exit 2
fi
export GLM4_VOICE_SOURCE_ROOT="${GLM4_VOICE_SOURCE_ROOT:-$REPOS_ROOT/third_party/glm4-voice-source}"
if [[ ! -f "$GLM4_VOICE_SOURCE_ROOT/speech_tokenizer/modeling_whisper.py" ]]; then
  echo "reconstruct_glm4.sh requires a valid GLM-4-Voice checkout: $GLM4_VOICE_SOURCE_ROOT" >&2
  exit 2
fi
echo "unist_reconstruction_bootstrap stage=glm4 profile=$WORKSPACE_ACTIVE_PROFILE_ID python=$WORKSPACE_PYTHON source=$GLM4_VOICE_SOURCE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.unist.bicodec_reconstruction \
  produce glm4 \
  --device cuda:0 \
  --batch-size 8 \
  --num-workers 8 \
  --prefetch-factor 2 \
  --commit-samples 1024 \
  --follow \
  "$@"
