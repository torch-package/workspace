#!/usr/bin/env bash
set -euo pipefail

# The isolated materialization and its runtime reports are diagnostic artifacts
# shared with the development machine.
umask 0000

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${JOB_DIR%/jobs/*}"
source "$ROOT_DIR/jobs/_args.sh"
jobs_require_profile "jobs/common_voice/tokenizer/bicodec_pipeline_profile.sh" "bicodec"
source "$ROOT_DIR/jobs/env.sh"

cd "$WORKSPACE_ROOT"

profile_root="${COMMON_VOICE_BICODEC_PIPELINE_PROFILE_ROOT:-$DYNAMIC_HOME/debug/common-voice-bicodec-pipeline-profile}"
source_root="${COMMON_VOICE_BICODEC_PIPELINE_PROFILE_SOURCE_ROOT:-$STATIC_HOME/datasets/common_voice}"
samples="${COMMON_VOICE_BICODEC_PIPELINE_PROFILE_SAMPLES:-1000}"

mkdir -p "$profile_root"
# Keep this probe's run-summary beside its isolated store instead of on a
# task-node-local cache mount, where the development machine cannot inspect it.
export ANYDATASET_HOME="$profile_root/anydataset-run"
exec "$WORKSPACE_PYTHON" -m scripts.common_voice.tokenizer_view produce bicodec \
  --root "$profile_root/store" \
  --source-root "$source_root" \
  --language en \
  --split train \
  --device cuda:0 \
  --max-new-samples "$samples" \
  --batch-size 24 \
  --max-batch-memory 55000 \
  --num-workers 8 \
  --prefetch-factor 2 \
  --commit-samples 1024 \
  --write-workers 1 \
  --write-prefetch 2 \
  "$@"
