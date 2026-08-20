#!/usr/bin/env bash
set -euo pipefail

# Keep profiler reports and traces readable from the development machine.
umask 0000

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${JOB_DIR%/jobs/*}"
source "$ROOT_DIR/jobs/_args.sh"
jobs_require_profile "jobs/common_voice/tokenizer/bicodec_profile.sh" "bicodec"
source "$ROOT_DIR/jobs/env.sh"

cd "$WORKSPACE_ROOT"

profile_root="${COMMON_VOICE_BICODEC_PROFILE_ROOT:-$DYNAMIC_HOME/debug/common-voice-bicodec-provider-profile}"
samples="${COMMON_VOICE_BICODEC_PROFILE_SAMPLES:-256}"
measure_samples="${COMMON_VOICE_BICODEC_PROFILE_MEASURE_SAMPLES:-}"
batch_size="${COMMON_VOICE_BICODEC_PROFILE_BATCH_SIZE:-24}"
warmup_batches="${COMMON_VOICE_BICODEC_PROFILE_WARMUP_BATCHES:-2}"
profile_batches="${COMMON_VOICE_BICODEC_PROFILE_BATCHES:-8}"
language="${COMMON_VOICE_BICODEC_PROFILE_LANGUAGE:-en}"
split="${COMMON_VOICE_BICODEC_PROFILE_SPLIT:-train}"
device="${COMMON_VOICE_BICODEC_PROFILE_DEVICE:-cuda:0}"
source_root="${COMMON_VOICE_BICODEC_PROFILE_SOURCE_ROOT:-$STATIC_HOME/datasets/common_voice}"
non_blocking="${COMMON_VOICE_BICODEC_PROFILE_NON_BLOCKING:-0}"
reader_pinned="${COMMON_VOICE_BICODEC_PROFILE_READER_PINNED:-0}"
async_pipeline="${COMMON_VOICE_BICODEC_PROFILE_ASYNC_PIPELINE:-0}"
pipeline_depth="${COMMON_VOICE_BICODEC_PROFILE_PIPELINE_DEPTH:-2}"

profile_args=(
  --report "$profile_root/report.json"
  --trace "$profile_root/provider-trace.json"
  --source-root "$source_root"
  --language "$language"
  --split "$split"
  --device "$device"
  --samples "$samples"
  --batch-size "$batch_size"
  --warmup-batches "$warmup_batches"
  --profile-batches "$profile_batches"
)
if [[ -n "$measure_samples" ]]; then
  profile_args+=(--measure-samples "$measure_samples")
fi
if [[ "$non_blocking" == "1" ]]; then
  profile_args+=(--non-blocking)
fi
if [[ "$reader_pinned" == "1" ]]; then
  profile_args+=(--reader-pinned)
fi
if [[ "$async_pipeline" == "1" ]]; then
  profile_args+=(--async-pipeline --pipeline-depth "$pipeline_depth")
fi

mkdir -p "$profile_root"
exec "$WORKSPACE_PYTHON" -m scripts.common_voice.bicodec_provider_profile "${profile_args[@]}"
