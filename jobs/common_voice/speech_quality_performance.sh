#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${JOB_DIR%/jobs/*}"
source "$ROOT_DIR/jobs/_args.sh"
jobs_require_profile "jobs/common_voice/speech_quality_performance.sh" speech_quality
source "$ROOT_DIR/jobs/env.sh"

cd "$WORKSPACE_ROOT"

report_root="${COMMON_VOICE_SPEECH_QUALITY_REPORT_ROOT:-$DYNAMIC_HOME/debug/common-voice-speech-quality-performance}"
samples="${COMMON_VOICE_SPEECH_QUALITY_SAMPLES:-256}"
device="${COMMON_VOICE_SPEECH_QUALITY_DEVICE:-cuda:0}"
language="${COMMON_VOICE_SPEECH_QUALITY_LANGUAGE:-en}"
split="${COMMON_VOICE_SPEECH_QUALITY_SPLIT:-train}"
source_root="${COMMON_VOICE_SPEECH_QUALITY_SOURCE_ROOT:-}"
warmup_batches="${COMMON_VOICE_SPEECH_QUALITY_WARMUP_BATCHES:-1}"
repeats="${COMMON_VOICE_SPEECH_QUALITY_REPEATS:-3}"
telemetry_interval="${COMMON_VOICE_SPEECH_QUALITY_TELEMETRY_INTERVAL:-1}"

arguments=(
  --samples "$samples"
  --device "$device"
  --language "$language"
  --split "$split"
  --warmup-batches "$warmup_batches"
  --repeats "$repeats"
  --telemetry-interval "$telemetry_interval"
)
if [[ -n "$source_root" ]]; then
  arguments+=(--source-root "$source_root")
fi

for batch_size in ${COMMON_VOICE_SPEECH_QUALITY_BATCH_SIZES:-1 2 4 8 16 32}; do
  "$WORKSPACE_PYTHON" -m scripts.common_voice.speech_quality_performance \
    "${arguments[@]}" \
    --batch-size "$batch_size" \
    --report "$report_root/batch-${batch_size}.json"
done
