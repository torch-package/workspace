#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/common_voice/filter/longcat_duration.sh" longcat
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"
for language in en zh-CN; do
  "$WORKSPACE_PYTHON" -m scripts.common_voice.longcat_duration_filter \
    --language "$language" \
    --split "${COMMON_VOICE_SPLIT:-train}" \
    --max-seconds "${COMMON_VOICE_MAX_SECONDS:-30}" \
    --device "${COMMON_VOICE_FILTER_DEVICE:-cpu}" \
    --batch-size "${COMMON_VOICE_FILTER_BATCH_SIZE:-1024}" \
    --num-workers "${COMMON_VOICE_FILTER_NUM_WORKERS:-0}" \
    --commit-samples "${COMMON_VOICE_FILTER_COMMIT_SAMPLES:-100000}" \
    --write-workers "${COMMON_VOICE_FILTER_WRITE_WORKERS:-1}"
done
