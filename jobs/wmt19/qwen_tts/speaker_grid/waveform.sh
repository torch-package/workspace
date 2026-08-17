#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_reject_options \
  "jobs/wmt19/qwen_tts/speaker_grid/waveform.sh" \
  --offset \
  --limit \
  --split \
  --raw-source \
  --source-filter \
  --role \
  --speaker-id \
  --output-dir \
  --staging-dir \
  -- \
  "$@"
jobs_require_profile "jobs/wmt19/qwen_tts/speaker_grid/waveform.sh" "qwen_torch"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.speaker_grid produce \
  --offset 0 \
  --limit 10000 \
  --speaker-id vivian \
  --speaker-id ryan \
  --batch-size 32 \
  --num-workers 4 \
  --prefetch-factor 2 \
  --write-workers 2 \
  --write-prefetch 4 \
  --fragment-samples 64 \
  "$@"
