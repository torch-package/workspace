#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_reject_options \
  "jobs/wmt19/qwen_tts/source_validation_speech.sh" \
  --split \
  --root \
  --speaker-id \
  -- \
  "$@"
jobs_require_profile "jobs/wmt19/qwen_tts/source_validation_speech.sh" "vllm_omni"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.source_speech produce \
  --split validation \
  --speaker-id vivian \
  --speaker-id ryan \
  --max-concurrency 4 \
  --batch-size 4 \
  --max-new-samples 3981 \
  --fragment-samples 64 \
  --num-workers 0 \
  --write-workers 1 \
  --write-prefetch 2 \
  "$@"
