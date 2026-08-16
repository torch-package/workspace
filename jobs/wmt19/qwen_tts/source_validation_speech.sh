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
  --max-concurrency "${QWEN_TTS_SOURCE_VALIDATION_MAX_CONCURRENCY:-4}" \
  --batch-size "${QWEN_TTS_SOURCE_VALIDATION_BATCH_SIZE:-4}" \
  --max-new-samples "${QWEN_TTS_SOURCE_VALIDATION_MAX_NEW_SAMPLES:-3981}" \
  --fragment-samples "${QWEN_TTS_SOURCE_VALIDATION_COMMIT_SAMPLES:-64}" \
  --num-workers "${QWEN_TTS_SOURCE_VALIDATION_NUM_WORKERS:-0}" \
  --write-workers "${QWEN_TTS_SOURCE_VALIDATION_WRITE_WORKERS:-1}" \
  --write-prefetch "${QWEN_TTS_SOURCE_VALIDATION_WRITE_PREFETCH:-2}" \
  "$@"
