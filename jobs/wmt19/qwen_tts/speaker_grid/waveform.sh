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
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=()
if [[ -n "${QWEN_TTS_SPEAKER_GRID_ROOT:-}" ]]; then
  arguments+=(--output-dir "$QWEN_TTS_SPEAKER_GRID_ROOT")
fi

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.speaker_grid produce \
  ${arguments[@]+"${arguments[@]}"} \
  --offset "$QWEN_TTS_SPEAKER_GRID_OFFSET" \
  --limit "$QWEN_TTS_SPEAKER_GRID_LIMIT" \
  --speaker-id "${QWEN_TTS_SPEAKER_A:-vivian}" \
  --speaker-id "${QWEN_TTS_SPEAKER_B:-ryan}" \
  --batch-size "${QWEN_TTS_BATCH_SIZE:-32}" \
  --num-workers "${QWEN_TTS_NUM_WORKERS:-4}" \
  --prefetch-factor "${QWEN_TTS_PREFETCH_FACTOR:-2}" \
  --write-workers "${QWEN_TTS_WRITE_WORKERS:-2}" \
  --write-prefetch "${QWEN_TTS_WRITE_PREFETCH:-4}" \
  --fragment-samples "${QWEN_TTS_COMMIT_SAMPLES:-64}" \
  "$@"
