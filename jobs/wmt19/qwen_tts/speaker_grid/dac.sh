#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/wmt19/qwen_tts/speaker_grid/dac.sh" "dac"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=()
if [[ -n "${QWEN_TTS_SPEAKER_GRID_ROOT:-}" ]]; then
  arguments+=(--input-root "$QWEN_TTS_SPEAKER_GRID_ROOT")
fi
if [[ -n "${QWEN_TTS_SPEAKER_GRID_DAC_ROOT:-}" ]]; then
  arguments+=(--output-root "$QWEN_TTS_SPEAKER_GRID_DAC_ROOT")
fi
if [[ -n "${QWEN_TTS_SPEAKER_GRID_VARIANT:-}" ]]; then
  arguments+=(--variant "$QWEN_TTS_SPEAKER_GRID_VARIANT")
fi

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.tokenizer produce \
  --tokenizer dac \
  ${arguments[@]+"${arguments[@]}"} \
  --batch-size "${QWEN_TTS_DAC_BATCH_SIZE:-1}" \
  --num-workers "${QWEN_TTS_DAC_NUM_WORKERS:-4}" \
  --read-prefetch "${QWEN_TTS_DAC_READ_PREFETCH:-2}" \
  --write-workers "${QWEN_TTS_DAC_WRITE_WORKERS:-4}" \
  --write-prefetch "${QWEN_TTS_DAC_WRITE_PREFETCH:-8}" \
  "$@"
