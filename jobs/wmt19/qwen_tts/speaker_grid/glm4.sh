#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
source "${JOB_DIR}/env.sh"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.tokenizer \
  --tokenizer glm4 \
  --variant "$QWEN_TTS_SPEAKER_GRID_VARIANT" \
  --batch-size "${QWEN_TTS_GLM4_BATCH_SIZE:-8}" \
  --num-workers "${QWEN_TTS_GLM4_NUM_WORKERS:-4}" \
  --read-prefetch "${QWEN_TTS_GLM4_READ_PREFETCH:-2}" \
  --write-workers "${QWEN_TTS_GLM4_WRITE_WORKERS:-4}" \
  --write-prefetch "${QWEN_TTS_GLM4_WRITE_PREFETCH:-8}" \
  --devices "${QWEN_TTS_GLM4_DEVICES:-auto}" \
  "$@"
