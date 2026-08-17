#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/wmt19/qwen_tts/speaker_grid/glm4.sh" "glm4"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.tokenizer produce \
  --tokenizer glm4 \
  --batch-size 8 \
  --num-workers 4 \
  --read-prefetch 2 \
  --write-workers 4 \
  --write-prefetch 8 \
  "$@"
