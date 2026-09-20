#!/usr/bin/env bash
set -euo pipefail
JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tokenizer="${1:?usage: view.sh {bicodec|glm4} [producer options]}"
shift
case "$tokenizer" in
  bicodec) batch_size=24; max_batch_memory=55000 ;;
  glm4) batch_size=32; max_batch_memory=1000000 ;;
  *) echo "unsupported tokenizer: $tokenizer" >&2; exit 2 ;;
esac
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "common_voice/tokenizer/view.sh" "$tokenizer"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.common_voice.tokenizer_view produce "$tokenizer" \
  --language zh-CN --split train --batch-size "$batch_size" \
  --max-batch-memory "$max_batch_memory" --num-workers 8 --prefetch-factor 2 \
  --commit-samples 1024 --write-workers 1 --write-prefetch 2 "$@"
