#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "usage: jobs/wmt19/qwen_tts/source_speech_tokenizer.sh {bicodec|glm4} [producer options...]" >&2
  exit 2
fi

tokenizer="$1"
shift
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
case "$tokenizer" in
  bicodec) profile="bicodec" ;;
  glm4) profile="glm4" ;;
  *)
    echo "jobs/wmt19/qwen_tts/source_speech_tokenizer.sh: unsupported tokenizer $tokenizer" >&2
    exit 2
    ;;
esac
jobs_require_profile "jobs/wmt19/qwen_tts/source_speech_tokenizer.sh" "$profile"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.source_speech_tokenizer \
  produce \
  --tokenizer "$tokenizer" \
  --device cuda:0 \
  "$@"
