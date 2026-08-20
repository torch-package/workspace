#!/usr/bin/env bash
set -euo pipefail

# US task nodes write shared translation-speech stores as root. Keep new
# catalogs and segments readable from the development host.
umask 0000

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "usage: jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh {bicodec|dac|glm4|longcat} [producer options...]" >&2
  exit 2
fi

tokenizer="$1"
shift

source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
case "$tokenizer" in
  bicodec|dac|glm4|longcat) ;;
  *)
    echo "jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh: unsupported tokenizer $tokenizer" >&2
    exit 2
    ;;
esac
jobs_require_profile "jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh" "$tokenizer"
jobs_reject_options \
  "jobs/wmt19/qwen_tts/translation_speech_tokenizer.sh" \
  --provider \
  --branch \
  --branches \
  --tokenizer \
  -- \
  "$@"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=(
  produce
  --branches zh-en en-zh
  --provider qwen
  --tokenizer "$tokenizer"
)
case "$tokenizer" in
  bicodec)
    arguments+=(--batch-size 24)
    ;;
  glm4)
    arguments+=(--batch-size 16)
    ;;
esac

cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_speech_tokenizer \
  "${arguments[@]}" \
  "$@"
