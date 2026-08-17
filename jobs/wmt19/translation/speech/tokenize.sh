#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"

if [[ $# -lt 2 ]]; then
  echo "usage: jobs/wmt19/translation/speech/tokenize.sh {zh-en|en-zh} {bicodec|dac|glm4|longcat} [producer options...]" >&2
  exit 2
fi

branch="$1"
tokenizer="$2"
shift 2

case "$tokenizer" in
  bicodec|dac|glm4|longcat) ;;
  *)
    echo "jobs/wmt19/translation/speech/tokenize.sh: unsupported tokenizer $tokenizer" >&2
    exit 2
    ;;
esac
jobs_require_profile "jobs/wmt19/translation/speech/tokenize.sh" "$tokenizer"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=(
  produce
  --branch "$branch"
  --tokenizer "$tokenizer"
)
if [[ -n "${WMT19_TRANSLATION_ROOT:-}" ]]; then
  arguments+=(--translation-root "$WMT19_TRANSLATION_ROOT")
fi
if [[ -n "${WMT19_TRANSLATION_STAGING_DIR:-}" ]]; then
  arguments+=(--translation-staging-dir "$WMT19_TRANSLATION_STAGING_DIR")
fi
if [[ -n "${WMT19_TRANSLATION_SPEECH_ROOT:-}" ]]; then
  arguments+=(--speech-root "$WMT19_TRANSLATION_SPEECH_ROOT")
fi
if [[ -n "${WMT19_TRANSLATION_SPEECH_STAGING_DIR:-}" ]]; then
  arguments+=(--speech-staging-dir "$WMT19_TRANSLATION_SPEECH_STAGING_DIR")
fi

cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_speech_tokenizer \
  "${arguments[@]}" \
  "$@"
