#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "usage: jobs/wmt19/qwen_tts/translation_speech.sh {zh-en|en-zh} [producer options...]" >&2
  exit 2
fi

branch="$1"
shift

source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/wmt19/qwen_tts/translation_speech.sh" qwen_torch
jobs_reject_options \
  "jobs/wmt19/qwen_tts/translation_speech.sh" \
  --provider \
  -- \
  "$@"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=(
  produce
  --branch "$branch"
  --provider qwen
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
if [[ -n "${WMT19_QWEN_SPEECH_LINEAGE:-}" ]]; then
  arguments+=(--qwen-lineage "$WMT19_QWEN_SPEECH_LINEAGE")
fi

cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_speech \
  "${arguments[@]}" \
  "$@"
