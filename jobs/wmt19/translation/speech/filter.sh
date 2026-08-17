#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/wmt19/translation/speech/filter.sh" speech_quality
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

if [[ $# -lt 1 ]]; then
  echo "usage: jobs/wmt19/translation/speech/filter.sh {status|produce} [options...]" >&2
  exit 2
fi

command="$1"
shift
arguments=()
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
exec "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_speech_quality_filter "$command" \
  ${arguments[@]+"${arguments[@]}"} \
  "$@"
