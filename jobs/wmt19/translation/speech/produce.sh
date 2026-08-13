#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"

if [[ $# -lt 1 ]]; then
  echo "usage: jobs/wmt19/translation/speech/produce.sh {zh-en|en-zh} [producer options...]" >&2
  exit 2
fi

branch="$1"
shift

provider="cosyvoice3"
provider_value_expected=0
for argument in "$@"; do
  if [[ "$provider_value_expected" == 1 ]]; then
    provider="$argument"
    provider_value_expected=0
  elif [[ "$argument" == --provider ]]; then
    provider_value_expected=1
  elif [[ "$argument" == --provider=* ]]; then
    provider="${argument#*=}"
  fi
done
if [[ "$provider_value_expected" == 1 ]]; then
  echo "jobs/wmt19/translation/speech/produce.sh: --provider requires a value" >&2
  exit 2
fi
case "$provider" in
  cosyvoice2|cosyvoice3) profile=cosyvoice_vllm ;;
  qwen) profile=qwen_torch ;;
  moss) profile=moss_torch ;;
  spark) profile=bicodec ;;
  *)
    echo "jobs/wmt19/translation/speech/produce.sh: unsupported provider $provider" >&2
    exit 2
    ;;
esac
jobs_require_profile "jobs/wmt19/translation/speech/produce.sh" "$profile"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=(
  produce
  --branch "$branch"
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
exec "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_speech \
  "${arguments[@]}" \
  "$@"
