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

launcher="jobs/wmt19/translation/speech/produce.sh"
provider="$(jobs_option_value "$launcher" --provider cosyvoice3 "$@")"
load_vllm=0
for argument in "$@"; do
  if [[ "$argument" == --load-vllm ]]; then
    load_vllm=1
  fi
done
case "$provider" in
  cosyvoice2|cosyvoice3) profile=cosyvoice_vllm ;;
  qwen)
    qwen_lineage="$(jobs_option_value \
      "$launcher" \
      --qwen-lineage \
      "${WMT19_QWEN_SPEECH_LINEAGE:-cycle_v3}" \
      "$@")"
    case "$qwen_lineage" in
      cycle_v3) profile=vllm_omni ;;
      cycle_v1|random_v2|cycle_v2)
        if [[ "$load_vllm" == 1 ]]; then
          profile=vllm_omni
        else
          profile=qwen_torch
        fi
        ;;
      *)
        echo "$launcher: unsupported Qwen lineage $qwen_lineage" >&2
        exit 2
        ;;
    esac
    ;;
  moss) profile=moss_torch ;;
  spark) profile=bicodec ;;
  *)
    echo "$launcher: unsupported provider $provider" >&2
    exit 2
    ;;
esac
jobs_require_profile "$launcher" "$profile"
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
