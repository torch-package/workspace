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
launcher="jobs/wmt19/qwen_tts/translation_speech.sh"
qwen_lineage="$(jobs_option_value \
  "$launcher" \
  --qwen-lineage \
  cycle_v3 \
  "$@")"
case "$qwen_lineage" in
  cycle_v3) profile=vllm_omni ;;
  cycle_v1|random_v2|cycle_v2) profile=qwen_torch ;;
  *)
    echo "$launcher: unsupported Qwen lineage $qwen_lineage" >&2
    exit 2
    ;;
esac
jobs_require_profile "$launcher" "$profile"
jobs_reject_options \
  "$launcher" \
  --provider \
  -- \
  "$@"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=(
  produce
  --branch "$branch"
  --provider qwen
)

cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_speech \
  "${arguments[@]}" \
  "$@"
