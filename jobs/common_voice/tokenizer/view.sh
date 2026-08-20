#!/usr/bin/env bash
set -euo pipefail

# US task nodes run as root on the shared mounts. Keep generated stores and
# planning sidecars readable from the development machine.
umask 0022

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "usage: jobs/common_voice/tokenizer/view.sh {bicodec|glm4} [producer options...]" >&2
  exit 2
fi

tokenizer="$1"
shift
split="${COMMON_VOICE_SPLIT:-train}"
case "$split" in
  train|dev|test|validated|invalidated|other) ;;
  *)
    echo "jobs/common_voice/tokenizer/view.sh: unsupported Common Voice split: $split" >&2
    exit 2
    ;;
esac
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
case "$tokenizer" in
  bicodec) profile="bicodec"; batch_size=24; max_batch_memory=55000 ;;
  glm4) profile="glm4"; batch_size=32; max_batch_memory=1000000 ;;
  *)
    echo "jobs/common_voice/tokenizer/view.sh: unsupported tokenizer $tokenizer" >&2
    exit 2
    ;;
esac
if [[ "$tokenizer" == "glm4" && -n "${WORKSPACE_PYTHON:-}" ]]; then
  # The US GLM4 runtime predates the shared by-profile index. Its explicit
  # venv is selected by the submit adapter and must not trigger profile activation.
  :
else
  jobs_require_profile "jobs/common_voice/tokenizer/view.sh" "$profile"
fi
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

source_root="${COMMON_VOICE_SOURCE_ROOT:-${STATIC_HOME}/datasets/common_voice}"
costs_root="${DYNAMIC_HOME}/debug/common-voice-tokenizer-costs"
costs_file="${costs_root}/zh-CN-${split}-${tokenizer}.json"
mkdir -p "$costs_root"

if [[ ! -s "$costs_file" ]]; then
  "$WORKSPACE_PYTHON" -m scripts.common_voice.bicodec_costs \
    --root "$source_root" \
    --language zh-CN \
    --split "$split" \
    --tokenizer "$tokenizer" \
    --output "$costs_file"
fi

exec "$WORKSPACE_PYTHON" -m scripts.common_voice.tokenizer_view produce "$tokenizer" \
  --source-root "$source_root" \
  --language zh-CN \
  --split "$split" \
  --batch-size "$batch_size" \
  --costs-file "$costs_file" \
  --max-batch-memory "$max_batch_memory" \
  --num-workers 8 \
  --prefetch-factor 2 \
  --commit-samples 1024 \
  --write-workers 1 \
  --write-prefetch 2 \
  "$@"
