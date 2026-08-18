#!/usr/bin/env bash
set -euo pipefail

# US task nodes run as root on the shared NFS mount. Keep newly materialized
# validation views readable and writable from the development machine.
umask 0000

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
if [[ "$tokenizer" == "glm4" && -n "${WORKSPACE_PYTHON:-}" ]]; then
  # GLM4 uses the isolated US wmt19-tts-glm4 environment, which predates the
  # shared by-profile index and must be selected by its explicit interpreter.
  :
else
  jobs_require_profile "jobs/wmt19/qwen_tts/source_speech_tokenizer.sh" "$profile"
fi
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"
if "$WORKSPACE_PYTHON" -m scripts.wmt19.qwen_tts.source_speech_tokenizer \
  produce \
  --tokenizer "$tokenizer" \
  --device cuda:0 \
  "$@"; then
  catalog="${STATIC_HOME}/datasets/wmt19/text_to_speech/qwen/cycle-v3/tokenizer/${tokenizer}/validation/catalog.json"
  if [[ -f "$catalog" ]]; then
    chmod 0644 "$catalog"
    printf 'development-readable catalog: %s\n' "$catalog"
  fi
else
  status=$?
  exit "$status"
fi
