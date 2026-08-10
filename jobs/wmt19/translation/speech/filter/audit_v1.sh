#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

translation_root="${WMT19_TRANSLATION_ROOT:-${QWEN_TTS_DATASETS_HOME}/wmt19/machine_translation/qwen3-0.6b/train}"
speech_root="${WMT19_TRANSLATION_SPEECH_V1_ROOT:-${QWEN_TTS_DATASETS_HOME}/wmt19/qwen_tts/machine_translation/qwen3-0.6b/train}"

cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_speech_filter \
  --translation-root "$translation_root" \
  --root "$speech_root" \
  "$@"
