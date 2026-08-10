#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

if [[ $# -lt 1 ]]; then
  echo "usage: jobs/wmt19/qwen_tts/translation_speech.sh {zh-en|en-zh} [producer options...]" >&2
  exit 2
fi

branch="$1"
shift
if [[ "$branch" != "zh-en" && "$branch" != "en-zh" ]]; then
  echo "unknown WMT19 translation speech branch: $branch" >&2
  exit 2
fi

factory_python="${WMT19_QWEN_TTS_PYTHON:-${S2ST_TTS_PYTHON:-$WORKSPACE_PYTHON}}"
if [[ ! -x "$factory_python" ]]; then
  echo "WMT19 Qwen TTS Python is not executable: $factory_python" >&2
  exit 2
fi

translation_root="${WMT19_TRANSLATION_ROOT:-${QWEN_TTS_DATASETS_HOME}/wmt19/machine_translation/qwen3-0.6b/train}"
speech_root="${WMT19_TRANSLATION_SPEECH_ROOT:-${QWEN_TTS_DATASETS_HOME}/wmt19/qwen_tts/machine_translation/qwen3-0.6b-random-speaker-v1/train}"
staging_dir="${WMT19_TRANSLATION_SPEECH_STAGING_DIR:-${DYNAMIC_HOME}/anydataset/staging/wmt19-qwen-translation-speech-random-speaker-v1/train}"

cd "$WORKSPACE_ROOT"
exec "$factory_python" -m scripts.wmt19.qwen_tts.translation_speech \
  --branch "$branch" \
  --provider qwen \
  --translation-root "$translation_root" \
  --root "$speech_root" \
  --staging-dir "$staging_dir" \
  "$@"
