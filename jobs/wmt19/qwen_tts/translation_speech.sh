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

arguments=(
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
  arguments+=(--root "$WMT19_TRANSLATION_SPEECH_ROOT")
fi
if [[ -n "${WMT19_TRANSLATION_SPEECH_STAGING_DIR:-}" ]]; then
  arguments+=(--staging-dir "$WMT19_TRANSLATION_SPEECH_STAGING_DIR")
fi
if [[ -n "${WMT19_QWEN_SPEECH_LINEAGE:-}" ]]; then
  arguments+=(--qwen-lineage "$WMT19_QWEN_SPEECH_LINEAGE")
fi

cd "$WORKSPACE_ROOT"
exec "$factory_python" -m scripts.wmt19.qwen_tts.translation_speech \
  "${arguments[@]}" \
  "$@"
