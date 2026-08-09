#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

if [[ $# -lt 1 ]]; then
  echo "usage: jobs/s2st/producer.sh {source|translation|translation_filter|speech|speech_filter} [producer options...]" >&2
  exit 2
fi

factory="$1"
shift
if [[ "$factory" != "source" && "$factory" != "translation" && "$factory" != "translation_filter" && "$factory" != "speech" && "$factory" != "speech_filter" ]]; then
  echo "unknown S2ST factory: $factory" >&2
  exit 2
fi

cd "$WORKSPACE_ROOT"
if [[ "$factory" == "source" ]]; then
  factory_python="${S2ST_SOURCE_PYTHON:-$WORKSPACE_PYTHON}"
elif [[ "$factory" == "translation" ]]; then
  factory_python="${S2ST_TRANSLATION_PYTHON:-$WORKSPACE_PYTHON}"
elif [[ "$factory" == "translation_filter" ]]; then
  factory_python="${S2ST_TRANSLATION_FILTER_PYTHON:-$WORKSPACE_PYTHON}"
elif [[ "$factory" == "speech_filter" ]]; then
  factory_python="${S2ST_SPEECH_FILTER_PYTHON:-$WORKSPACE_PYTHON}"
else
  factory_python="${S2ST_TTS_PYTHON:-$WORKSPACE_PYTHON}"
fi
if [[ ! -x "$factory_python" ]]; then
  echo "S2ST $factory Python is not executable: $factory_python" >&2
  exit 2
fi

exec "$factory_python" -m scripts.s2st.producer "$factory" "$@"
