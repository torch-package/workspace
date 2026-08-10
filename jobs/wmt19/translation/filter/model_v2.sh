#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

root="${WMT19_TRANSLATION_ROOT:-${QWEN_TTS_DATASETS_HOME}/wmt19/machine_translation/qwen3-0.6b/train}"
datasets_parent="${QWEN_TTS_DATASETS_HOME%/datasets}"
staging_dir="${WMT19_TRANSLATION_STAGING_DIR:-${datasets_parent}/anydataset/staging/wmt19-machine-translation-qwen3-0.6b/train}"

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_filter \
  --root "$root" \
  --staging-dir "$staging_dir" \
  "$@"
