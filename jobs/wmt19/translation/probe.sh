#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/wmt19/translation/probe.sh" qwen_translation
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=()
if [[ -n "${WMT19_TRANSLATION_ROOT:-}" ]]; then
  arguments+=(--root "$WMT19_TRANSLATION_ROOT")
fi
if [[ -n "${WMT19_TRANSLATION_STAGING_DIR:-}" ]]; then
  arguments+=(--staging-dir "$WMT19_TRANSLATION_STAGING_DIR")
fi

cd "$WORKSPACE_ROOT"

exec "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_api_probe \
  ${arguments[@]+"${arguments[@]}"} \
  "$@"
