#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

if [[ $# -lt 1 ]]; then
  echo "usage: jobs/wmt19/translation/qwen3.sh {zh-en|en-zh} [producer options...]" >&2
  exit 2
fi

branch="$1"
shift
if [[ "$branch" != "zh-en" && "$branch" != "en-zh" ]]; then
  echo "unknown WMT19 translation branch: $branch" >&2
  exit 2
fi

arguments=(--branch "$branch")
if [[ -n "${WMT19_TRANSLATION_ROOT:-}" ]]; then
  arguments+=(--root "$WMT19_TRANSLATION_ROOT")
fi
if [[ -n "${WMT19_TRANSLATION_STAGING_DIR:-}" ]]; then
  arguments+=(--staging-dir "$WMT19_TRANSLATION_STAGING_DIR")
fi

cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.wmt19.translation \
  "${arguments[@]}" \
  "$@"
