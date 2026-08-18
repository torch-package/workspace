#!/usr/bin/env bash
set -Eeuo pipefail

umask 0000

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

log_path="${WMT19_FILTER_VIEW_PROBE_LOG:-/share5_video/users/yin.zhu/debug/wmt19-filter-view-probe.log}"
mkdir -p "$(dirname -- "$log_path")"
exec > >(tee -a "$log_path") 2>&1

root_args=()
if [[ -n "${WMT19_TRANSLATION_ROOT:-}" ]]; then
  root_args+=(--root "$WMT19_TRANSLATION_ROOT")
fi
if [[ -n "${WMT19_TRANSLATION_STAGING_DIR:-}" ]]; then
  root_args+=(--staging-dir "$WMT19_TRANSLATION_STAGING_DIR")
fi

echo "probe_start=$(date -u +%FT%TZ) host=$(hostname)"
echo "python=$WORKSPACE_PYTHON"
echo "translation_root=${WMT19_TRANSLATION_ROOT:-}"

cd "$WORKSPACE_ROOT"
timeout --kill-after=10s 180s \
  jobs/wmt19/translation/filter/model_v2.sh read \
  "${root_args[@]}" \
  --branch both \
  --samples 2 \
  --timeout 90 \
  --poll-interval 1 \
  --split train

echo "probe_finish=$(date -u +%FT%TZ)"
