#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${JOB_DIR%/jobs/*}" && pwd)"
source "${WORKSPACE_ROOT}/jobs/env.sh"
umask 022

output_root="${WMT19_MOSS_MIGRATE_OUTPUT_ROOT:-/zoomai/video/yin.zhu/datasets/wmt19_clean/moss_tts}"
staging_dir="${WMT19_MOSS_MIGRATE_STAGING_DIR:-${output_root}/waveform/.train.fresh.staging}"
index_cache="${WMT19_MOSS_MIGRATE_INDEX_CACHE:-${output_root}/waveform/.train.fresh.historical_export_index.sqlite3}"

if [[ -e "${staging_dir}" || -e "${index_cache}" ]]; then
  echo "fresh migration targets already exist; refusing to reuse them:" >&2
  echo "  staging=${staging_dir}" >&2
  echo "  index=${index_cache}" >&2
  exit 2
fi

echo "starting fresh migration:" >&2
echo "  output=${output_root}/waveform/train" >&2
echo "  staging=${staging_dir}" >&2
echo "  index=${index_cache}" >&2

cd "${WORKSPACE_ROOT}"
export WMT19_MOSS_MIGRATE_STAGING_DIR="${staging_dir}"
export WMT19_MOSS_MIGRATE_INDEX_CACHE="${index_cache}"
exec "${WORKSPACE_PYTHON}" -m scripts.wmt19_tts.migrate_us_export \
  --output-root "${output_root}" "$@"
