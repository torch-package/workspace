#!/usr/bin/env bash
# Repair UniST waveform/GLM4 catalog permissions, then pack waveform segments.
# Usage: pack_waveform_segments.sh [--group-size N]
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${JOB_DIR}/../.." && pwd)"
# shellcheck source=/dev/null
source "${WORKSPACE_ROOT}/jobs/env.sh"

group_size="${GROUP_SIZE:-128}"
while (($#)); do
  case "$1" in
    --group-size)
      group_size="${2:?--group-size requires a value}"
      shift 2
      ;;
    *)
      echo "usage: $0 [--group-size N]" >&2
      exit 2
      ;;
  esac
done

if ! [[ "${group_size}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: group-size must be a positive integer, got ${group_size}" >&2
  exit 2
fi

source_root="${STATIC_HOME}/datasets/unist_reconstructed"
output_root="${source_root}.packed-k${group_size}"
owner_uid=1030
owner_gid=1030

printf 'pack_start group_size=%s source=%s output=%s\n' \
  "${group_size}" "${source_root}" "${output_root}"
printf 'identity uid=%s euid=%s gid=%s egid=%s user=%s\n' \
  "$(id -u)" "$(id -u)" "$(id -g)" "$(id -g)" "$(id -un)"

if [[ "$(id -u)" != 0 ]]; then
  echo "ERROR: pack must run as root (uid 0) so source catalog and output ownership can be fixed" >&2
  exit 1
fi

# Fix readable ownership before pack so the packed root and source stay usable.
REPAIR_ROOTS=waveform,glm4 /bin/bash "${JOB_DIR}/repair_waveform_permissions.sh"

if [[ ! -f "${source_root}/catalog.json" ]]; then
  echo "ERROR: missing catalog: ${source_root}/catalog.json" >&2
  exit 1
fi
if [[ -e "${output_root}" ]]; then
  echo "ERROR: output already exists: ${output_root}" >&2
  exit 1
fi

segment_count="$(find "${source_root}/segments" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l | tr -d ' ')"
printf 'source_segment_count=%s\n' "${segment_count}"

# Container root can read root-owned catalogs; keep durable modes for yin.zhu.
"${WORKSPACE_PYTHON}" -m anydataset.store.maintenance \
  pack-materialization segments \
  "${source_root}" \
  "${output_root}" \
  --group-size "${group_size}" \
  --file-mode 664 \
  --directory-mode 775

printf 'pack_published output=%s\n' "${output_root}"

chown -R "${owner_uid}:${owner_gid}" "${output_root}"
find "${output_root}" -type d -exec chmod 775 {} +
find "${output_root}" -type f -exec chmod 664 {} +
if [[ -f "${output_root}/.producer.lock" ]]; then
  chmod 664 "${output_root}/.producer.lock" || true
fi

packed_count="$(find "${output_root}/segments" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l | tr -d ' ')"
printf 'packed_segment_count=%s\n' "${packed_count}"
printf 'catalog_stat '; stat -c 'mode=%a owner=%u:%g path=%n' "${output_root}/catalog.json"
printf 'source_catalog_stat '; stat -c 'mode=%a owner=%u:%g path=%n' "${source_root}/catalog.json"
printf 'pack_complete group_size=%s\n' "${group_size}"
