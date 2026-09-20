#!/usr/bin/env bash
set -euo pipefail

# Staging fragments were written as root during early materializer runs. Run
# this maintenance task as root so quarantine moves succeed, then hand the tree
# back to the owning user for resume/produce.

if [[ "${EUID}" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

owner_uid=1030
owner_gid=1030
staging_root=${DYNAMIC_HOME}/anydataset/materialize/emilia_tokenized/bicodec/en/train

[[ -d "$staging_root" ]] || {
  printf 'ERROR: staging root is missing: %s\n' "$staging_root" >&2
  exit 1
}

chown -R "$owner_uid:$owner_gid" "$staging_root"
find "$staging_root" -type d -exec chmod 775 {} +
find "$staging_root" -type f -exec chmod 664 {} +

"$WORKSPACE_PYTHON" -m scripts.emilia.prune_tokenized_staging --drop-frontier "$@"

chown -R "$owner_uid:$owner_gid" "$staging_root"
find "$staging_root" -type d -exec chmod 775 {} +
find "$staging_root" -type f -exec chmod 664 {} +

printf 'staging_prune_complete\n'
