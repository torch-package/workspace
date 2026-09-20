#!/usr/bin/env bash
set -euo pipefail

# GLM4 staging prune. Run as root: early US runs left root-owned batch trees.

if [[ "${EUID}" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

owner_uid=1030
owner_gid=1030
output_dir=${STATIC_HOME}/datasets/emilia_tokenized/glm4/en/train
staging_root=${DYNAMIC_HOME}/anydataset/materialize/emilia_tokenized/glm4/en/train

[[ -d "$staging_root" ]] || {
  printf 'ERROR: staging root is missing: %s\n' "$staging_root" >&2
  exit 1
}
[[ -f "$output_dir/catalog.json" ]] || {
  printf 'ERROR: catalog is missing: %s\n' "$output_dir/catalog.json" >&2
  exit 1
}

# Fix ownership for active staging only; do not chown historical quarantine trees.
chown "$owner_uid:$owner_gid" "$staging_root"
find "$staging_root" -mindepth 1 -maxdepth 1 ! -name '.quarantine-*' -exec chown -R "$owner_uid:$owner_gid" {} +
find "$staging_root" -mindepth 1 -maxdepth 1 ! -name '.quarantine-*' -type d -exec chmod 775 {} +
find "$staging_root" -mindepth 1 -maxdepth 1 ! -name '.quarantine-*' -type f -exec chmod 664 {} +

"$WORKSPACE_PYTHON" -m scripts.emilia.prune_tokenized_staging \
  --output-dir "$output_dir" \
  --staging-dir "$staging_root" \
  --drop-frontier \
  "$@"

chown "$owner_uid:$owner_gid" "$staging_root"
find "$staging_root" -mindepth 1 -maxdepth 1 ! -name '.quarantine-*' -exec chown -R "$owner_uid:$owner_gid" {} +

printf 'glm4_staging_prune_complete\n'
