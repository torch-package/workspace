#!/usr/bin/env bash
set -euo pipefail

# Emilia's map-style Hugging Face cache was created by root-owned US jobs.
# Repair only FileLock and AnyDataset source-cache ownership so
# Emilia(language="en").load() can be opened from the development host.
# Do not re-download, and do not recurse into Arrow shards or Hub blobs.

if [[ "${EUID}" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

owner_uid=1030
owner_gid=1030
hf_home=${STATIC_HOME}/huggingface
anydataset_root=${STATIC_HOME}/anydataset
datasets_root="$hf_home/datasets"
amphion_root="$datasets_root/amphion___emilia-dataset"
hub_locks="$hf_home/hub/.locks"
# Old path kept as reverse symlinks after the shared-HF merge.
legacy_hf_home=${STATIC_HOME}/datasets/emilia/hf_home

for path in "$anydataset_root" "$datasets_root" "$amphion_root"; do
  [[ -e "$path" ]] || {
    printf 'ERROR: required Emilia cache path is missing: %s\n' "$path" >&2
    exit 1
  }
done
if [[ ! -L "$legacy_hf_home/datasets" ]] && [[ ! -d "$legacy_hf_home/datasets" ]]; then
  printf 'WARN: legacy reverse path missing: %s/datasets\n' "$legacy_hf_home" >&2
fi

printf 'repair_start hf_home=%s anydataset=%s\n' "$hf_home" "$anydataset_root"

# AnyDataset source cache is small and must be writable for FileLock.
chown -R "$owner_uid:$owner_gid" "$anydataset_root"

# Lock files live directly under the datasets cache root.
chown "$owner_uid:$owner_gid" "$datasets_root"
find "$datasets_root" -maxdepth 1 -type f -name '*.lock' \
  -exec chown "$owner_uid:$owner_gid" {} +

# Config directories and metadata may be updated during an offline reuse-cache
# open. Arrow shards stay untouched.
find "$amphion_root" -type d -exec chown "$owner_uid:$owner_gid" {} +
find "$amphion_root" -type f \( -name '*.json' -o -name '*.lock' -o -name '*.txt' \) \
  -exec chown "$owner_uid:$owner_gid" {} +

if [[ -d "$hub_locks" ]]; then
  chown -R "$owner_uid:$owner_gid" "$hub_locks"
fi

printf 'repair_complete\n'
stat -c 'mode=%a owner=%U:%G path=%n' \
  "$anydataset_root" \
  "$anydataset_root/cache/sources" \
  "$datasets_root" \
  "$amphion_root"
find "$datasets_root" -maxdepth 1 -type f -name '*default-aaeac5498c666406*.lock' \
  -exec stat -c 'mode=%a owner=%U:%G path=%n' {} +
find "$anydataset_root/cache/sources" -type f -name '*.lock' \
  -exec stat -c 'mode=%a owner=%U:%G path=%n' {} +
printf 'arrow_owner_unchanged\n'
stat -c 'mode=%a owner=%U:%G path=%n' \
  "$amphion_root/default-b354dd27a00d0042/0.0.0/d7f2f7340a6385696f3766c8049fa920a4707c07/emilia-dataset-en-00000-of-02177.arrow"
