#!/usr/bin/env bash
set -euo pipefail

# UniST was downloaded by a root-owned US job.  Repair only the cache roots
# needed by the UniST reader; do not recursively traverse unrelated datasets.
anydataset_cache=${STATIC_HOME}/anydataset/cache
hf_repo=${STATIC_HOME}/huggingface/hub/datasets--cmots--UniST
hf_lock=${STATIC_HOME}/huggingface/hub/.locks/datasets--cmots--UniST

if [[ "$EUID" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

for path in "$anydataset_cache" "$hf_repo" "$hf_lock"; do
  [[ -e "$path" ]] || {
    printf 'ERROR: required UniST cache path is missing: %s\n' "$path" >&2
    exit 1
  }
done

# AnyDataset must be able to create a new source-cache entry.  The Hugging
# Face repo and lock tree also need recursive ownership because datasets may
# update refs and lock files while reusing the downloaded parquet snapshot.
chown 1030:1030 "$anydataset_cache" "$anydataset_cache/sources"
chown -R 1030:1030 "$hf_repo" "$hf_lock"

for path in "$anydataset_cache" "$anydataset_cache/sources" "$hf_repo" "$hf_lock"; do
  stat -c 'mode=%a owner=%U:%G path=%n' "$path"
done
printf 'UniST cache permission repair complete.\n'
