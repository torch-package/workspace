#!/usr/bin/env bash
set -euo pipefail

# Repair only the blocked default Hugging Face cache.  This deliberately avoids
# recursively walking shared NFS trees while the mount is under load.
base=/share5_video/users/yin.zhu
cache_root="$base/envs/py312/huggingface"
cache_dirs=("$cache_root" "$cache_root/hub" "$cache_root/datasets")

if [[ "$EUID" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

[[ -d "$cache_root" ]] || {
  printf 'ERROR: default Hugging Face cache root is missing: %s\n' "$cache_root" >&2
  exit 1
}

umask 000
mkdir -p "$cache_root/datasets"
chmod 0777 "${cache_dirs[@]}"

printf 'scope: %s only; colddata and unrelated shared trees are excluded\n' "$cache_root"
stat -c 'mode=%a owner=%U:%G path=%n' "${cache_dirs[@]}"
printf 'maintenance complete without a recursive NFS traversal\n'
