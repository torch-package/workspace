#!/usr/bin/env bash
set -euo pipefail

if [[ "$EUID" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

root=/zoomai/video/yin.zhu/datasets/wmt19/text_to_speech/qwen/cycle-v3/waveform/validation
[[ -d "$root" ]] || {
  printf 'ERROR: validation waveform root is missing: %s\n' "$root" >&2
  exit 1
}

# Repair only the catalog that blocked development-machine reads. Do not change
# ownership, directories, audio payloads, or any sibling dataset.
umask 0000
catalog="$root/catalog.json"
[[ -f "$catalog" ]] || {
  printf 'ERROR: validation catalog is missing: %s\n' "$catalog" >&2
  exit 1
}
chmod 0644 "$catalog"

printf 'repaired=%s\n' "$root"
stat -c 'mode=%a owner=%U:%G path=%n' "$catalog"
