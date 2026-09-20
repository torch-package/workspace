#!/usr/bin/env bash
# Delete one retired Emilia unpacked-pre-k128 tree (root-owned files).
# Usage: cleanup_unpacked_pre_k128.sh <tokenizer> <language>
set -euo pipefail

tokenizer="${1:?tokenizer}"
language="${2:?language}"
case "${tokenizer}/${language}" in
  bicodec/en | bicodec/zh | glm4/en | glm4/zh) ;;
  *)
    echo "usage: $0 {bicodec|glm4} {en|zh}" >&2
    exit 2
    ;;
esac

root="${STATIC_HOME}/datasets/emilia_tokenized/${tokenizer}/${language}/train.unpacked-pre-k128"
log_root=${DYNAMIC_HOME}/debug/emilia-pack-cleanup
mkdir -p "$log_root"
log="$log_root/cleanup-${tokenizer}-${language}-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$log") 2>&1

printf 'cleanup_start root=%s uid=%s log=%s\n' "$root" "$(id -u)" "$log"
if [[ "$(id -u)" != 0 ]]; then
  echo "ERROR: must run as root to remove root-owned segment payloads" >&2
  exit 1
fi
if [[ ! -d "$root" ]]; then
  echo "ERROR: missing $root" >&2
  exit 1
fi
# Refuse to delete the live train path.
live="${STATIC_HOME}/datasets/emilia_tokenized/${tokenizer}/${language}/train"
if [[ "$(realpath "$root")" == "$(realpath "$live" 2>/dev/null || true)" ]]; then
  echo "ERROR: refusing to delete live train root" >&2
  exit 1
fi
if [[ ! -f "${live}/catalog.json" ]]; then
  echo "ERROR: live train catalog missing; abort cleanup" >&2
  exit 1
fi

segs_root="$root/segments"
total=0
if [[ -d "$segs_root" ]]; then
  total="$(find "$segs_root" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')"
fi
printf 'segment_dirs=%s\n' "$total"

t0="$(date +%s)"
done_n=0
if [[ -d "$segs_root" ]]; then
  # Delete one segment at a time so progress is visible on NFS.
  find "$segs_root" -mindepth 1 -maxdepth 1 -type d -print0 |
    while IFS= read -r -d '' seg; do
      rm -rf "$seg"
      done_n=$((done_n + 1))
      if ((done_n % 100 == 0)) || ((done_n == total)); then
        now="$(date +%s)"
        printf 'progress deleted=%s/%s elapsed_s=%s\n' "$done_n" "$total" "$((now - t0))"
      fi
    done
fi

# Remove remaining catalog/lock files and the root itself.
rm -rf "$root"
t1="$(date +%s)"
if [[ -e "$root" ]]; then
  echo "ERROR: root still present after rm: $root" >&2
  exit 1
fi
printf 'cleanup_complete elapsed_s=%s log=%s\n' "$((t1 - t0))" "$log"
