#!/usr/bin/env bash
set -euo pipefail

# Repair Seed-TTS HF source-cache ownership under ANYDATASET_HOME.
# MLP materializers write root-owned trees + FileLock sidecars that block
# yin.zhu readers on the login node. Log under share5 for audit.

owner_uid=1030
owner_gid=1030
cache_sources=${STATIC_HOME}/anydataset/cache/sources
log_root=${DYNAMIC_HOME}/debug/seed-tts-src-perm
mkdir -p "$log_root"
log="$log_root/repair-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$log") 2>&1

printf 'repair_start log=%s\n' "$log"
printf 'identity uid=%s euid=%s gid=%s egid=%s user=%s\n' \
  "$(id -u)" "$(id -u)" "$(id -g)" "$(id -g)" "$(id -un)"
id
umask

if [[ "$(id -u)" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0); got %s\n' "$(id -u)" >&2
  exit 1
fi

if [[ ! -d "$cache_sources" ]]; then
  printf 'ERROR: missing AnyDataset source cache root: %s\n' "$cache_sources" >&2
  exit 1
fi

mapfile -t seed_dirs < <(
  find "$cache_sources" -mindepth 2 -maxdepth 2 -type d -name 'yuekai___seed_tts' | sort
)
if ((${#seed_dirs[@]} == 0)); then
  printf 'ERROR: no yuekai___seed_tts source caches under %s\n' "$cache_sources" >&2
  exit 1
fi

roots=()
for seed_dir in "${seed_dirs[@]}"; do
  roots+=("$(dirname "$seed_dir")")
done
printf 'repair_roots %s\n' "${roots[*]}"

printf 'parent_before '; stat -c 'mode=%a owner=%u:%g path=%n' "$cache_sources" || true
chown "$owner_uid:$owner_gid" "$cache_sources"
chmod 775 "$cache_sources"
printf 'parent_after '; stat -c 'mode=%a owner=%u:%g path=%n' "$cache_sources" || true

for root in "${roots[@]}"; do
  printf 'root_start path=%s\n' "$root"
  printf 'root_before '; stat -c 'mode=%a owner=%u:%g path=%n' "$root" || true
  find "$root" -name '*.lock' -type f -print -delete || true
  chown -R "$owner_uid:$owner_gid" "$root"
  find "$root" -type d -exec chmod 775 {} +
  find "$root" -type f -exec chmod 664 {} +
  printf 'root_after '; stat -c 'mode=%a owner=%u:%g path=%n' "$root" || true
  find "$root" -maxdepth 4 -printf 'mode=%m owner=%u:%g path=%p\n' | head -40
done

for root in "${roots[@]}"; do
  owner="$(stat -c '%u' "$root")"
  if [[ "$owner" != "$owner_uid" ]]; then
    printf 'ERROR: root owner still %s (want %s): %s\n' "$owner" "$owner_uid" "$root" >&2
    exit 1
  fi
  leftover="$(find "$root" ! -user "$owner_uid" -printf '%p\n' | head -20 || true)"
  if [[ -n "$leftover" ]]; then
    printf 'ERROR: leftover non-owner paths under %s:\n%s\n' "$root" "$leftover" >&2
    exit 1
  fi
done

printf 'repair_complete log=%s\n' "$log"
