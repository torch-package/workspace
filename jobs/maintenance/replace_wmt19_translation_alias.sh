#!/usr/bin/env bash
set -Eeuo pipefail

if [[ "${EUID}" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

parent=/zoomai/video/yin.zhu/datasets/wmt19/machine_translation
canonical="$parent/qwen3-0.6b"
target="$parent/qwen3-0.6b-fast-fresh2-20260812"
source_id=wmt19-zh-en-train-c8a87a86736e

[[ -d "$parent" ]] || { echo "missing parent: $parent" >&2; exit 2; }
[[ -d "$target" && ! -L "$target" ]] || {
  echo "target must be a real directory: $target" >&2
  exit 2
}
[[ -d "$target/train" ]] || { echo "target train store is missing: $target/train" >&2; exit 2; }
[[ -d "$canonical" && ! -L "$canonical" ]] || {
  echo "canonical must be the expected real directory: $canonical" >&2
  exit 2
}

expected_files=(
  "$canonical/train/sources.json"
  "$canonical/train/.sources.lock"
  "$canonical/train/sources/$source_id/branches/en-zh/catalog.json"
  "$canonical/train/sources/$source_id/branches/en-zh/.producer.lock"
  "$canonical/train/sources/$source_id/branches/zh-en/catalog.json"
  "$canonical/train/sources/$source_id/branches/zh-en/.producer.lock"
)
for path in "${expected_files[@]}"; do
  [[ -f "$path" ]] || { echo "expected metadata file is missing: $path" >&2; exit 2; }
done
actual_file_count="$(find -P "$canonical" -type f | wc -l | tr -d ' ')"
[[ "$actual_file_count" == "${#expected_files[@]}" ]] || {
  echo "refusing to replace non-empty translation store: files=$actual_file_count expected=${#expected_files[@]}" >&2
  find -P "$canonical" -type f -print >&2
  exit 1
}

printf 'removing empty metadata-only store: %s\n' "$canonical"
rm -rf -- "$canonical"
ln -s -- "$target" "$canonical"

[[ -L "$canonical" ]] || { echo "alias was not created: $canonical" >&2; exit 1; }
[[ "$(readlink -f "$canonical")" == "$(readlink -f "$target")" ]] || {
  echo "alias target mismatch: $canonical" >&2
  exit 1
}
ls -ld "$canonical" "$target"
printf 'alias_created=%s -> %s\n' "$canonical" "$target"
