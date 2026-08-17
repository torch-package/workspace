#!/usr/bin/env bash
set -euo pipefail

if [[ "$EUID" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

datasets=/zoomai/video/yin.zhu/datasets
source="$datasets/cv-corpus-26.0-2026-06-12"
root="$datasets/common_voice"
target="$root/${source##*/}"

[[ -d "$source" ]] || {
  printf 'ERROR: Common Voice source is missing: %s\n' "$source" >&2
  exit 1
}
[[ -d "$source/en" && -d "$source/zh-CN" ]] || {
  printf 'ERROR: source lacks the expected en and zh-CN corpora: %s\n' "$source" >&2
  exit 1
}

umask 022
if [[ -e "$root" ]]; then
  [[ -d "$root" ]] || {
    printf 'ERROR: Common Voice target is not a directory: %s\n' "$root" >&2
    exit 1
  }
  [[ -z "$(find "$root" -mindepth 1 -maxdepth 1 -print -quit)" ]] || {
    printf 'ERROR: Common Voice target root is not empty: %s\n' "$root" >&2
    exit 1
  }
else
  mkdir "$root"
fi
mv "$source" "$target"

[[ -d "$target/en" && -d "$target/zh-CN" ]] || {
  printf 'ERROR: relocated corpus is incomplete: %s\n' "$target" >&2
  exit 1
}

printf 'relocated=%s\n' "$target"
stat -c 'mode=%a owner=%U:%G path=%n' "$root" "$target" "$target/en" "$target/zh-CN"
