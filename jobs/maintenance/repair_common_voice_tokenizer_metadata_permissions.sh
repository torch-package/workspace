#!/usr/bin/env bash
set -euo pipefail

if [[ "$EUID" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

umask 0000
roots=(
  /zoomai/video/yin.zhu/datasets/common_voice_tokenized/bicodec/en/train
  /zoomai/video/yin.zhu/datasets/common_voice_tokenized/bicodec/zh-CN/train
  /zoomai/video/yin.zhu/datasets/common_voice_tokenized/glm4/en/train
  /zoomai/video/yin.zhu/datasets/common_voice_tokenized/glm4/zh-CN/train
)

for root in "${roots[@]}"; do
  [[ -d "$root" ]] || {
    printf 'ERROR: target root is missing: %s\n' "$root" >&2
    exit 1
  }
done

find_args=()
for root in "${roots[@]}"; do
  find_args+=( "$root" )
done
find_args+=(
  -type f
  \( -name catalog.json -o -name dataset.json -o -name payload-groups.json -o -name '*.index.json' \)
)

find "${find_args[@]}" -exec chown 1030:1030 {} + -exec chmod 0644 {} +

remaining="$(find "${find_args[@]}" ! -readable -print -quit)"
if [[ -n "$remaining" ]]; then
  printf 'ERROR: metadata remains unreadable: %s\n' "$remaining" >&2
  exit 1
fi

count="$(find "${find_args[@]}" -type f | wc -l | tr -d ' ')"
printf 'repaired_metadata_files=%s\n' "$count"
stat -c 'mode=%a owner=%U:%G path=%n' "${roots[0]}/catalog.json"
