#!/usr/bin/env bash
set -Eeuo pipefail

log() {
  printf '[%(%Y-%m-%dT%H:%M:%S%z)T] %s\n' -1 "$*" >&2
}

if [[ "${EUID}" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

canonical_root=/zoomai/video/yin.zhu/datasets/wmt19/machine_translation/qwen3-0.6b
legacy_root=/share5_video/users/yin.zhu/datasets/wmt19/qwen_tts/machine_translation/qwen3-0.6b/train/branches

for direction in zh-en en-zh; do
  canonical="$canonical_root/branches/$direction/text_to_speech/qwen/cycle-v1/waveform/train"
  expected="$legacy_root/$direction"

  log "[$direction] validate obsolete alias: $canonical"
  [[ -L "$canonical" ]] || {
    printf 'refusing to remove non-link or missing path: %s\n' "$canonical" >&2
    exit 1
  }
  [[ "$(readlink -f "$canonical")" == "$(readlink -f "$expected")" ]] || {
    printf 'refusing to remove link with unexpected target: %s\n' "$canonical" >&2
    exit 1
  }

  log "[$direction] remove obsolete cycle-v1 alias"
  rm -- "$canonical"
  [[ ! -e "$canonical" && ! -L "$canonical" ]] || {
    printf 'obsolete alias still exists: %s\n' "$canonical" >&2
    exit 1
  }
done
