#!/usr/bin/env bash
set -Eeuo pipefail

log() {
  printf '[%(%Y-%m-%dT%H:%M:%S%z)T] %s\n' -1 "$*" >&2
}

if [[ "${EUID}" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0)\n' >&2
  exit 1
fi

translation_root=/zoomai/video/yin.zhu/datasets/wmt19/machine_translation
canonical_root="$translation_root/qwen3-0.6b"
legacy_root=/share5_video/users/yin.zhu/datasets/wmt19/qwen_tts/machine_translation/qwen3-0.6b/train/branches
selected_root="$canonical_root/model-v2-selection-v1"

log "validate canonical root: $canonical_root"
[[ -L "$canonical_root" ]] || {
  printf 'canonical translation root must be a symbolic link: %s\n' "$canonical_root" >&2
  exit 2
}
log "validate legacy root: $legacy_root"
[[ -d "$legacy_root" ]] || {
  printf 'legacy cycle-v1 branch root is missing: %s\n' "$legacy_root" >&2
  exit 2
}

for direction in zh-en en-zh; do
  target="$legacy_root/$direction"
  canonical="$selected_root/branches/$direction/text_to_speech/qwen/cycle-v3/waveform/train"

  log "[$direction] validate legacy branch: $target"
  [[ -d "$target" && ! -L "$target" ]] || {
    printf 'legacy cycle-v1 branch must be a real directory: %s\n' "$target" >&2
    exit 2
  }
  log "[$direction] validate materialized metadata"
  [[ -f "$target/catalog.json" && -d "$target/segments" ]] || {
    printf 'legacy cycle-v1 branch is not a materialized store: %s\n' "$target" >&2
    exit 2
  }

  if [[ -e "$canonical" || -L "$canonical" ]]; then
    log "[$direction] validate existing canonical link: $canonical"
    [[ -L "$canonical" ]] || {
      printf 'refusing to replace non-link canonical view: %s\n' "$canonical" >&2
      exit 1
    }
    [[ "$(readlink -f "$canonical")" == "$(readlink -f "$target")" ]] || {
      printf 'canonical link has an unexpected target: %s\n' "$canonical" >&2
      exit 1
    }
  else
    log "[$direction] create canonical parent: $(dirname -- "$canonical")"
    mkdir -p -- "$(dirname -- "$canonical")"
    log "[$direction] create link: $canonical -> $target"
    ln -s -- "$target" "$canonical"
  fi

  log "[$direction] verify link target"
  [[ -L "$canonical" ]] || {
    printf 'canonical link was not created: %s\n' "$canonical" >&2
    exit 1
  }
  [[ "$(readlink -f "$canonical")" == "$(readlink -f "$target")" ]] || {
    printf 'canonical link target mismatch: %s\n' "$canonical" >&2
    exit 1
  }
  log "[$direction] ready: $canonical -> $target"
done
