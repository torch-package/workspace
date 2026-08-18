#!/usr/bin/env bash
set -Eeuo pipefail

umask 0000

if [[ "$EUID" != 0 ]]; then
  echo "legacy WMT19 train TTS migration must run as root" >&2
  exit 1
fi

static_root=/zoomai/video/yin.zhu/datasets/wmt19/machine_translation/qwen3-0.6b-fast-fresh2-20260812/model-v2-selection-v1/branches
legacy_root=/share5_video/users/yin.zhu/datasets/wmt19/qwen_tts/machine_translation/qwen3-0.6b/train/branches
stamp="${WMT19_TRAIN_TTS_MIGRATION_STAMP:-20260817}"

for branch in zh-en en-zh; do
  source_dir="$legacy_root/$branch"
  waveform_dir="$static_root/$branch/text_to_speech/qwen/cycle-v3/waveform"
  canonical="$waveform_dir/train"
  staging="$waveform_dir/.train-migrating-${stamp}-${branch}"

  [[ -d "$source_dir" ]] || {
    echo "missing legacy source: $source_dir" >&2
    exit 1
  }
  [[ -L "$canonical" ]] || {
    echo "canonical path is not a symlink: $canonical" >&2
    exit 1
  }
  [[ "$(readlink "$canonical")" == "$source_dir" ]] || {
    echo "canonical symlink target mismatch: $canonical" >&2
    readlink "$canonical" >&2 || true
    exit 1
  }
  if [[ -e "$staging" || -L "$staging" ]]; then
    [[ -d "$staging" && ! -L "$staging" ]] || {
      echo "staging path is not a real directory: $staging" >&2
      exit 1
    }
    echo "[$branch] resuming existing staging $staging"
  else
    mkdir -p "$staging"
  fi
  echo "[$branch] copying $source_dir -> $staging"
  rsync -a --numeric-ids "$source_dir/" "$staging/"

  verification_output="$(
    rsync -a --numeric-ids --checksum --delete --dry-run \
      --out-format='%i %n%L' "$source_dir/" "$staging/"
  )"
  if [[ -n "$verification_output" ]]; then
    echo "copy verification failed: source and staging differ for $branch" >&2
    printf '%s\n' "$verification_output" >&2
    exit 1
  fi

  # The old catalogs were root-only. Make the migrated static store readable
  # from the development machine before publishing the real path.
  find "$staging" -type d -exec chmod a+rx {} +
  find "$staging" -type f -exec chmod a+r {} +

  echo "[$branch] removing verified legacy source $source_dir"
  rm -rf -- "$source_dir"
  [[ ! -e "$source_dir" ]] || {
    echo "legacy source still exists after removal: $source_dir" >&2
    exit 1
  }

  echo "[$branch] replacing canonical symlink $canonical"
  rm -f -- "$canonical"
  mv -- "$staging" "$canonical"
  [[ -d "$canonical" && ! -L "$canonical" ]] || {
    echo "canonical migration did not produce a real directory: $canonical" >&2
    exit 1
  }
  echo "[$branch] migrated canonical=$canonical"
done

echo "migration_complete=1"
