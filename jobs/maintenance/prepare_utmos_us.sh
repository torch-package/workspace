#!/usr/bin/env bash
set -euo pipefail

torch_home="${TORCH_HOME:-/zoomai/video/yin.zhu/models/torch}"
revision="ed25eacbfa42b99156c36ebec67a733b5dbb9b79"
hub_root="$torch_home/hub"
repository="$hub_root/tarepan_SpeechMOS_$revision"
checkpoint="$hub_root/checkpoints/utmos22_strong_step7459_v1.pt"
repository_url="https://github.com/tarepan/SpeechMOS.git"
checkpoint_url="https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt"
expected_sha256="38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff"

mkdir -p "$hub_root" "${checkpoint%/*}"

if [[ -d "$repository" ]]; then
  actual_revision="$(git -C "$repository" rev-parse HEAD 2>/dev/null || true)"
  if [[ "$actual_revision" != "$revision" ]]; then
    echo "Cached SpeechMOS repository revision mismatch: $repository" >&2
    exit 1
  fi
else
  staging_repository="$(mktemp -d "$hub_root/.SpeechMOS.XXXXXX")"
  cleanup_repository() {
    rm -rf "$staging_repository"
  }
  trap cleanup_repository EXIT
  git clone --quiet "$repository_url" "$staging_repository"
  git -C "$staging_repository" checkout --quiet --detach "$revision"
  mv "$staging_repository" "$repository"
  trap - EXIT
fi

if [[ -f "$checkpoint" ]]; then
  actual_sha256="$(sha256sum "$checkpoint" | awk '{print $1}')"
  if [[ "$actual_sha256" != "$expected_sha256" ]]; then
    echo "Cached UTMOS checkpoint SHA-256 mismatch: $checkpoint" >&2
    exit 1
  fi
else
  staging_checkpoint="$checkpoint.$$"
  cleanup_checkpoint() {
    rm -f "$staging_checkpoint"
  }
  trap cleanup_checkpoint EXIT
  curl --fail --location --retry 3 --retry-delay 5 --output "$staging_checkpoint" "$checkpoint_url"
  actual_sha256="$(sha256sum "$staging_checkpoint" | awk '{print $1}')"
  if [[ "$actual_sha256" != "$expected_sha256" ]]; then
    echo "Downloaded UTMOS checkpoint SHA-256 mismatch: $actual_sha256" >&2
    exit 1
  fi
  mv "$staging_checkpoint" "$checkpoint"
  trap - EXIT
fi

echo "Verified SpeechMOS repository: $repository"
echo "Verified UTMOS checkpoint: $checkpoint"
