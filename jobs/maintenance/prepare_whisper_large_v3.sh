#!/usr/bin/env bash
set -euo pipefail

root="${WHISPER_ROOT:?set WHISPER_ROOT to the shared model directory}"
checkpoint="$root/large-v3.pt"
url="https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt"
expected_sha256="e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb"

mkdir -p "$root"
if [[ -f "$checkpoint" ]]; then
  actual_sha256="$(sha256sum "$checkpoint" | awk '{print $1}')"
  if [[ "$actual_sha256" == "$expected_sha256" ]]; then
    echo "Whisper large-v3 checkpoint already verified: $checkpoint"
    exit 0
  fi
  echo "Existing Whisper checkpoint has unexpected SHA-256: $checkpoint" >&2
  exit 1
fi

staging="$root/.large-v3.pt.$$"
cleanup() {
  rm -f "$staging"
}
trap cleanup EXIT

echo "Downloading pinned Whisper large-v3 checkpoint to $checkpoint"
curl --fail --location --retry 3 --retry-delay 5 --output "$staging" "$url"
actual_sha256="$(sha256sum "$staging" | awk '{print $1}')"
if [[ "$actual_sha256" != "$expected_sha256" ]]; then
  echo "Downloaded Whisper checkpoint SHA-256 mismatch: $actual_sha256" >&2
  exit 1
fi
mv "$staging" "$checkpoint"
echo "Verified Whisper large-v3 checkpoint: $checkpoint"
