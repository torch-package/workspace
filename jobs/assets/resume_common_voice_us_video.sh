#!/usr/bin/env bash
set -euo pipefail

ARCHIVE="${COMMON_VOICE_ARCHIVE:-/zoomai/video/yin.zhu/datasets/.downloads/zh-CN/common-voice-scripted-speech-26-0-chines-18e98647.tar.gz}"
ROOT="${COMMON_VOICE_FAST_ROOT:-/zoomai/video/yin.zhu/datasets}"
EXPECTED_SHA256="${COMMON_VOICE_ARCHIVE_SHA256:-}"

[[ -r "$ARCHIVE" ]] || {
  echo "Common Voice archive is missing or unreadable: $ARCHIVE" >&2
  exit 1
}
command -v python3 >/dev/null 2>&1 || {
  echo "python3 is required for extraction progress" >&2
  exit 1
}
[[ -d "$ROOT" ]] || {
  echo "Common Voice extraction root is missing: $ROOT" >&2
  exit 1
}
[[ "$EXPECTED_SHA256" =~ ^[0-9a-fA-F]{64}$ ]] || {
  echo "COMMON_VOICE_ARCHIVE_SHA256 must be a 64-character SHA-256 digest" >&2
  exit 2
}

actual_sha256="$(sha256sum "$ARCHIVE" | awk '{print $1}')"
if [[ "$actual_sha256" != "$EXPECTED_SHA256" ]]; then
  echo "Common Voice archive checksum mismatch" >&2
  echo "expected: $EXPECTED_SHA256" >&2
  echo "actual:   $actual_sha256" >&2
  exit 1
fi
echo "archive checksum: verified"
echo "extracting: $ARCHIVE"

# Keep files already extracted by the interrupted task and only materialize
# missing archive members.  The archive is removed only after tar succeeds.
stream_archive_with_progress() {
  local archive="$1"
  local archive_size="$2"
  python3 - "$archive" "$archive_size" <<'PY'
import sys
import time

path = sys.argv[1]
total = int(sys.argv[2])
read_bytes = 0
last_report = 0.0
with open(path, "rb") as source:
    while True:
        chunk = source.read(8 * 1024 * 1024)
        if not chunk:
            break
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        read_bytes += len(chunk)
        now = time.monotonic()
        if now - last_report >= 0.5 or read_bytes == total:
            percent = 100.0 * read_bytes / total
            print(f"\rextract archive: {percent:6.2f}%", file=sys.stderr, end="", flush=True)
            last_report = now
print("archive read reached 100%; waiting for tar to finish...", file=sys.stderr)
PY
}

archive_size="$(stat -c '%s' "$ARCHIVE")"
if command -v pv >/dev/null 2>&1; then
  pv --progress --timer --eta --rate --bytes --size "$archive_size" "$ARCHIVE" \
    | tar --extract --gzip --file=- --skip-old-files --directory="$ROOT"
else
  echo "pv is unavailable; using built-in byte progress" >&2
  stream_archive_with_progress "$ARCHIVE" "$archive_size" \
    | tar --extract --gzip --file=- --skip-old-files --directory="$ROOT"
fi
rm -f -- "$ARCHIVE"
echo "Common Voice extraction and cleanup completed"
