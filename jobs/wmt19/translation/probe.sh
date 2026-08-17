#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/wmt19/translation/probe.sh" qwen_translation
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

arguments=()
if [[ -n "${WMT19_TRANSLATION_ROOT:-}" ]]; then
  arguments+=(--root "$WMT19_TRANSLATION_ROOT")
fi
if [[ -n "${WMT19_TRANSLATION_STAGING_DIR:-}" ]]; then
  arguments+=(--staging-dir "$WMT19_TRANSLATION_STAGING_DIR")
fi

wall_timeout="${WMT19_TRANSLATION_PROBE_WALL_TIMEOUT:-120}"
if [[ ! "$wall_timeout" =~ ^[1-9][0-9]*$ ]]; then
  echo "WMT19_TRANSLATION_PROBE_WALL_TIMEOUT must be a positive integer: $wall_timeout" >&2
  exit 2
fi

cd "$WORKSPACE_ROOT"

# The Python reader's timeout starts only after the store has opened. Guard the
# whole process because a blocked NFS catalog read can otherwise remain in D
# state before Python can enforce that timeout.
command=("$WORKSPACE_PYTHON" -m scripts.wmt19.translation_filter read)
if (( ${#arguments[@]} )); then
  command+=("${arguments[@]}")
fi
command+=("$@")
if command -v timeout >/dev/null 2>&1; then
  exec timeout --signal=TERM --kill-after=10s "${wall_timeout}s" "${command[@]}"
fi
exec "${command[@]}"
