#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/wmt19/translation/filter/model_v2.sh" translation_quality
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

if [[ $# -lt 1 ]]; then
  echo "usage: jobs/wmt19/translation/filter/model_v2.sh {produce|status|read} [options...]" >&2
  exit 2
fi

command="$1"
shift
arguments=()
if [[ -n "${WMT19_TRANSLATION_ROOT:-}" ]]; then
  arguments+=(--root "$WMT19_TRANSLATION_ROOT")
fi
if [[ -n "${WMT19_TRANSLATION_STAGING_DIR:-}" ]]; then
  arguments+=(--staging-dir "$WMT19_TRANSLATION_STAGING_DIR")
fi

cd "$WORKSPACE_ROOT"

# The filter publishes shared decision catalogs.  The runtime asks for
# group-writable 775/664 paths; retain those modes instead of letting the
# container's usual 022 umask silently narrow them to 755/644.
umask 0002

if [[ "$command" != "produce" ]]; then
  exec "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_filter "$command" \
    ${arguments[@]+"${arguments[@]}"} \
    "$@"
fi

attempts="${WMT19_FILTER_ATTEMPTS:-3}"
retry_delay="${WMT19_FILTER_RETRY_DELAY_SECONDS:-15}"
if ! [[ "$attempts" =~ ^[1-9][0-9]*$ ]]; then
  echo "WMT19_FILTER_ATTEMPTS must be a positive integer." >&2
  exit 2
fi
if ! [[ "$retry_delay" =~ ^[0-9]+$ ]]; then
  echo "WMT19_FILTER_RETRY_DELAY_SECONDS must be a non-negative integer." >&2
  exit 2
fi

for ((attempt = 1; attempt <= attempts; attempt++)); do
  if "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_filter "$command" \
    ${arguments[@]+"${arguments[@]}"} \
    "$@"; then
    exit 0
  else
    exit_code=$?
  fi
  if (( attempt == attempts )); then
    echo "[wmt19-filter] exhausted ${attempts} attempts (last exit ${exit_code})." >&2
    exit "$exit_code"
  fi
  echo "[wmt19-filter] attempt ${attempt}/${attempts} exited ${exit_code}; retrying in ${retry_delay}s." >&2
  sleep "$retry_delay"
done
