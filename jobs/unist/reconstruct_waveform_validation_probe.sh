#!/usr/bin/env bash
set -euo pipefail

log_path="${UNIST_VALIDATION_LOG_PATH:-${STATIC_HOME}/debug_unist_waveform_validation.log}"
set +e
JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
/bin/bash "$JOB_DIR/reconstruct_waveform.sh" "$@" >"$log_path" 2>&1
status=$?
set -e
printf '\nvalidation_waveform_wrapper_exit=%s\n' "$status" >>"$log_path"
exit "$status"
