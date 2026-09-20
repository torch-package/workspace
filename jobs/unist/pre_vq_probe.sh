#!/usr/bin/env bash
set -euo pipefail

log_path="${PRE_VQ_LOG_PATH:-${STATIC_HOME}/debug_unist_pre_vq_probe.log}"
set +e
JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOS_ROOT="$(cd -- "${JOB_DIR%/workspace/*}" && pwd)"
/bin/bash "$REPOS_ROOT/experiments/bicodec-to-glm4/jobs/us_unist_pre_vq_probe.sh" "$@" >"$log_path" 2>&1
status=$?
set -e
printf '\nprobe_wrapper_exit=%s\n' "$status" >>"$log_path"
exit "$status"
