#!/usr/bin/env bash
set -euo pipefail
umask 0002

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/wmt19/translation/filter/both.sh" translation_quality

log_stage() {
  printf '[wmt19-filter][%s][pid=%s] %s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${BASHPID:-$$}" "$*" >&2
}

log_stage "wrapper_start argc=$#"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
log_stage "environment_ready python=${WORKSPACE_PYTHON} root=${WORKSPACE_ROOT} profile=${WORKSPACE_PROFILE_ID}"

root_args=()
if [[ -n "${WMT19_TRANSLATION_ROOT:-}" ]]; then
  root_args+=(--root "$WMT19_TRANSLATION_ROOT")
fi
if [[ -n "${WMT19_TRANSLATION_STAGING_DIR:-}" ]]; then
  root_args+=(--staging-dir "$WMT19_TRANSLATION_STAGING_DIR")
fi

run_branch() {
  local branch="$1"
  shift
  log_stage "branch=${branch} before_python_exec args=$#"
  "$WORKSPACE_PYTHON" -m scripts.wmt19.translation_filter \
    produce "${root_args[@]}" \
    --branch "$branch" \
    --device cuda:0 \
    "$@"
}

log_stage "launching_branches_sequentially branches=zh-en,en-zh"
if run_branch zh-en "$@"; then
  zh_status=0
else
  zh_status=$?
fi
log_stage "branch_finished branch=zh-en status=${zh_status}"
if [[ "$zh_status" != 0 ]]; then
  exit 1
fi

if run_branch en-zh "$@"; then
  en_status=0
else
  en_status=$?
fi
log_stage "branch_finished branch=en-zh status=${en_status}"
if [[ "$en_status" != 0 ]]; then
  exit 1
fi
