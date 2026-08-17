#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/wmt19/translation/qwen3_both.sh" qwen_translation
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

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
  "$WORKSPACE_PYTHON" -m scripts.wmt19.translation produce \
    "${root_args[@]}" \
    --branch "$branch" \
    --split validation \
    --device cuda:0 \
    "$@"
}

run_branch zh-en "$@" &
zh_pid=$!
run_branch en-zh "$@" &
en_pid=$!

terminate_other() {
  local pid="$1"
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
  fi
}

set +e
wait "$zh_pid"
zh_status=$?
if [[ "$zh_status" != 0 ]]; then
  terminate_other "$en_pid"
fi
wait "$en_pid"
en_status=$?
if [[ "$en_status" != 0 ]]; then
  terminate_other "$zh_pid"
fi
set -e

if [[ "$zh_status" != 0 || "$en_status" != 0 ]]; then
  exit 1
fi
