#!/usr/bin/env bash
set -Eeuo pipefail
umask 0022

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

echo "EMILIA_DOWNLOAD_ALIGNER location=${LOCATION:-unset} profile=${WORKSPACE_PROFILE_ID:-unset} python=${WORKSPACE_PYTHON:-unset}" >&2

exec "$WORKSPACE_PYTHON" -m scripts.emilia.download_forced_aligner "$@"
