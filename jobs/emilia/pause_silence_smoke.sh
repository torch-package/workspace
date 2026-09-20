#!/usr/bin/env bash
set -Eeuo pipefail
umask 0022

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

# The aligner weights are prepared by jobs/emilia/download_forced_aligner.sh.
# The smoke must prove offline reuse and must not silently reach the Hub.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

echo "EMILIA_PAUSE_SMOKE location=${LOCATION:-unset} profile=${WORKSPACE_PROFILE_ID:-unset} python=${WORKSPACE_PYTHON:-unset}" >&2

exec "$WORKSPACE_PYTHON" -m scripts.emilia.pause_silence_analysis "$@"
