#!/usr/bin/env bash
set -Eeuo pipefail
umask 0022

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

echo "EMILIA_COMPOSE_VALIDATE_BOOTSTRAP location=${LOCATION:-unset} profile=${WORKSPACE_PROFILE_ID:-unset} python=${WORKSPACE_PYTHON:-unset}" >&2
# speech-to-speech MonolingualCodecDataset is imported by the validator.
export PYTHONPATH="${REPOS_ROOT}/speech-to-speech/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$WORKSPACE_PYTHON" -m scripts.emilia.validate_seg1693_compose "$@"
