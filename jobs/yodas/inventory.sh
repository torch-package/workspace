#!/usr/bin/env bash
set -Eeuo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

exec "$WORKSPACE_PYTHON" -m scripts.yodas.inventory "$@"
