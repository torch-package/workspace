#!/usr/bin/env bash
set -euo pipefail
JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "emilia/glm4_input_features.sh" "glm4"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.emilia.glm4_input_features produce --batch-size 8 --shard-samples 256 "$@"
