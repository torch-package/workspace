#!/usr/bin/env bash
set -euo pipefail
JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.anydataset_store.maintenance resume-permissions --resource emilia-tokenized --tokenizer bicodec glm4 --language en zh "$@"
