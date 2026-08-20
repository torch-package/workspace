#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd -- "${JOB_DIR%/jobs/*}" && pwd)"
source "${WORKSPACE_ROOT}/jobs/env.sh"

cd "${WORKSPACE_ROOT}"
exec "${WORKSPACE_PYTHON}" -m scripts.anydataset_store.migrate_wmt19_longcat "$@"
