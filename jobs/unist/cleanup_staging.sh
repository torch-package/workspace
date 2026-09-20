#!/usr/bin/env bash
set -euo pipefail
JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"
cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.anydataset_store.maintenance quarantine-staging --resource unist-reconstructed --tokenizer waveform "$@"
