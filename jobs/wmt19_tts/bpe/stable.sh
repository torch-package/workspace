#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

"$WORKSPACE_PYTHON" scripts/prepare_wmt19_tts_bpe.py \
  stable_codec \
  "$@"
