#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

"${UNICODEC_PYTHON:-$WORKSPACE_PYTHON}" -m scripts.wmt19_tts.codec_view unicodec "$@"
