#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

"${STABLE_CODEC_PYTHON:-$WORKSPACE_PYTHON}" scripts/prepare_wmt19_tts_bpe.py \
  stable \
  --device "${STABLE_BPE_DEVICE:-cuda}" \
  "$@"
