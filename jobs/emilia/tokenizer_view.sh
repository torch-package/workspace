#!/usr/bin/env bash
set -Eeuo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

if [[ $# -lt 1 ]]; then
  echo "usage: jobs/emilia/tokenizer_view.sh {bicodec|glm4} [producer options...]" >&2
  exit 2
fi

exec "$WORKSPACE_PYTHON" -m scripts.emilia.tokenizer_view "$@"
