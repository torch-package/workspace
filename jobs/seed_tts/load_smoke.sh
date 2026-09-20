#!/usr/bin/env bash
set -euo pipefail

umask 0022
JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LOCATION="${LOCATION:-us}"
source "$JOB_DIR/../env.sh"

cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.seed_tts.load_smoke "$@"
