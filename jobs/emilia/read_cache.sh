#!/usr/bin/env bash
set -euo pipefail

umask 0022
JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LOCATION="${LOCATION:-us}"
source "$JOB_DIR/../env.sh"

# This probe executes a file path directly, so Python does not add the
# workspace root to sys.path the way `python -m scripts...` does.
export PYTHONPATH="$WORKSPACE_ROOT${PYTHONPATH:+:$PYTHONPATH}"

exec "$WORKSPACE_PYTHON" "$JOB_DIR/read_cache.py" "$@"
