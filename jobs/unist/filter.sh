#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "\${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.unist.filter "$@"
