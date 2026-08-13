#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${WORKSPACE_PROFILE_PYTHON:-}" ]]; then
  environments_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
  exec "$environments_dir/_common/install.sh" stable_codec "$@"
fi

echo "stable_codec is a documented legacy sidecar; current Workspace packages require Python 3.12" >&2
exit 2
