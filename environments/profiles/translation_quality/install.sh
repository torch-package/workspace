#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${WORKSPACE_PROFILE_PYTHON:-}" ]]; then
  environments_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
  exec "$environments_dir/_common/install.sh" translation_quality "$@"
fi

: "${WORKSPACE_PROFILE_PYTHON:?common installer must set WORKSPACE_PROFILE_PYTHON}"
