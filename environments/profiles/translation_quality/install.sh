#!/usr/bin/env bash
set -euo pipefail

environments_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "$environments_dir/_common/install.sh" translation_quality "$@"
