#!/usr/bin/env bash
set -Eeuo pipefail

# AnyDataset's WritePermissions are intentionally umask-respecting.  This job
# writes root-owned files on the shared US NFS mount, so keep the requested
# group/other-readable metadata modes intact in the producer and its child
# processes.
umask 0000

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$JOB_DIR/../env.sh"

exec "$WORKSPACE_PYTHON" \
  -m scripts.streaming_s2tt.materialization_performance \
  "$@"
