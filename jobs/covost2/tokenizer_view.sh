#!/usr/bin/env bash
set -Eeuo pipefail
umask 0022

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
  echo "usage: jobs/covost2/tokenizer_view.sh {bicodec|glm4|longcat} [producer options...]" >&2
  exit 2
fi

tokenizer="$1"
shift
case "$tokenizer" in
  bicodec|glm4|longcat) ;;
  *)
    echo "jobs/covost2/tokenizer_view.sh: unsupported tokenizer $tokenizer" >&2
    exit 2
    ;;
esac

source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/covost2/tokenizer_view.sh" "$tokenizer"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

if [[ "${LOCATION:-}" == "us" && "$tokenizer" == "glm4" ]]; then
  export GLM4_VOICE_SOURCE_ROOT="${GLM4_VOICE_SOURCE_ROOT:-$REPOS_ROOT/third_party/glm4-voice-source}"
  # Prefer the pinned overlay when the glm4 venv site-packages copy is broken/incomplete.
  glm4_datasets_overlay="${GLM4_DATASETS_OVERLAY:-${DYNAMIC_HOME}/envs/overlays/glm4-datasets-3.6.0}"
  if [[ -d "$glm4_datasets_overlay/datasets" ]]; then
    export PYTHONPATH="$glm4_datasets_overlay${PYTHONPATH:+:$PYTHONPATH}"
  fi
  torch_lib="$("$WORKSPACE_PYTHON" -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).resolve().parent / "lib")' 2>/dev/null || true)"
  if [[ -n "$torch_lib" && -d "$torch_lib" ]]; then
    export LD_LIBRARY_PATH="$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  # Metadata check avoids a full datasets import (which pulls pyarrow and can stall on NFS).
  "$WORKSPACE_PYTHON" -c 'import importlib.metadata as m; v=m.version("datasets"); assert v=="3.6.0", f"glm4 requires datasets==3.6.0 (got {v}); run jobs/emilia/repair_glm4_datasets"'
fi

echo "COVOST2_TOKENIZER_BOOTSTRAP location=${LOCATION:-unset} profile=${WORKSPACE_PROFILE_ID:-unset} python=${WORKSPACE_PYTHON:-unset}" >&2
echo "COVOST2_TOKENIZER_PATHS glm4_root=${GLM4_VOICE_SOURCE_ROOT:-unset}" >&2

cd "$WORKSPACE_ROOT"
exec "$WORKSPACE_PYTHON" -m scripts.covost2.tokenizer_view "$tokenizer" "$@"
