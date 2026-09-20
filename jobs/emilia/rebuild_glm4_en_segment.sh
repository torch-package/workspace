#!/usr/bin/env bash
set -Eeuo pipefail
umask 0022

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

export GLM4_VOICE_SOURCE_ROOT="${GLM4_VOICE_SOURCE_ROOT:-$REPOS_ROOT/third_party/glm4-voice-source}"
torch_lib="$("$WORKSPACE_PYTHON" -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).resolve().parent / "lib")' 2>/dev/null || true)"
if [[ -n "$torch_lib" && -d "$torch_lib" ]]; then
  export LD_LIBRARY_PATH="$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

swap_only=0
for arg in "$@"; do
  case "$arg" in
    --swap-only) swap_only=1 ;;
    --no-swap-only) swap_only=0 ;;
  esac
done

# --swap-only only validates/replaces an existing side segment; no tokenizer or
# datasets import is required. Full rematerialize still prefers the pinned
# overlay and warns (does not abort) when the venv copy drifted to 5.x.
if [[ "$swap_only" -eq 0 ]]; then
  glm4_datasets_overlay="${GLM4_DATASETS_OVERLAY:-${DYNAMIC_HOME}/envs/overlays/glm4-datasets-3.6.0}"
  if [[ -d "$glm4_datasets_overlay/datasets" ]]; then
    export PYTHONPATH="$glm4_datasets_overlay${PYTHONPATH:+:$PYTHONPATH}"
  fi
  "$WORKSPACE_PYTHON" -c '
import importlib.metadata as m
import sys
v = m.version("datasets")
if v != "3.6.0":
    print(
        f"WARNING: glm4 prefers datasets==3.6.0 (got {v}); "
        "using GLM4_DATASETS_OVERLAY if present, else run jobs/emilia/repair_glm4_datasets",
        file=sys.stderr,
    )
'
fi

echo "EMILIA_REPAIR_BOOTSTRAP location=${LOCATION:-unset} profile=${WORKSPACE_PROFILE_ID:-unset} python=${WORKSPACE_PYTHON:-unset} swap_only=${swap_only}" >&2
exec "$WORKSPACE_PYTHON" -m scripts.emilia.rebuild_glm4_en_segment "$@"
