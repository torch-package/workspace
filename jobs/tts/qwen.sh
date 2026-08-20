#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
needs_omni=0
for argument in "$@"; do
  if [[ "$argument" == "vllm_omni" ]]; then
    needs_omni=1
    break
  fi
done
if [[ "$needs_omni" == 1 ]]; then
  # First import on the US shared NFS can take several minutes while vLLM
  # imports Torch Inductor and scans the inherited base environment.
  timeout --kill-after=15s 900s "$WORKSPACE_PYTHON" - <<'PY'
import faulthandler
import importlib.metadata
import sys
import traceback

print(f"python={sys.executable}", flush=True)
for package in ("vllm", "vllm-omni"):
    try:
        print(f"{package}={importlib.metadata.version(package)}", flush=True)
    except importlib.metadata.PackageNotFoundError:
        print(f"{package}=missing", flush=True)
faulthandler.dump_traceback_later(60, repeat=True)
try:
    import vllm_omni
except Exception:
    traceback.print_exc()
    raise
else:
    print(f"vllm_omni={vllm_omni.__file__}", flush=True)
finally:
    faulthandler.cancel_dump_traceback_later()
PY
fi

exec "$WORKSPACE_PYTHON" -m scripts.tts.benchmark \
  --backend qwen \
  "$@"
