#!/usr/bin/env bash
set -Eeuo pipefail

umask 000
log_path="${QWEN_VLLM_OMNI_PROBE_LOG:-/share5_video/users/yin.zhu/debug/qwen-vllm-omni-import-probe.log}"
mkdir -p "$(dirname -- "$log_path")"
exec >"$log_path" 2>&1

python_bin="${QWEN_VLLM_OMNI_PYTHON:-/share5_video/users/yin.zhu/envs/py312-cu130-vllm-omni/bin/python}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
echo "started=$(date -u +%FT%TZ)"
echo "python=$python_bin"
echo "PATH=$PATH"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"

timeout --kill-after=10s 120s "$python_bin" - <<'PY'
import faulthandler
import importlib.metadata
import importlib.util
import os
import sys
import traceback

print(f"sys.executable={sys.executable}", flush=True)
print(f"sys.path={sys.path}", flush=True)
print(f"find_spec={importlib.util.find_spec('vllm_omni')}", flush=True)
for package in ("torch", "vllm", "vllm-omni", "transformers", "cache-dit", "fa3-fwd"):
    try:
        print(f"{package}={importlib.metadata.version(package)}", flush=True)
    except importlib.metadata.PackageNotFoundError:
        print(f"{package}=missing", flush=True)

faulthandler.dump_traceback_later(30, repeat=True)
try:
    from vllm_omni import Omni
except BaseException:
    traceback.print_exc()
    raise
else:
    print(f"Omni={Omni}", flush=True)
finally:
    faulthandler.cancel_dump_traceback_later()
PY
echo "finished=$(date -u +%FT%TZ)"
