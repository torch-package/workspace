#!/usr/bin/env bash
set -Eeuo pipefail

umask 000
target_env="${QWEN_VLLM_OMNI_ENV:-/share5_video/users/yin.zhu/envs/py312-cu130-vllm-omni}"
python_bin="$target_env/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo "runtime Python is missing: $python_bin" >&2
  exit 2
fi

"$python_bin" -m pip install --upgrade --force-reinstall setuptools
PATH="$target_env/bin:$PATH" timeout --kill-after=15s 600s "$python_bin" - <<'PY'
import importlib.metadata
import sys

import setuptools
import _distutils_hack
import vllm_omni
from vllm_omni import Omni

print(f"python={sys.executable}")
print(f"setuptools={importlib.metadata.version('setuptools')}")
print(f"setuptools_module={setuptools.__file__}")
print(f"distutils_hack_module={_distutils_hack.__file__}")
print(f"vllm_omni_module={vllm_omni.__file__}")
print(f"omni={Omni}")
PY
