#!/usr/bin/env bash
set -Eeuo pipefail

# Prepare the separate PyTorch Qwen3-TTS runtime.  This environment must not
# be mixed with the vLLM-Omni runtime because qwen-tts pins transformers 4.57.3.
umask 000

base_python="${WORKSPACE_QWEN_BASE_PYTHON:?set WORKSPACE_QWEN_BASE_PYTHON to the base runtime python}"
target_env="${WORKSPACE_QWEN_TARGET_ENV:?set WORKSPACE_QWEN_TARGET_ENV to the prefix to build}"
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
anytrain_root="${WORKSPACE_QWEN_ANYTRAIN_ROOT:-$repo_root/third_party/anytrain}"

if [[ ! -x "$base_python" ]]; then
  echo "base Python is not executable: $base_python" >&2
  exit 2
fi
if [[ ! -d "$anytrain_root/.git" ]]; then
  echo "AnyTrain checkout is missing: $anytrain_root" >&2
  exit 2
fi

if [[ -e "$target_env" ]]; then
  python_bin="$target_env/bin/python"
  if [[ ! -x "$python_bin" ]]; then
    echo "target environment exists but its Python is missing: $python_bin" >&2
    exit 2
  fi
else
  "$base_python" -m venv --system-site-packages "$target_env"
  python_bin="$target_env/bin/python"
fi

# qwen-tts owns the PyTorch Qwen3-TTS path and pins transformers==4.57.3.
# With --system-site-packages, pip otherwise treats inherited distributions as
# satisfying the requirement and leaves the conflicting packages outside this
# venv.  Force only these Python-level packages into the target venv; CUDA/Torch
# binaries remain shared with the base runtime.
"$python_bin" -m pip install --upgrade --no-deps -e "$anytrain_root"
"$python_bin" -m pip install --upgrade --ignore-installed --no-deps \
  'transformers==4.57.3' \
  'qwen-tts @ git+https://github.com/QwenLM/Qwen3-TTS.git@022e286b98fbec7e1e916cb940cdf532cd9f488e'

PATH="$target_env/bin:$PATH" "$python_bin" - <<'PY'
import importlib.metadata
import importlib.util
import sys

assert importlib.metadata.version("transformers") == "4.57.3"
qwen_spec = importlib.util.find_spec("qwen_tts")
assert qwen_spec is not None and qwen_spec.origin is not None
transformers_spec = importlib.util.find_spec("transformers")
assert transformers_spec is not None and transformers_spec.origin is not None
anytrain_spec = importlib.util.find_spec("anytrain")
assert anytrain_spec is not None and anytrain_spec.origin is not None
print(f"python={sys.executable}")
print(f"transformers={importlib.metadata.version('transformers')}")
print(f"qwen-tts={importlib.metadata.version('qwen-tts')}")
print(f"anytrain={importlib.metadata.version('anytrain')}")
print(f"qwen_tts_module={qwen_spec.origin}")
print(f"transformers_module={transformers_spec.origin}")
print(f"anytrain_module={anytrain_spec.origin}")
PY
