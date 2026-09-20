#!/usr/bin/env bash
set -Eeuo pipefail

# Prepare the shared runtime for AnyTrain Qwen/MOSS vLLM-Omni jobs.
# This is a one-time maintenance entry; benchmark jobs must only consume the
# resulting environment and must not install packages at launch time.
umask 000

base_python="${QWEN_VLLM_OMNI_BASE_PYTHON:?set QWEN_VLLM_OMNI_BASE_PYTHON to the base runtime python}"
target_env="${QWEN_VLLM_OMNI_ENV:?set QWEN_VLLM_OMNI_ENV to the prefix to build}"
use_system_site_packages="${QWEN_VLLM_OMNI_USE_SYSTEM_SITE_PACKAGES:-1}"
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
anytrain_root="${QWEN_VLLM_OMNI_ANYTRAIN_ROOT:-$repo_root/third_party/anytrain}"
required_anytrain_revision="${QWEN_VLLM_OMNI_ANYTRAIN_REVISION:-17f1d819877bdea3f2747f18c0762ee357ec3e61}"

if [[ ! -x "$base_python" ]]; then
  echo "base Python is not executable: $base_python" >&2
  exit 2
fi
if [[ ! -d "$anytrain_root/.git" ]]; then
  echo "AnyTrain checkout is missing: $anytrain_root" >&2
  exit 2
fi
actual_anytrain_revision="$(git -C "$anytrain_root" rev-parse HEAD)"
if [[ "$actual_anytrain_revision" != "$required_anytrain_revision" ]]; then
  echo "AnyTrain revision mismatch: expected $required_anytrain_revision, got $actual_anytrain_revision" >&2
  exit 2
fi
if [[ -e "$target_env" ]]; then
  python_bin="$target_env/bin/python"
  if [[ ! -x "$python_bin" ]]; then
    echo "target environment exists but its Python is missing: $python_bin" >&2
    exit 2
  fi
else
  if [[ "$use_system_site_packages" == 1 ]]; then
    "$base_python" -m venv --system-site-packages "$target_env"
  elif [[ "$use_system_site_packages" == 0 ]]; then
    "$base_python" -m venv "$target_env"
  else
    echo "QWEN_VLLM_OMNI_USE_SYSTEM_SITE_PACKAGES must be 0 or 1." >&2
    exit 2
  fi
  python_bin="$target_env/bin/python"
fi

# vLLM-Omni and vLLM must come from the matching 0.26 release line.  The
# package install also records the actual Torch/CUDA stack in the validation
# output; the benchmark report records it again at runtime.
"$python_bin" -m pip install --upgrade \
  'vllm==0.26.0' \
  'vllm-omni==0.26.0'
# The vLLM-Omni path does not import qwen_tts.  Installing AnyTrain's
# qwen-tts extra here is incorrect: qwen-tts pins transformers==4.57.3,
# while vLLM 0.26 requires transformers>=5.5.3.  Keep qwen-tts for the
# separate PyTorch TTS environment only.
"$python_bin" -m pip install --upgrade \
  -e "$anytrain_root[tts-vllm-omni]"

PATH="$target_env/bin:$PATH" timeout --kill-after=10s 180s "$python_bin" - <<'PY'
import faulthandler
import importlib.metadata
import sys
faulthandler.dump_traceback_later(60, repeat=True)
import vllm_omni
import torch

from anytrain.tts import TTSInferenceConfig, TTSTransformerEngine
from anytrain.tts.qwen import QwenCustomVoiceTTS

config = TTSInferenceConfig(
    transformer_engine=TTSTransformerEngine.VLLM_OMNI,
    max_concurrency=4,
)
assert config.transformer_engine is TTSTransformerEngine.VLLM_OMNI
assert QwenCustomVoiceTTS.__name__ == "QwenCustomVoiceTTS"
print(f"python={sys.executable}")
print(f"vllm_omni_module={vllm_omni.__file__}")
print(f"torch={torch.__version__}")
print(f"torch_cuda={torch.version.cuda}")
for package in ("vllm", "vllm-omni", "anytrain"):
    try:
        print(f"{package}={importlib.metadata.version(package)}")
    except importlib.metadata.PackageNotFoundError:
        print(f"{package}=missing")
faulthandler.cancel_dump_traceback_later()
PY
