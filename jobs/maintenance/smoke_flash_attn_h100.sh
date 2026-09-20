#!/usr/bin/env bash
set -Eeuo pipefail

prefix="${US_RUNTIME_PREFIX:-${DYNAMIC_HOME}/envs/py312-cu129-torch/conda}"
python_bin="$prefix/bin/python"
log_path="${SMOKE_LOG:-${DYNAMIC_HOME}/debug/speech-to-speech/h100-flash-smoke.log}"
mkdir -p "$(dirname "$log_path")"
exec > >(tee "$log_path") 2>&1
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "smoke: nvcc"
"$prefix/bin/nvcc" --version
echo "smoke: torch begin"
timeout 120 "$python_bin" -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-device", flush=True)'
echo "smoke: torch done"
echo "smoke: flash package begin"
timeout 120 "$python_bin" -c 'import flash_attn; print(flash_attn.__version__, flush=True)'
echo "smoke: flash package done"
echo "smoke: flash native begin"
timeout 120 "$python_bin" -c 'import flash_attn_2_cuda; print(flash_attn_2_cuda.__file__, flush=True)'
echo "smoke: flash native done"
