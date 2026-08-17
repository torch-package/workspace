#!/usr/bin/env bash
set -euo pipefail

python_bin="${WORKSPACE_PYTHON:-python}"
log_file="${CUDA_SMOKE_LOG_FILE:-}"

if [[ -n "$log_file" ]]; then
  mkdir -p "$(dirname -- "$log_file")"
  exec > >(tee -a "$log_file") 2>&1
fi

echo "cuda_smoke_start host=$(hostname)"
date -u +%FT%TZ
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L || true
fi

"$python_bin" - <<'PY'
import socket

import torch

print(f"python={__import__('sys').executable}")
print(f"torch={torch.__version__}")
print(f"torch_cuda={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA smoke failed: torch.cuda.is_available() is false")

count = torch.cuda.device_count()
print(f"device_count={count}")
if count < 1:
    raise SystemExit("CUDA smoke failed: no CUDA devices visible")

device = torch.device("cuda:0")
print(f"device_0={torch.cuda.get_device_name(0)}")
tensor = torch.ones(1, device=device)
torch.cuda.synchronize(device)
print(f"cuda_tensor={tensor.item():.1f}")
print(f"cuda_smoke_ok host={socket.gethostname()}")
PY
