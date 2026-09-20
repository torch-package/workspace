#!/usr/bin/env bash
set -Eeuo pipefail

prefix="${US_RUNTIME_PREFIX:-${DYNAMIC_HOME}/envs/py312-cu129-torch/conda}"
python_bin="$prefix/bin/python"
log_path="${SMOKE_LOG:-${DYNAMIC_HOME}/debug/speech-to-speech/a100-flash-smoke.log}"
mkdir -p "$(dirname "$log_path")"
exec > >(tee "$log_path") 2>&1

export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

"$python_bin" - <<'PY'
import torch
import flash_attn
from flash_attn import flash_attn_func

assert torch.cuda.is_available()
print(f"torch={torch.__version__}")
print(f"flash_attn={flash_attn.__version__}")
print(f"device={torch.cuda.get_device_name(0)}")
assert "A100" in torch.cuda.get_device_name(0)

q = torch.randn((1, 16, 8, 64), device="cuda", dtype=torch.float16)
out = flash_attn_func(q, q, q, causal=True)
torch.cuda.synchronize()
assert out.shape == q.shape
assert torch.isfinite(out).all()
print(f"forward_ok shape={tuple(out.shape)} dtype={out.dtype}")
PY
