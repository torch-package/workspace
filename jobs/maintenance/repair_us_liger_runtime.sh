#!/usr/bin/env bash
set -euo pipefail

workspace_root="${WORKSPACE_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
profile_link="${US_RUNTIME_PROFILE_LINK:-/share5_video/users/yin.zhu/envs/by-profile/s2s_bicodec}"
expected_prefix="${US_RUNTIME_EXPECTED_PREFIX:-/share5_video/users/yin.zhu/envs/py312-cu129-torch-taskfix-20260819/conda}"
prefix="$(readlink -f "$profile_link")"

if [[ "$prefix" != "$expected_prefix" ]]; then
  echo "refusing to patch unexpected s2s runtime: $prefix" >&2
  exit 2
fi

python_bin="$prefix/bin/python"
manifest="$prefix/.workspace-environment.json"
manifest_tmp="$prefix/.workspace-environment.json.liger-$$.tmp"
test -x "$python_bin"
test -f "$manifest"

rm -f "$manifest_tmp"
trap 'rm -f "$manifest_tmp"' EXIT
"$python_bin" -m pip install --upgrade --no-cache-dir "liger-kernel==0.8.1"
"$python_bin" "$workspace_root/environments/_common/verify.py" \
  s2s_bicodec --output "$manifest_tmp"
mv -f "$manifest_tmp" "$manifest"

"$python_bin" - <<'PY'
from importlib.metadata import version

import flash_attn
import liger_kernel
import torch
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

print(f"torch={torch.__version__}")
print(f"flash_attn={flash_attn.__version__}")
print(f"liger_kernel={version('liger-kernel')}")
print(f"liger_loss={LigerFusedLinearCrossEntropyLoss.__name__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"device={torch.cuda.get_device_name(0)}")
PY
