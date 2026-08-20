#!/usr/bin/env bash
set -Eeuo pipefail

prefix="${US_RUNTIME_PREFIX:-/share5_video/users/yin.zhu/envs/py312-cu129-torch-taskfix-20260819/conda}"
python_bin="$prefix/bin/python"
workspace_root="${WORKSPACE_ROOT:-/repos/workspace}"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

test -x "$python_bin"
test -x "$prefix/bin/nvcc"
test -f "$prefix/.workspace-environment.json"
"$prefix/bin/nvcc" --version

"$python_bin" "$workspace_root/environments/_common/verify.py" s2s_bicodec
"$python_bin" - <<'PY'
import torch
import flash_attn
import flash_attn_2_cuda
import liger_kernel
from importlib.metadata import version
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

print(f"torch={torch.__version__}")
print(f"flash_attn={flash_attn.__version__}")
print(f"liger_kernel={version('liger-kernel')}")
print(f"liger_loss={LigerFusedLinearCrossEntropyLoss.__name__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"device={torch.cuda.get_device_name(0)}")
PY

profiles="$($python_bin "$workspace_root/environments/_common/registry.py" s2s_bicodec profiles)"
index="${US_WORKSPACE_ENV_ROOT:-/share5_video/users/yin.zhu/envs}/by-profile"
for attempt in 1 2 3 4 5; do
  if "$python_bin" - "$profiles" "$index" "$prefix" <<'PY'
import json
import os
import sys
from pathlib import Path

profiles = json.loads(sys.argv[1])
index = Path(sys.argv[2])
target = sys.argv[3]
index.mkdir(parents=True, exist_ok=True)
for profile in profiles:
    entry = index / profile
    if entry.exists() and not entry.is_symlink():
        raise RuntimeError(f"refusing to replace non-symlink runtime index entry: {entry}")
    staged = index / f".{profile}.new-{os.getpid()}"
    staged.unlink(missing_ok=True)
    staged.symlink_to(target)
    staged.replace(entry)
    print(f"published {profile} -> {target}")
PY
  then
    exit 0
  fi
  echo "profile publish retry $attempt/5" >&2
  sleep 5
done
exit 1
