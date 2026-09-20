#!/usr/bin/env bash
set -euo pipefail

python_bin="${WORKSPACE_PYTHON:-python}"
world_size="${DDP_SMOKE_WORLD_SIZE:-2}"
log_file="${DDP_SMOKE_LOG_FILE:-}"

if [[ -n "$log_file" ]]; then
  mkdir -p "$(dirname -- "$log_file")"
  exec > >(tee -a "$log_file") 2>&1
fi

echo "ddp_smoke_start host=$(hostname) world_size=$world_size"
date -u +%FT%TZ
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L || true
fi

"$python_bin" -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="$world_size" \
  "$(dirname -- "${BASH_SOURCE[0]}")/ddp_smoke.py"
