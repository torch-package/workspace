#!/bin/bash
set -euo pipefail

source /repos/workspace/jobs/env.sh
cd /repos/third_party/anydataset
PYTHON_BIN="${WORKSPACE_PYTHON:-/share5_video/users/yin.zhu/envs/py312-cu129-torch/conda/bin/python}"
exec "$PYTHON_BIN" /repos/workspace/jobs/unist/read_unist.py "$@"
