#!/usr/bin/env bash
# Submit CoVoST2 en_zh-CN train BiCodec materialization (1×A100).
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MLP_BIN="${MLP_BIN:-mlp}"

if [[ ! -x "$(command -v "$MLP_BIN" || true)" && ! -x "$MLP_BIN" ]]; then
  echo "jobs/covost2/submit_bicodec_train_en_zh_1g_a100.sh: mlp not executable: $MLP_BIN" >&2
  exit 2
fi
if [[ -z "${MLP_API_KEY:-}" ]]; then
  echo "jobs/covost2/submit_bicodec_train_en_zh_1g_a100.sh: MLP_API_KEY unset" >&2
  exit 2
fi

"$MLP_BIN" job submit "${JOB_DIR}/bicodec_train_en_zh_1g_a100.yaml"
