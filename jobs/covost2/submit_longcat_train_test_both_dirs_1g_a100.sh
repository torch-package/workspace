#!/usr/bin/env bash
# Submit CoVoST2 LongCat views: train+test × en→zh and zh→en (4×A100).
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MLP_BIN="${MLP_BIN:-mlp}"

if [[ ! -x "$(command -v "$MLP_BIN" || true)" && ! -x "$MLP_BIN" ]]; then
  echo "jobs/covost2/submit_longcat_train_test_both_dirs_1g_a100.sh: mlp not executable: $MLP_BIN" >&2
  exit 2
fi
if [[ -z "${MLP_API_KEY:-}" ]]; then
  echo "jobs/covost2/submit_longcat_train_test_both_dirs_1g_a100.sh: MLP_API_KEY unset" >&2
  exit 2
fi

yamls=(
  longcat_train_en_zh_1g_a100.yaml
  longcat_train_zh_en_1g_a100.yaml
  longcat_test_en_zh_cli_1g_a100.yaml
  longcat_test_zh_en_cli_1g_a100.yaml
)

for y in "${yamls[@]}"; do
  echo "{\"event\":\"covost2.longcat.submit\",\"yaml\":\"$y\"}"
  "$MLP_BIN" job submit "${JOB_DIR}/${y}"
done
