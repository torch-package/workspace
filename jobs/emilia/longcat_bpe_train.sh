#!/usr/bin/env bash
set -Eeuo pipefail

# CPU: the single Emilia LongCat semantic BPE entrance (train / report / status).
# Requires an explicit caller-produced corpus manifest directory:
#   jobs/emilia/longcat_bpe_train.sh train --corpus-dir "$CORPUS_DIR" --frac 6 --vocab-size 16000
#   jobs/emilia/longcat_bpe_train.sh report --corpus-dir "$CORPUS_DIR" --report "$DYNAMIC_HOME/debug/emilia-longcat-bpe/convergence.json"

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"
export WORKSPACE_PROFILE_ID="${WORKSPACE_PROFILE_ID:-longcat}"

if [[ $# -lt 1 ]]; then
  echo "usage: jobs/emilia/longcat_bpe_train.sh {train|report|status} [options...]" >&2
  exit 2
fi

exec "$WORKSPACE_PYTHON" -m scripts.emilia.longcat_bpe_train "$@"
