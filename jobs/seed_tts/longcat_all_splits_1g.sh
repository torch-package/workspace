#!/usr/bin/env bash
# Produce Seed-TTS LongCat views for all official splits on one GPU.
set -Eeuo pipefail
umask 0022

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/seed_tts/longcat_all_splits_1g.sh" longcat
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

# Gated Hub source (yuekai/seed_tts); LongCat encode itself does not need this
# once codec weights are local.
if [[ -z "${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}" ]]; then
  echo "jobs/seed_tts/longcat_all_splits_1g.sh: HF_TOKEN or HUGGING_FACE_HUB_TOKEN required for yuekai/seed_tts" >&2
  exit 2
fi
export HF_TOKEN="${HF_TOKEN:-$HUGGING_FACE_HUB_TOKEN}"
export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"

cd "$WORKSPACE_ROOT"
common=(
  longcat
  --device auto
  --batch-size 8
  --max-batch-memory 55000
  --num-workers 8
  --prefetch-factor 2
  --commit-samples 1024
  --write-workers 1
  --write-prefetch 2
  --payload-integrity-level fast
)

# Official sizes: test_en 1088, test_zh 2020, test_hard 400, wenetspeech4tts 26.
declare -A MAX_NEW=(
  [test_en]=1088
  [test_zh]=2020
  [test_hard]=400
  [wenetspeech4tts]=26
)

for split in test_en test_zh test_hard wenetspeech4tts; do
  echo "SEED_TTS_LONGCAT_SPLIT_START split=$split max_new=${MAX_NEW[$split]}" >&2
  "$WORKSPACE_PYTHON" -m scripts.seed_tts.tokenizer_view \
    "${common[@]}" \
    --split "$split" \
    --max-new-samples "${MAX_NEW[$split]}"
  echo "SEED_TTS_LONGCAT_SPLIT_DONE split=$split" >&2
done

echo "SEED_TTS_LONGCAT_ALL_DONE" >&2
