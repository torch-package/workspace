#!/usr/bin/env bash
set -euo pipefail

export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS-}"

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/_args.sh"
jobs_require_profile "jobs/unist/diagnose_pre_vq_id_gate.sh" "glm4"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

cd "$WORKSPACE_ROOT"

if [[ "${WORKSPACE_ACTIVE_PROFILE_ID:-}" != "glm4" ]]; then
  echo "diagnose_pre_vq_id_gate.sh requires the glm4 runtime; active profile is ${WORKSPACE_ACTIVE_PROFILE_ID:-unset}" >&2
  exit 2
fi
export GLM4_VOICE_SOURCE_ROOT="${GLM4_VOICE_SOURCE_ROOT:-$REPOS_ROOT/third_party/glm4-voice-source}"
if [[ ! -f "$GLM4_VOICE_SOURCE_ROOT/speech_tokenizer/modeling_whisper.py" ]]; then
  echo "diagnose_pre_vq_id_gate.sh requires a valid GLM-4-Voice checkout: $GLM4_VOICE_SOURCE_ROOT" >&2
  exit 2
fi

umask 0000
waveform_root="${UNIST_WAVEFORM_ROOT:-$STATIC_HOME/datasets/unist_reconstructed}"
output="${ID_GATE_OUTPUT_JSON:-${DYNAMIC_HOME}/debug_unist_pvq_id_gate.json}"
log_path="${ID_GATE_LOG_PATH:-}"
script="${ID_GATE_SCRIPT:-$WORKSPACE_ROOT/scripts/unist/diagnose_pre_vq_id_gate.py}"
echo "unist_pre_vq_id_gate waveform_root=$waveform_root output=$output python=$WORKSPACE_PYTHON script=$script"

command=("$WORKSPACE_PYTHON" "$script"
  --waveform-root "$waveform_root"
  --device cuda:0
  --start "${ID_GATE_START:-37376}"
  --count "${ID_GATE_COUNT:-256}"
  --batch-size 8
  --feature-dtype float32
  --output "$output"
  "$@")
if [[ -n "$log_path" ]]; then
  exec "${command[@]}" >"$log_path" 2>&1
fi
exec "${command[@]}"
