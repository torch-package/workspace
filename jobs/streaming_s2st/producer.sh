#!/usr/bin/env bash
set -euo pipefail

JOB_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${JOB_DIR%/jobs/*}/jobs/env.sh"

SPEECH_TO_SPEECH_ROOT="${SPEECH_TO_SPEECH_ROOT:-${REPOS_ROOT}/speech-to-speech}"
if [[ ! -f "${SPEECH_TO_SPEECH_ROOT}/src/speech_to_speech/synthesis/pipeline.py" ]]; then
  echo "streaming S2ST producer requires a speech-to-speech checkout: ${SPEECH_TO_SPEECH_ROOT}" >&2
  exit 2
fi
export PYTHONPATH="${SPEECH_TO_SPEECH_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

TARGET_TTS_PYTHON="${WMT19_STREAMING_TARGET_TTS_PYTHON:-${DYNAMIC_HOME}/envs/py312-cu129-moss-tts/conda/bin/python}"
if [[ ! -f "${TARGET_TTS_PYTHON}" || ! -x "${TARGET_TTS_PYTHON}" ]]; then
  echo "streaming S2ST producer requires an executable MOSS-TTS Python: ${TARGET_TTS_PYTHON}" >&2
  exit 2
fi

args=(
  --filter "${WMT19_STREAMING_FILTER:-default}"
  --pair-offset "${WMT19_STREAMING_PAIR_OFFSET:-0}"
  --batch-size "${WMT19_STREAMING_BATCH_SIZE:-8}"
  --source-tts-model "${WMT19_STREAMING_SOURCE_TTS_MODEL:-Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice}"
  --source-tts-revision "${WMT19_STREAMING_SOURCE_TTS_REVISION:-0c0e3051f131929182e2c023b9537f8b1c68adfe}"
  --translation-model "${WMT19_STREAMING_TRANSLATION_MODEL:-Qwen/Qwen3-0.6B}"
  --translation-revision "${WMT19_STREAMING_TRANSLATION_REVISION:-c1899de289a04d12100db370d81485cdf75e47ca}"
  --target-tts-model "${WMT19_STREAMING_TARGET_TTS_MODEL:-OpenMOSS-Team/MOSS-TTS-v1.5}"
  --target-tts-revision "${WMT19_STREAMING_TARGET_TTS_REVISION:-cdd3b911b1585e3f2dbc7775ef10f9926f58850a}"
  --target-tts-python "${TARGET_TTS_PYTHON}"
  --target-codec-model "${WMT19_STREAMING_TARGET_CODEC_MODEL:-OpenMOSS-Team/MOSS-Audio-Tokenizer}"
  --target-codec-revision "${WMT19_STREAMING_TARGET_CODEC_REVISION:-3cd226ba2947efa357ef453bcad111b6eafba782}"
  --source-zh-speaker "${WMT19_STREAMING_SOURCE_ZH_SPEAKER:-vivian}"
  --source-en-speaker "${WMT19_STREAMING_SOURCE_EN_SPEAKER:-ryan}"
  --source-tts-device "${WMT19_STREAMING_SOURCE_TTS_DEVICE:-cuda:0}"
  --translation-device "${WMT19_STREAMING_TRANSLATION_DEVICE:-cuda:1}"
  --target-tts-device "${WMT19_STREAMING_TARGET_TTS_DEVICE:-cuda:2}"
  --codec-device "${WMT19_STREAMING_CODEC_DEVICE:-cuda:3}"
  --dtype "${WMT19_STREAMING_DTYPE:-bfloat16}"
  --attn-implementation "${WMT19_STREAMING_ATTN_IMPLEMENTATION:-flash_attention_2}"
  --translation-max-new-tokens "${WMT19_STREAMING_TRANSLATION_MAX_NEW_TOKENS:-96}"
  --target-tts-max-new-tokens "${WMT19_STREAMING_TARGET_TTS_MAX_NEW_TOKENS:-128}"
  --target-reference-seconds "${WMT19_STREAMING_TARGET_REFERENCE_SECONDS:-8}"
  --longcat-revision "${WMT19_STREAMING_LONGCAT_REVISION:-5c2493c6c68959bd9ad4b06cc3df9292fc1d670f}"
  --gpu-sample-interval-seconds "${WMT19_STREAMING_GPU_SAMPLE_INTERVAL_SECONDS:-1}"
)

if [[ -n "${WMT19_STREAMING_PAIR_LIMIT:-}" ]]; then
  args+=(--pair-limit "${WMT19_STREAMING_PAIR_LIMIT}")
fi
if [[ -n "${WMT19_STREAMING_LONGCAT_CACHE_DIR:-}" ]]; then
  args+=(--longcat-cache-dir "${WMT19_STREAMING_LONGCAT_CACHE_DIR}")
fi

cd "${WORKSPACE_ROOT}"
exec "${WORKSPACE_PYTHON}" -m scripts.streaming_s2st.producer "${args[@]}" "$@"
