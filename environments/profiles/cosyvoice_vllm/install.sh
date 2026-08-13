#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${WORKSPACE_PROFILE_PYTHON:-}" ]]; then
  environments_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
  exec "$environments_dir/_common/install.sh" cosyvoice_vllm "$@"
fi

: "${WORKSPACE_PROFILE_PYTHON:?common installer must set WORKSPACE_PROFILE_PYTHON}"
: "${COSYVOICE_SOURCE_ROOT:?set COSYVOICE_SOURCE_ROOT to the pinned recursive checkout}"

if [[ ! -f "$COSYVOICE_SOURCE_ROOT/cosyvoice/cli/cosyvoice.py" ]]; then
  echo "COSYVOICE_SOURCE_ROOT is not a CosyVoice source tree: $COSYVOICE_SOURCE_ROOT" >&2
  exit 2
fi
if [[ ! -f "$COSYVOICE_SOURCE_ROOT/requirements.txt" ]]; then
  echo "COSYVOICE_SOURCE_ROOT is missing requirements.txt: $COSYVOICE_SOURCE_ROOT" >&2
  exit 2
fi

# The upstream requirements file targets an older Torch/Transformers closure.
# Keep its non-conflicting runtime dependencies while retaining this profile's
# registry-owned runtime versions.
filtered_requirements="$(mktemp)"
trap 'rm -f "$filtered_requirements"' EXIT
grep -Eiv \
  '^[[:space:]]*(torch|torchaudio|transformers|onnxruntime-gpu|onnxruntime)([[:space:]]|[<=>!~]|$)' \
  "$COSYVOICE_SOURCE_ROOT/requirements.txt" \
  | grep -Ev '^[[:space:]]*--extra-index-url[[:space:]]' \
  >"$filtered_requirements"
"$WORKSPACE_PROFILE_PYTHON" -m pip install -r "$filtered_requirements"
matcha_source="$COSYVOICE_SOURCE_ROOT/third_party/Matcha-TTS"
if [[ ! -d "$matcha_source/matcha" ]]; then
  echo "COSYVOICE_SOURCE_ROOT is missing the recursive Matcha-TTS submodule" >&2
  exit 2
fi
"$WORKSPACE_PROFILE_PYTHON" - "$COSYVOICE_SOURCE_ROOT" <<'PY'
from pathlib import Path
import site
import sys

roots = site.getsitepackages()
if not roots:
    raise SystemExit("target Python does not expose a site-packages directory")
path = Path(roots[0]) / "workspace_cosyvoice.pth"
source = Path(sys.argv[1]).resolve()
path.write_text(f"{source}\n{source / 'third_party' / 'Matcha-TTS'}\n")
print(path)
PY
