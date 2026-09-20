#!/usr/bin/env bash
set -euo pipefail

# Fix a stale cutover path in the shared torch_cuda129 manifest: after
# by-profile/glm4 was repointed at py312-cu129-torch/conda, the recorded
# python still pointed at the retired py312-cu129-torch-glm4 prefix.

if [[ "$(id -u)" != 0 ]]; then
  printf 'ERROR: this maintenance task must run as root (uid 0); got %s\n' "$(id -u)" >&2
  exit 1
fi

prefix="${TORCH_RUNTIME_PREFIX:-${DYNAMIC_HOME}/envs/py312-cu129-torch/conda}"
manifest="$prefix/.workspace-environment.json"
active_python="$prefix/bin/python3.12"
owner_uid=1030
owner_gid=1030
log_root=${DYNAMIC_HOME}/debug/torch-cuda129-glm4
mkdir -p "$log_root"
log="$log_root/manifest-python-repair-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$log") 2>&1

printf 'repair_start log=%s prefix=%s\n' "$log" "$prefix"
[[ -x "$active_python" ]] || {
  printf 'ERROR: active python missing: %s\n' "$active_python" >&2
  exit 1
}
[[ -f "$manifest" ]] || {
  printf 'ERROR: manifest missing: %s\n' "$manifest" >&2
  exit 1
}

"$active_python" - "$manifest" "$active_python" <<'PY'
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1])
active_python = Path(sys.argv[2]).resolve()
payload = json.loads(manifest_path.read_text(encoding="utf-8"))
if not isinstance(payload, dict):
    raise SystemExit(f"manifest must be an object: {manifest_path}")
old = payload.get("python")
new = str(active_python)
print(f"before_python={old}")
print(f"after_python={new}")
if old == new:
    print("python_path_already_correct")
else:
    payload["python"] = new
    tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(manifest_path)
    print("python_path_updated")
PY

chown "$owner_uid:$owner_gid" "$manifest"
chmod 664 "$manifest"
stat -c 'mode=%a owner=%u:%g path=%n' "$manifest"

"$active_python" "$WORKSPACE_ROOT/environments/_common/activate.py" glm4
"$active_python" "$WORKSPACE_ROOT/environments/_common/activate.py" bicodec
printf 'activate_ok profiles=glm4,bicodec\n'
printf 'repair_complete log=%s\n' "$log"
