#!/usr/bin/env bash
# Repair UniST waveform staging after staging_dir isolation (772cc2a).
# Moves legacy batches from .../waveform/ into .../waveform/root-<hash>/.
set -euo pipefail

LOG_ROOT="${UNIST_RESUME_DEBUG_LOG_ROOT:-${STATIC_HOME}/debug}"
mkdir -p "$LOG_ROOT"
LOG="$LOG_ROOT/unist_staging_repair_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

WAVEFORM_ROOT="${1:-${DYNAMIC_HOME}/anydataset/materialize/unist_reconstructed/9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f/waveform}"
OUTPUT_ROOT="${2:-${STATIC_HOME}/datasets/unist_reconstructed}"

python3 - <<'PY' "$WAVEFORM_ROOT" "$OUTPUT_ROOT"
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

waveform = Path(sys.argv[1]).expanduser()
output_root = Path(sys.argv[2]).expanduser().resolve()
identity = hashlib.sha256(str(output_root).encode("utf-8")).hexdigest()[:16]
slot = waveform / f"root-{identity}"

print(f"waveform={waveform}")
print(f"output_root={output_root}")
print(f"identity={identity}")
print(f"slot={slot}")

if not waveform.is_dir():
    raise SystemExit(f"missing waveform staging dir: {waveform}")

slot.mkdir(parents=True, exist_ok=True)

# Drop the in-flight tmp fragment left by the cancelled producer.
for tmp in sorted(waveform.glob(".batch-*.tmp")):
    print(f"remove_tmp {tmp.name}")
    shutil.rmtree(tmp) if tmp.is_dir() else tmp.unlink()

batches = sorted(p for p in waveform.iterdir() if p.name.startswith("batch-"))
print(f"batches_to_move={len(batches)}")
if not batches:
    raise SystemExit("no legacy batches found under waveform/; nothing to repair")

for batch in batches:
    dest = slot / batch.name
    if dest.exists():
        raise SystemExit(f"destination already exists: {dest}")
    print(f"move {batch.name}")
    batch.rename(dest)

parent_resume = waveform / "resume.json"
slot_resume = slot / "resume.json"
if parent_resume.is_file():
    if slot_resume.exists():
        backup = slot / "resume.json.pre_repair"
        print(f"backup_slot_resume -> {backup.name}")
        slot_resume.rename(backup)
    print("move resume.json")
    parent_resume.rename(slot_resume)
elif not slot_resume.is_file():
    raise SystemExit("no resume.json found in waveform/ or slot/")

moved = sorted(p.name for p in slot.iterdir() if p.name.startswith("batch-"))
print(f"slot_batches_after={len(moved)}")
print(f"slot_first={moved[0]}")
print(f"slot_last={moved[-1]}")
print("repair_ok")
PY

echo "repair finished; log=$LOG"
