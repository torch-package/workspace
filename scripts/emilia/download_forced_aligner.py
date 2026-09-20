"""Prepare the workspace forced aligner in the shared Hugging Face cache.

This is the online first-time prepare for
``scripts.emilia.pause_silence_analysis``. Task nodes and offline smoke runs
reuse the Hub cache, so this entry is the only one that should need network
access; the wrapper sources ``jobs/env.sh`` and the cache resolves to the
location-owned ``HF_HOME``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from scripts._io import write_json
from scripts.emilia.pause_silence_analysis import DEFAULT_ALIGNER_MODEL

_WEIGHT_SUFFIXES = (".safetensors", ".bin")
Downloader = Callable[..., str]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = ensure(args.model, local_files_only=args.local_files_only)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    if args.report is not None:
        write_json(args.report, payload)
    return 0


def ensure(
    model: str,
    *,
    local_files_only: bool,
    downloader: Downloader | None = None,
) -> dict[str, object]:
    """Return the resolved snapshot identity, downloading it when allowed."""

    resolved = downloader
    if resolved is None:
        from huggingface_hub import snapshot_download

        resolved = snapshot_download
    if resolved is None:
        raise RuntimeError("no Hugging Face snapshot downloader is available.")

    snapshot = Path(resolved(repo_id=model, local_files_only=local_files_only))
    files = sorted(
        str(path.relative_to(snapshot)) for path in snapshot.rglob("*") if path.is_file()
    )
    if not any(name.endswith(_WEIGHT_SUFFIXES) for name in files):
        raise RuntimeError(f"forced aligner snapshot has no weight payload: {snapshot}")
    return {
        "model": model,
        "snapshot": str(snapshot),
        "local_files_only": local_files_only,
        "file_count": len(files),
        "weight_files": [name for name in files if name.endswith(_WEIGHT_SUFFIXES)],
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_ALIGNER_MODEL)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Verify an existing offline cache instead of downloading.",
    )
    parser.add_argument("--report", type=Path)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
