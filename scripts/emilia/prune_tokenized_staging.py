"""Quarantine bloated Emilia tokenized staging fragments and rebuild resume checkpoints.

Committed samples already live in the segmented catalog under ``output_dir``.
Historical materializer runs left tens of thousands of ``batch-*`` staging
fragments on NFS; ``compact_completed_fragment_indexes()`` rescans them on
every ``produce`` start.  This workflow:

1. Reads the catalog watermark from ``output_dir``.
2. Moves fully-committed ``batch-*`` trees into a timestamped quarantine dir.
3. Keeps frontier fragments that still carry bytes past the catalog watermark.
4. Writes lightweight checkpoint ``fragment.json`` rows for the committed prefix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from scripts._argparse import positive_int
from zhuyin.env import asset_root


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.monotonic()
    output_dir = args.output_dir.expanduser()
    staging_dir = args.staging_dir.expanduser()
    catalog = _load_catalog(output_dir / "catalog.json")
    catalog_stop = _catalog_stop(catalog)
    dataset_id = str(catalog["dataset_id"])
    split = catalog.get("split")
    _log(
        "catalog",
        started,
        output_dir=str(output_dir),
        staging_dir=str(staging_dir),
        dataset_id=dataset_id,
        split=split,
        catalog_stop=catalog_stop,
        chunk_size=args.chunk_size,
        dry_run=args.dry_run,
    )
    if not staging_dir.is_dir():
        raise FileNotFoundError(f"staging dir is missing: {staging_dir}")
    if not args.dry_run and not os.access(staging_dir, os.W_OK):
        raise PermissionError(
            f"staging dir is not writable: {staging_dir}; run the root maintenance job"
        )

    resume_path = staging_dir / "resume.json"
    resume_backup = None
    if resume_path.is_file():
        resume_backup = resume_path.read_text(encoding="utf-8")

    quarantine_root = staging_dir / f".quarantine-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    keep_frontier: list[str] = []
    keep_spanning: list[str] = []
    move: list[str] = []
    unknown: list[str] = []
    for entry in staging_dir.iterdir():
        if not entry.is_dir() or not entry.name.startswith("batch-"):
            continue
        if args.drop_frontier:
            move.append(entry.name)
            continue
        bounds = _batch_bounds(entry.name)
        if bounds is None:
            unknown.append(entry.name)
            continue
        minimum, maximum = bounds
        if minimum >= catalog_stop:
            keep_frontier.append(entry.name)
        elif maximum >= catalog_stop:
            keep_spanning.append(entry.name)
        else:
            move.append(entry.name)

    checkpoint_stop = catalog_stop
    if keep_spanning:
        checkpoint_stop = min(
            catalog_stop,
            min(_start_bound(name) for name in keep_spanning),
        )

    _log(
        "classified",
        started,
        drop_frontier=args.drop_frontier,
        keep_frontier=len(keep_frontier),
        keep_spanning=len(keep_spanning),
        move=len(move),
        unknown=len(unknown),
        checkpoint_stop=checkpoint_stop,
        quarantine=str(quarantine_root),
    )

    if args.dry_run:
        _log("dry_run_done", started)
        return 0

    if move or unknown:
        quarantine_root.mkdir(parents=True, exist_ok=False)
    moved = 0
    for name in move + unknown:
        source = staging_dir / name
        target = quarantine_root / name
        shutil.move(str(source), str(target))
        moved += 1
        if moved % 1000 == 0:
            _log("quarantine_progress", started, moved=moved, total=len(move) + len(unknown))

    checkpoint_count = 0
    for chunk_start in range(0, checkpoint_stop, args.chunk_size):
        chunk_end = min(chunk_start + args.chunk_size, checkpoint_stop) - 1
        indexes = list(range(chunk_start, chunk_end + 1))
        fragment_id = _checkpoint_fragment_id(dataset_id, chunk_start, chunk_end)
        fragment_dir = staging_dir / fragment_id
        fragment_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset_id": dataset_id,
            "split": split,
            "fragment_id": fragment_id,
            "sample_count": len(indexes),
            "sample_indexes": indexes,
        }
        (fragment_dir / "fragment.json").write_text(
            json.dumps(payload, separators=(",", ":")),
            encoding="utf-8",
        )
        checkpoint_count += 1
        if checkpoint_count % 500 == 0:
            _log(
                "checkpoint_progress",
                started,
                written=checkpoint_count,
                last_fragment=fragment_id,
            )

    if resume_backup is not None:
        resume_path.write_text(resume_backup, encoding="utf-8")

    remaining = sum(
        1 for entry in staging_dir.iterdir() if entry.is_dir() and entry.name.startswith("batch-")
    )
    expected = checkpoint_count + len(keep_frontier) + len(keep_spanning)
    if remaining != expected:
        raise RuntimeError(
            f"staging prune left unexpected batch dirs: remaining={remaining} expected={expected}"
        )
    _log(
        "done",
        started,
        quarantined=moved,
        checkpoints=checkpoint_count,
        kept_frontier=len(keep_frontier),
        kept_spanning=len(keep_spanning),
        remaining_batch_dirs=remaining,
        quarantine=str(quarantine_root if quarantine_root.exists() else ""),
    )
    return 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=asset_root("emilia/tokenized") / "bicodec" / "en" / "train",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=asset_root("emilia/tokenized/staging") / "bicodec" / "en" / "train",
    )
    parser.add_argument("--chunk-size", type=positive_int, default=1024)
    parser.add_argument(
        "--drop-frontier",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Move every batch-* tree, including frontier staging from partial runs.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _load_catalog(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"catalog is missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"catalog must be a JSON object: {path}")
    return data


def _catalog_stop(catalog: dict[str, object]) -> int:
    entries = catalog.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("catalog entries are missing")
    last = entries[-1]
    if not isinstance(last, dict):
        raise ValueError("catalog entry must be an object")
    start = last.get("start")
    count = last.get("sample_count")
    if type(start) is not int or type(count) is not int:
        raise ValueError("catalog entry start/sample_count must be integers")
    stop = start + count
    if stop <= 0:
        raise ValueError("catalog stop must be positive")
    return stop


def _start_bound(name: str) -> int:
    """Return one batch directory's first sample index."""

    bounds = _batch_bounds(name)
    if bounds is None:
        raise RuntimeError(f"cannot parse batch bounds from {name!r}.")
    return bounds[0]


def _batch_bounds(name: str) -> tuple[int, int] | None:
    parts = name.split("-", 3)
    if (
        len(parts) != 4
        or parts[0] != "batch"
        or len(parts[1]) != 12
        or len(parts[2]) != 12
        or not parts[1].isdigit()
        or not parts[2].isdigit()
    ):
        return None
    minimum = int(parts[1])
    maximum = int(parts[2])
    if minimum > maximum:
        return None
    return minimum, maximum


def _checkpoint_fragment_id(dataset_id: str, start: int, end: int) -> str:
    digest = hashlib.sha256(f"{dataset_id}:{start}:{end}:checkpoint".encode()).hexdigest()[:16]
    return f"batch-{start:012d}-{end:012d}-{digest}"


def _log(stage: str, started: float, **fields: object) -> None:
    payload = {
        "stage": stage,
        "elapsed_s": round(time.monotonic() - started, 3),
        **fields,
    }
    print(
        f"EMILIA_STAGING_PRUNE {json.dumps(payload, ensure_ascii=False, default=str)}",
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
