"""Produce or inspect the offline UniST static selection index."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from zhuyin.datasets._unist_filter import (
    UNIST_RELEASE_ASSET,
    ensure_published,
    package_asset,
    publish,
    read_local_manifest,
)
from zhuyin.datasets.unist import DEFAULT_DATASET_REVISION


def _splits(
    values: Iterable[str] | None,
    *,
    default: tuple[str, ...] = ("train", "validation", "test"),
) -> tuple[str, ...]:
    selected = tuple(values or ())
    return selected or default


def status(splits: Iterable[str], *, revision: str) -> tuple[dict[str, Any], ...]:
    """Read published manifests without opening the source dataset."""

    result: list[dict[str, Any]] = []
    for split in splits:
        try:
            manifest = read_local_manifest(split=split, revision=revision)
        except FileNotFoundError:
            result.append({"split": split, "revision": revision, "published": False})
        else:
            result.append({"published": True, **manifest.as_dict()})
    return tuple(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("status", "produce", "fetch", "package")
    )
    parser.add_argument("--split", action="append", help="split; defaults to all UniST splits")
    parser.add_argument("--revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--output", type=Path, default=Path(UNIST_RELEASE_ASSET))
    args = parser.parse_args()
    selected = _splits(
        args.split,
        default=("train", "validation")
        if args.command in {"fetch", "package"}
        else ("train", "validation", "test"),
    )
    if args.command == "status":
        for item in status(selected, revision=args.revision):
            print(json.dumps(item, ensure_ascii=True), flush=True)
        return
    if args.command == "fetch":
        for split in selected:
            ensure_published(split=split, revision=args.revision)
            print(json.dumps({"split": split, "fetched": True}), flush=True)
        return
    if args.command == "package":
        output = package_asset(
            revision=args.revision,
            splits=selected,
            output=args.output,
        )
        print(json.dumps({"packaged": True, "path": str(output)}), flush=True)
        return
    for split in selected:
        manifest = publish(split=split, revision=args.revision)
        print(json.dumps(manifest.as_dict(), ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
