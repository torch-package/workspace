"""Produce or inspect the offline UniST static selection index."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from typing import Any

from zhuyin.datasets._unist_filter import publish, read_manifest
from zhuyin.datasets.unist import DEFAULT_DATASET_REVISION


def _splits(values: Iterable[str] | None) -> tuple[str, ...]:
    selected = tuple(values or ())
    return selected or ("train", "validation", "test")


def status(splits: Iterable[str], *, revision: str) -> tuple[dict[str, Any], ...]:
    """Read published manifests without opening the source dataset."""

    result: list[dict[str, Any]] = []
    for split in splits:
        try:
            manifest = read_manifest(split=split, revision=revision)
        except FileNotFoundError:
            result.append({"split": split, "revision": revision, "published": False})
        else:
            result.append({"published": True, **manifest.as_dict()})
    return tuple(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "produce"))
    parser.add_argument("--split", action="append", help="split; defaults to all UniST splits")
    parser.add_argument("--revision", default=DEFAULT_DATASET_REVISION)
    args = parser.parse_args()
    selected = _splits(args.split)
    if args.command == "status":
        for item in status(selected, revision=args.revision):
            print(json.dumps(item, ensure_ascii=True), flush=True)
        return
    for split in selected:
        manifest = publish(split=split, revision=args.revision)
        print(json.dumps(manifest.as_dict(), ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
