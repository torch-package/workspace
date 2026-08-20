"""Scan UniST raw rows with the committed workspace filter."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from zhuyin.datasets._unist_filter import (
    UNIST_FILTER_REVISION,
    target_bicodec_nonempty,
)
from zhuyin.datasets.unist import DEFAULT_DATASET_REVISION, UniST


def scan_split(split: str, *, bad_output: Path | None = None) -> dict[str, Any]:
    """Scan one raw UniST split and return deterministic filter counts."""

    source = UniST(split=split).raw().dataset
    bad_file = None
    try:
        if bad_output is not None:
            bad_output.parent.mkdir(parents=True, exist_ok=True)
            bad_file = bad_output.open("a", encoding="utf-8")
        total = 0
        accepted = 0
        for index in range(len(source)):
            row = source[index]
            total += 1
            if target_bicodec_nonempty(row):
                accepted += 1
            elif bad_file is not None:
                bad_file.write(
                    json.dumps(
                        {"split": split, "index": index, "reason": UNIST_FILTER_REVISION},
                        ensure_ascii=True,
                    )
                    + "\n"
                )
        return {
            "split": split,
            "revision": DEFAULT_DATASET_REVISION,
            "filter_revision": UNIST_FILTER_REVISION,
            "total": total,
            "accepted": accepted,
            "rejected": total - accepted,
        }
    finally:
        if bad_file is not None:
            bad_file.close()


def _splits(values: Iterable[str] | None) -> tuple[str, ...]:
    selected = tuple(values or ())
    if not selected:
        return ("train", "validation")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", action="append", help="split to scan; defaults to train and validation")
    parser.add_argument("--output", type=Path, required=True, help="summary JSONL output path")
    parser.add_argument("--bad-output", type=Path, help="optional JSONL path for rejected raw indexes")
    args = parser.parse_args()

    summaries = [scan_split(split, bad_output=args.bad_output) for split in _splits(args.split)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(item, ensure_ascii=True) for item in summaries) + "\n",
        encoding="utf-8",
    )
    for item in summaries:
        print(json.dumps(item, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
