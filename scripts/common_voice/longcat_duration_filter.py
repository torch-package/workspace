"""Produce the committed duration selection for one Common Voice LongCat view."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from anydataset.filter import DecisionStatus

from zhuyin.datasets.common_voice import CommonVoice, longcat_duration_rule


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    view = CommonVoice(
        root=args.source_root,
        language=args.language,
        split=args.split,
    ).tokenize("longcat", root=args.view_root)
    decisions = view.filter_decisions(
        longcat_duration_rule(args.max_seconds),
        max_new_samples=args.max_new_samples,
    )
    status = decisions.status()
    print(_payload(args, status), flush=True)
    while status.completed_samples < status.total_samples:
        previous = status.completed_samples
        status = decisions.produce(
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            commit_samples=args.commit_samples,
            max_shard_samples=args.max_shard_samples,
            write_workers=args.write_workers,
            write_prefetch=args.write_prefetch,
        )
        if status.completed_samples <= previous:
            raise RuntimeError(
                "Common Voice LongCat duration decision production made no progress: "
                f"completed={status.completed_samples}, total={status.total_samples}."
            )
        print(_payload(args, status), flush=True)
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--view-root", type=Path)
    parser.add_argument("--language", choices=("en", "zh-CN"), required=True)
    parser.add_argument(
        "--split",
        choices=("train", "dev", "test", "validated", "invalidated", "other"),
        default="train",
    )
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int)
    parser.add_argument("--commit-samples", type=int, default=100_000)
    parser.add_argument("--max-shard-samples", type=int, default=1_000_000)
    parser.add_argument("--write-workers", type=int, default=1)
    parser.add_argument("--write-prefetch", type=int)
    parser.add_argument("--max-new-samples", type=int, default=100_000)
    return parser.parse_args(argv)


def _payload(args: argparse.Namespace, status: DecisionStatus) -> str:
    return json.dumps(
        {
            "language": args.language,
            "split": args.split,
            "max_seconds": args.max_seconds,
            "total_samples": status.total_samples,
            "completed_samples": status.completed_samples,
            "counts": dict(status.counts),
        },
        ensure_ascii=False,
        sort_keys=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
