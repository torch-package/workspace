"""Materialize the English Emilia BiCodec or GLM4 audio-token view."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from anydataset import Lang

from zhuyin.datasets.emilia import Emilia


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    resource = Emilia(split=args.split, language=Lang.EN, subset="emilia")
    view = resource.tokenize(args.tokenizer, root=args.output_root)
    status = view.produce(
        device=args.device,
        max_new_samples=args.max_new_samples,
        max_shard_samples=args.max_shard_samples,
        batch_size=args.batch_size,
        commit_samples=args.commit_samples,
        max_batch_memory=args.max_batch_memory,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
    )
    print(
        json.dumps(
            {
                "dataset": "emilia",
                "language": "en",
                "split": args.split,
                "tokenizer": args.tokenizer,
                **status.to_dict(),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", choices=("bicodec", "glm4"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-samples", type=_positive_int)
    parser.add_argument("--max-shard-samples", type=_positive_int, default=100_000)
    parser.add_argument("--batch-size", type=_positive_int)
    parser.add_argument("--commit-samples", type=_positive_int, default=1024)
    parser.add_argument("--max-batch-memory", type=_positive_int)
    parser.add_argument("--num-workers", type=_non_negative_int, default=8)
    parser.add_argument("--prefetch-factor", type=_positive_int, default=2)
    parser.add_argument("--write-workers", type=_non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=_positive_int, default=2)
    args = parser.parse_args(argv)
    if args.batch_size is None:
        args.batch_size = 24 if args.tokenizer == "bicodec" else 32
    if args.max_batch_memory is None:
        args.max_batch_memory = 55_000 if args.tokenizer == "bicodec" else 1_000_000
    return args


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must not be negative")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
