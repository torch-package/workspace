"""Produce Emilia Qwen3-ASR dual-vote decisions for one language."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from anydataset import AnyDataset, Lang
from anydataset.filter import DecisionStatus, DecisionView

from zhuyin.datasets.emilia import Emilia


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    resource = Emilia(
        split=args.split,
        language=Lang(args.language),
        subset="emilia",
    )
    decisions = resource.asr_agree_decisions(max_new_samples=args.max_new_samples)
    # DecisionView.status() refuses an unprepared HF AnyDataset. Production
    # prepares via allow_prepare, but the initial status poll needs an explicit
    # prepare() (store sources get allow_store_prepare; Emilia does not).
    decisions = _with_prepared_factory(decisions)
    status = decisions.status()
    print(_payload(args, status), flush=True)
    # Default: one produce window (``max_new_samples``). Full-universe replay
    # requires ``--full``; otherwise the loop would ASR the entire Emilia split.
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
                "Emilia ASR-agree decision production made no progress: "
                f"completed={status.completed_samples}, total={status.total_samples}."
            )
        print(_payload(args, status), flush=True)
        if not args.full:
            break
    return 0


def _with_prepared_factory(decisions: DecisionView) -> DecisionView:
    prepared: AnyDataset | None = None

    def factory() -> AnyDataset:
        nonlocal prepared
        if prepared is None:
            opened = decisions.dataset_factory()
            if not isinstance(opened, AnyDataset):
                raise TypeError("Emilia decision factory must return AnyDataset")
            opened.prepare()
            prepared = opened
        return prepared

    return DecisionView(
        rule=decisions.rule,
        dataset_factory=factory,
        labels=decisions.labels,
        input_id=decisions.input_id,
        metrics=decisions.metrics,
        max_new_samples=decisions.max_new_samples,
        permissions=decisions.permissions,
        source=decisions.source,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--language",
        choices=("en",),
        default="en",
        help="Language to dual-vote. EN first; zh follows after accept-rate review.",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int)
    parser.add_argument("--commit-samples", type=int, default=10_000)
    parser.add_argument("--max-shard-samples", type=int, default=100_000)
    parser.add_argument("--write-workers", type=int, default=1)
    parser.add_argument("--write-prefetch", type=int)
    parser.add_argument("--max-new-samples", type=int, default=100_000)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Keep producing until the full source universe is covered.",
    )
    return parser.parse_args(argv)


def _payload(args: argparse.Namespace, status: DecisionStatus) -> str:
    return json.dumps(
        {
            "dataset": "emilia",
            "language": args.language,
            "split": args.split,
            "total_samples": status.total_samples,
            "completed_samples": status.completed_samples,
            "counts": dict(status.counts),
        },
        ensure_ascii=False,
        sort_keys=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
