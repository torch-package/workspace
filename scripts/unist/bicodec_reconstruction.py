"""Produce independent, resumable UniST reconstruction stages.

The waveform stage and downstream tokenizer stages are deliberately separate
commands.  Tokenizer stages (GLM4, LongCat) can follow the committed waveform
coverage while a different process is still producing it; readers should use
the resource's ``open_live`` method.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts._argparse import non_negative_int, positive_float, positive_int
from zhuyin.datasets.unist import DEFAULT_DATASET_REVISION, UniST
from zhuyin.datasets.unist_reconstruction import UniSTDecodedWaveform

_TOKENIZER_STAGES = frozenset({"glm4", "longcat"})


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    source = UniST(split=args.split, revision=args.revision)
    waveform = source.decode_bicodec(root=args.waveform_root)
    tokenizers = {
        name: waveform.tokenize(name, root=_tokenizer_root(args, name))
        for name in sorted(_TOKENIZER_STAGES)
    }

    if args.command == "status":
        result = {
            "waveform": waveform.status().to_dict(),
            **{name: view.status().to_dict() for name, view in tokenizers.items()},
        }
    elif args.stage == "waveform":
        result = _produce_waveform(waveform, args)
    else:
        result = _produce_tokenizer(waveform, tokenizers[args.stage], args.stage, args)

    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


def _tokenizer_root(args: argparse.Namespace, name: str) -> Path | None:
    if name == "glm4":
        return args.glm4_root
    if name == "longcat":
        return args.longcat_root
    raise KeyError(name)


def _produce_waveform(
    waveform: UniSTDecodedWaveform,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Keep calling produce until sealed or the sample budget is spent.

    AnyDataset segment ``produce()`` may return early after publishing leftover
    staging fragments (one commit quantum) without consuming
    ``max_new_samples``.  Looping matches the tokenizer ``--follow`` contract
    for a sealed UniST upstream that still has a long remaining prefix.
    """

    started = time.monotonic()
    produced = 0
    last = None
    idle_rounds = 0
    while True:
        before = waveform.status().completed_samples
        options = _produce_options(args)
        if args.max_new_samples is not None:
            remaining = args.max_new_samples - produced
            if remaining <= 0:
                break
            options["max_new_samples"] = remaining
        last = waveform.produce(**options)
        gained = last.completed_samples - before
        if gained > 0:
            produced += gained
            idle_rounds = 0
        else:
            idle_rounds += 1
        if last.sealed:
            break
        if args.max_new_samples is not None and produced >= args.max_new_samples:
            break
        if idle_rounds >= 3:
            break
        if gained <= 0:
            time.sleep(args.poll_interval)

    return {
        "stage": "waveform",
        "produced_samples": produced,
        "elapsed_seconds": time.monotonic() - started,
        "status": (None if last is None else last.to_dict()),
    }


def _produce_tokenizer(
    waveform: UniSTDecodedWaveform,
    derived_view: Any,
    stage: str,
    args: argparse.Namespace,
) -> dict[str, object]:
    if not args.follow:
        return derived_view.produce(**_produce_options(args)).to_dict()

    started = time.monotonic()
    produced = 0
    last = None
    while True:
        upstream = waveform.status()
        derived = derived_view.status()
        available = upstream.completed_samples - derived.completed_samples
        if available < 0:
            raise RuntimeError(f"{stage} coverage exceeds decoded-waveform coverage.")
        if args.max_new_samples is not None:
            remaining = args.max_new_samples - produced
            available = min(available, max(remaining, 0))
        if available > 0:
            before = derived.completed_samples
            last = derived_view.produce(**{**_produce_options(args), "max_new_samples": available})
            derived = derived_view.status()
            produced += derived.completed_samples - before
        if upstream.sealed and derived.completed_samples >= upstream.completed_samples:
            break
        if args.max_new_samples is not None and produced >= args.max_new_samples:
            break
        time.sleep(args.poll_interval)

    return {
        "stage": stage,
        "produced_samples": produced,
        "elapsed_seconds": time.monotonic() - started,
        "status": (None if last is None else last.to_dict()),
    }


def _produce_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "device": args.device,
        "max_new_samples": args.max_new_samples,
        "max_shard_samples": args.max_shard_samples,
        "batch_size": args.batch_size,
        "commit_samples": args.commit_samples,
        "num_workers": args.num_workers,
        "prefetch_factor": args.prefetch_factor,
        "write_workers": args.write_workers,
        "write_prefetch": args.write_prefetch,
    }


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "produce"))
    parser.add_argument("stage", choices=("waveform", "glm4", "longcat"), nargs="?")
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--waveform-root", type=Path)
    parser.add_argument("--glm4-root", type=Path)
    parser.add_argument("--longcat-root", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-samples", type=positive_int)
    parser.add_argument("--max-shard-samples", type=positive_int, default=100_000)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--commit-samples", type=positive_int, default=1_024)
    parser.add_argument("--num-workers", type=non_negative_int, default=0)
    parser.add_argument("--prefetch-factor", type=positive_int)
    parser.add_argument("--write-workers", type=non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=positive_int)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--poll-interval", type=positive_float, default=30.0)
    args = parser.parse_args(argv)
    if args.command == "status":
        if args.stage is not None:
            parser.error("status does not take a stage; it reports all stages")
    elif args.stage is None:
        parser.error("produce requires a stage")
    if args.stage == "waveform" and args.follow:
        parser.error("waveform stage has a sealed UniST upstream and does not follow")
    return args


if __name__ == "__main__":
    raise SystemExit(main())
