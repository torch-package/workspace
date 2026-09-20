"""Materialize a CoVoST 2 BiCodec/GLM4/LongCat audio-token view."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from scripts._argparse import non_negative_int, positive_int
from scripts._audio_tokenizers import tokenizer_view_binding
from scripts._telemetry import log_stage, materialization_heartbeat
from zhuyin.datasets.covost2 import CoVoST2

_log_stage = partial(log_stage, "COVOST2_TOKENIZER_STAGE")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.monotonic()
    _log_stage(
        "args",
        started,
        tokenizer=args.tokenizer,
        split=args.split,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        output_root=str(args.output_root) if args.output_root is not None else "<default>",
        device=args.device,
        max_new_samples=args.max_new_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        payload_integrity_level=args.payload_integrity_level,
    )
    resource = CoVoST2(
        split=args.split,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
    )
    _log_stage("resource_constructed", started, config_name=resource.config_name)
    view = resource.tokenize(args.tokenizer, root=args.output_root)
    _log_stage("view_bound", started, tokenizer=args.tokenizer)
    _log_stage("status_start", started)
    initial_status = view.status()
    _log_stage("status_done", started, status=initial_status.to_dict())
    binding = tokenizer_view_binding(view)
    _log_stage(
        "produce_paths",
        started,
        output_dir=str(binding.output_dir),
        staging_dir=str(binding.staging_dir) if binding.staging_dir is not None else None,
    )
    produce_kwargs = {
        "device": args.device,
        "max_new_samples": args.max_new_samples,
        "max_shard_samples": args.max_shard_samples,
        "batch_size": args.batch_size,
        "commit_samples": args.commit_samples,
        "max_batch_memory": args.max_batch_memory,
        "num_workers": args.num_workers,
        "prefetch_factor": args.prefetch_factor,
        "write_workers": args.write_workers,
        "write_prefetch": args.write_prefetch,
        "payload_integrity_level": args.payload_integrity_level,
    }
    _log_stage("produce_options", started, **produce_kwargs)
    output_dir = Path(initial_status.output_dir)
    _log_stage("produce_start", started)
    with materialization_heartbeat(
        output_dir,
        started=started,
        interval=args.log_interval,
        log=_log_stage,
    ):
        status = view.produce(**produce_kwargs)
    _log_stage("produce_done", started, status=status.to_dict())
    print(
        json.dumps(
            {
                "dataset": "covost2",
                "config_name": resource.config_name,
                "split": args.split,
                "source_lang": args.source_lang,
                "target_lang": args.target_lang,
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
    parser.add_argument("tokenizer", choices=("bicodec", "glm4", "longcat"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--source-lang", default="zh")
    parser.add_argument("--target-lang", default="en")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-samples", type=positive_int)
    parser.add_argument("--max-shard-samples", type=positive_int, default=100_000)
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--commit-samples", type=positive_int, default=1024)
    parser.add_argument("--max-batch-memory", type=positive_int)
    parser.add_argument("--num-workers", type=non_negative_int, default=8)
    parser.add_argument("--prefetch-factor", type=positive_int, default=2)
    parser.add_argument("--write-workers", type=non_negative_int, default=1)
    parser.add_argument("--write-prefetch", type=positive_int, default=2)
    parser.add_argument(
        "--payload-integrity-level",
        choices=("fast", "normal", "full"),
        default="fast",
        help="Segment commit payload validation level; fast skips tar body reads.",
    )
    parser.add_argument(
        "--log-interval",
        type=positive_int,
        default=60,
        help="Seconds between produce heartbeat lines while materialization runs.",
    )
    args = parser.parse_args(argv)
    if args.batch_size is None:
        if args.tokenizer == "bicodec":
            args.batch_size = 24
        elif args.tokenizer == "glm4":
            args.batch_size = 32
        else:
            args.batch_size = 8
    if args.max_batch_memory is None:
        if args.tokenizer == "glm4":
            args.max_batch_memory = 1_000_000
        else:
            args.max_batch_memory = 55_000
    return args


if __name__ == "__main__":
    raise SystemExit(main())
