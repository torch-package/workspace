"""Build WMT19 TTS codec views through one public script entry.

The entry owns CLI parsing for LongCat, DAC, Stable Codec, and UniCodec views.
The actual materialization logic stays in :mod:`scripts.wmt19_tts.codec`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from scripts.wmt19_tts.codec import (
    prepare_dac,
    prepare_longcat,
    prepare_stable_codec,
    prepare_unicodec,
)
from scripts.wmt19_tts.io import Stage, write_json
from scripts.wmt19_tts.store import resolve_root
from zhuyin.datasets.wmt19._wmt19_tts_store import (
    DEFAULT_STABLE_QUANTIZER,
    StableQuantizer,
)
from zhuyin.env import context

Prepare = Callable[..., Stage]


@dataclass(frozen=True)
class CodecViewConfig:
    """Resolved options for one WMT19 TTS codec-view materialization run."""

    codec: str
    prepare: Prepare
    root: Path | None
    split: str
    devices: str
    max_shard_samples: int
    batch_size: int
    num_workers: int
    read_prefetch: int | None
    write_workers: int
    write_prefetch: int | None
    codec_options: dict[str, object]


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = config_from_args(args)
    with context():
        config = with_resolved_root(config)
        summary = prepare_view(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def with_resolved_root(config: CodecViewConfig) -> CodecViewConfig:
    root = resolve_root(config.root)
    root.mkdir(parents=True, exist_ok=True)
    return replace(config, root=root)


def prepare_view(config: CodecViewConfig) -> dict[str, object]:
    started_at = time.perf_counter()
    stage = config.prepare(**prepare_config(config))
    summary = {
        "config": run_config(config),
        "stage": stage,
        "seconds": time.perf_counter() - started_at,
    }
    root = resolved_config_root(config)
    write_json(root / "reports" / f"prepare_{stage['name']}_summary.json", summary)
    return summary


def resolved_config_root(config: CodecViewConfig) -> Path:
    if config.root is None:
        raise ValueError("codec view root must be resolved before preparation.")
    return config.root


def prepare_config(config: CodecViewConfig) -> dict[str, object]:
    values = {
        "root": config.root,
        "split": config.split,
        "devices": config.devices,
        "max_shard_samples": config.max_shard_samples,
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "read_prefetch": config.read_prefetch,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
    }
    values.update(config.codec_options)
    return cast(dict[str, object], values)


def run_config(config: CodecViewConfig) -> dict[str, object]:
    values = prepare_config(config)
    root = config.root
    if config.codec == "longcat" and root is not None:
        values.update(
            tts_store=root / "base",
            longcat_store=root / "longcat",
        )
    for key, value in list(values.items()):
        if isinstance(value, Path):
            values[key] = str(value)
        elif isinstance(value, StableQuantizer):
            values[key] = value.value
    values.update(codec=config.codec, resume=True)
    if config.codec != "longcat":
        values["keep_text"] = True
    return values


def config_from_args(args: argparse.Namespace) -> CodecViewConfig:
    codec_options: dict[str, object]
    if args.codec == "longcat":
        codec_options = {}
    elif args.codec == "dac":
        codec_options = {
            "cache_dir": args.dac_cache_dir,
            "model_type": args.model_type,
            "model_bitrate": args.model_bitrate,
            "tag": args.tag,
            "n_quantizers": args.n_quantizers,
            "local_files_only": args.local_files_only,
        }
    elif args.codec == "stable":
        codec_options = {
            "version": args.version,
            "pretrained_model": args.pretrained_model,
            "posthoc_bottleneck": args.posthoc_bottleneck,
            "normalize": args.normalize,
        }
    elif args.codec == "unicodec":
        codec_options = {
            "cache_dir": args.unicodec_cache_dir,
            "domain": args.domain,
            "bandwidth_id": args.bandwidth_id,
            "local_files_only": args.local_files_only,
        }
    else:
        raise ValueError(f"Unsupported codec: {args.codec}")
    return CodecViewConfig(
        codec=args.codec,
        prepare=cast(Prepare, args.prepare),
        root=args.root,
        split=args.split,
        devices=args.devices,
        max_shard_samples=args.max_shard_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        read_prefetch=args.read_prefetch,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        codec_options=codec_options,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare WMT19 TTS codec views.")
    subparsers = parser.add_subparsers(dest="codec", required=True)

    codec_parser(subparsers, "longcat", prepare_longcat, default_batch_size=1)

    dac = codec_parser(subparsers, "dac", prepare_dac)
    dac.add_argument("--dac-cache-dir", type=Path)
    dac.add_argument("--model-type", choices=("16khz", "24khz", "44khz"), default="44khz")
    dac.add_argument("--model-bitrate", choices=("8kbps", "16kbps"), default="8kbps")
    dac.add_argument("--tag", default="latest")
    dac.add_argument("--n-quantizers", type=int)
    dac.add_argument("--local-files-only", action="store_true")

    stable = codec_parser(subparsers, "stable", prepare_stable_codec)
    stable.add_argument("--version", default="speech-16k")
    stable.add_argument("--pretrained-model")
    stable.add_argument(
        "--posthoc-bottleneck",
        type=StableQuantizer,
        choices=tuple(StableQuantizer),
        default=DEFAULT_STABLE_QUANTIZER,
    )
    stable.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True)

    unicodec = codec_parser(subparsers, "unicodec", prepare_unicodec)
    unicodec.add_argument("--unicodec-cache-dir", type=Path)
    unicodec.add_argument("--domain", choices=("0", "1", "2"), default="0")
    unicodec.add_argument("--bandwidth-id", type=int, default=0)
    unicodec.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args(argv)


def codec_parser(
    subparsers: Any,
    name: str,
    prepare: Prepare,
    *,
    default_batch_size: int = 4,
) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(name)
    parser.set_defaults(prepare=prepare)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--max-shard-samples", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=default_batch_size)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--read-prefetch", type=int)
    parser.add_argument("--write-workers", type=int, default=1)
    parser.add_argument("--write-prefetch", type=int)
    return parser


if __name__ == "__main__":
    main()
