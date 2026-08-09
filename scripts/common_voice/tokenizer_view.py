"""Inspect or produce incrementally materialized Common Voice tokenizer views.

``status`` and dataset loading are read-only. Each ``produce`` invocation loads
the tokenizer model and advances a bounded amount of durable coverage.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from anydataset.store import MaterializationStatus

from zhuyin.datasets.common_voice import CommonVoice

if TYPE_CHECKING:
    from zhuyin.datasets._tokenization import TokenizedView


@dataclass(frozen=True)
class TokenizerViewConfig:
    """Resolved options for one Common Voice tokenizer-view operation."""

    command: str
    tokenizer: str
    root: Path | None
    source_root: Path | None
    split: str
    devices: tuple[str, ...] = ("cpu",)
    max_new_samples: int | None = None
    max_shard_samples: int = 100_000
    batch_size: int = 1
    commit_samples: int | None = None
    costs: tuple[int, ...] | None = None
    max_batch_memory: int | None = None
    num_workers: int = 0
    prefetch_factor: int | None = None
    write_workers: int = 1
    write_prefetch: int | None = None

    def view(self) -> TokenizedView[CommonVoice]:
        """Return the deferred tokenizer view without loading source or model."""

        return CommonVoice(root=self.source_root, split=self.split).tokenize(
            self.tokenizer,
            root=self.root,
        )


def status(config: TokenizerViewConfig) -> dict[str, object]:
    """Return canonical/staging coverage without constructing the provider."""

    return _summary(config, config.view().status())


def produce(config: TokenizerViewConfig) -> dict[str, object]:
    """Run one bounded tokenizer producer step."""

    view = config.view()
    view.produce(
        device=config.devices,
        max_new_samples=config.max_new_samples,
        max_shard_samples=config.max_shard_samples,
        batch_size=config.batch_size,
        commit_samples=config.commit_samples,
        costs=config.costs,
        max_batch_memory=config.max_batch_memory,
        num_workers=config.num_workers,
        prefetch_factor=config.prefetch_factor,
        write_workers=config.write_workers,
        write_prefetch=config.write_prefetch,
    )
    return _summary(config, view.status())


def run(config: TokenizerViewConfig) -> dict[str, object]:
    """Run one parsed Common Voice tokenizer-view command."""

    if config.command == "status":
        return status(config)
    if config.command == "produce":
        return produce(config)
    raise ValueError(f"Unsupported Common Voice tokenizer-view command: {config.command!r}.")


def config_from_args(args: argparse.Namespace) -> TokenizerViewConfig:
    """Convert CLI arguments into the typed workflow contract."""

    devices = getattr(args, "devices", None)
    device = getattr(args, "device", None)
    return TokenizerViewConfig(
        command=args.command,
        tokenizer=args.tokenizer,
        root=args.root,
        source_root=args.source_root,
        split=args.split,
        devices=tuple(devices) if devices is not None else (device or "cpu",),
        max_new_samples=getattr(args, "max_new_samples", None),
        max_shard_samples=getattr(args, "max_shard_samples", 100_000),
        batch_size=getattr(args, "batch_size", 1),
        commit_samples=getattr(args, "commit_samples", None),
        costs=_load_costs(getattr(args, "costs_file", None)),
        max_batch_memory=getattr(args, "max_batch_memory", None),
        num_workers=getattr(args, "num_workers", 0),
        prefetch_factor=getattr(args, "prefetch_factor", None),
        write_workers=getattr(args, "write_workers", 1),
        write_prefetch=getattr(args, "write_prefetch", None),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the public status/produce command line."""

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser(
        "status",
        help="inspect canonical and staging coverage without loading the tokenizer",
    )
    _view_arguments(status_parser)

    produce_parser = subparsers.add_parser(
        "produce",
        help="run one bounded tokenizer producer step",
    )
    _view_arguments(produce_parser)
    device_group = produce_parser.add_mutually_exclusive_group()
    device_group.add_argument("--device")
    device_group.add_argument("--devices", nargs="+")
    produce_parser.add_argument("--max-new-samples", type=int)
    produce_parser.add_argument("--max-shard-samples", type=int, default=100_000)
    produce_parser.add_argument("--batch-size", type=int, default=1)
    produce_parser.add_argument("--commit-samples", type=int)
    produce_parser.add_argument(
        "--costs-file",
        type=Path,
        help="JSON array of positive per-sample costs for length-aware batching",
    )
    produce_parser.add_argument("--max-batch-memory", type=int)
    produce_parser.add_argument("--num-workers", type=int, default=0)
    produce_parser.add_argument("--prefetch-factor", type=int)
    produce_parser.add_argument("--write-workers", type=int, default=1)
    produce_parser.add_argument("--write-prefetch", type=int)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and print one stable JSON summary."""

    summary = run(config_from_args(parse_args(argv)))
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _view_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("tokenizer")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--split", default="train")


def _summary(
    config: TokenizerViewConfig,
    materialization: MaterializationStatus,
) -> dict[str, object]:
    values: dict[str, object] = _json_value(asdict(materialization))
    return {
        "tokenizer": config.tokenizer,
        "split": config.split,
        **values,
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _load_costs(path: Path | None) -> tuple[int, ...] | None:
    if path is None:
        return None
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list) or not value:
        raise ValueError("costs file must contain a non-empty JSON array.")
    costs = tuple(value)
    if any(isinstance(cost, bool) or not isinstance(cost, int) or cost <= 0 for cost in costs):
        raise ValueError("costs file must contain positive integers.")
    return costs


if __name__ == "__main__":
    raise SystemExit(main())
