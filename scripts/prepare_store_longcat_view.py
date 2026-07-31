"""Materialize LongCat codec views for an existing prepared audio store."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__:
    from ._wmt19_tts_codec import LongCatFactory
    from ._wmt19_tts_io import (
        Stage,
        is_ready_store,
        ready_stage,
        stage,
        store_sample_count,
        write_json,
    )
else:
    from _wmt19_tts_codec import LongCatFactory
    from _wmt19_tts_io import (
        Stage,
        is_ready_store,
        ready_stage,
        stage,
        store_sample_count,
        write_json,
    )
from anydataset import AnyDataset, Source, Spec
from anydataset.store import ViewMaterializer
from anydataset.types import Modality, Role, TextMeta, TextReq, TextView


@dataclass(frozen=True)
class StoreLongCatViewConfig:
    input_dir: Path
    output_dir: Path
    split: str
    devices: str
    max_shard_samples: int
    batch_size: int
    num_workers: int
    read_prefetch: int | None
    write_workers: int
    write_prefetch: int | None


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = config_from_args(args)

    started_at = time.perf_counter()
    result = prepare_longcat_view(
        input_dir=config.input_dir,
        output_dir=config.output_dir,
        split=config.split,
        devices=config.devices,
        max_shard_samples=config.max_shard_samples,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        read_prefetch=config.read_prefetch,
        write_workers=config.write_workers,
        write_prefetch=config.write_prefetch,
    )
    summary = {
        "config": run_config(config),
        "stage": result,
        "seconds": time.perf_counter() - started_at,
    }
    write_json(
        config.output_dir / "reports" / "prepare_store_longcat_summary.json",
        summary,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def prepare_longcat_view(
    *,
    input_dir: Path,
    output_dir: Path,
    split: str,
    devices: str,
    max_shard_samples: int,
    batch_size: int,
    num_workers: int,
    read_prefetch: int | None,
    write_workers: int,
    write_prefetch: int | None,
) -> Stage:
    if is_ready_store(output_dir):
        return ready_stage("longcat", output_dir)

    started_at = time.perf_counter()
    ViewMaterializer(
        output_dir,
        split=split,
        max_shard_samples=max_shard_samples,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_factor=read_prefetch,
        write_workers=write_workers,
        write_prefetch=write_prefetch,
        keep_schema=flat_text_schema(),
        input_id=f"store-longcat-{input_dir.name}-{split}",
        provider_id="longcat",
    ).write(
        dataset_factory=StoreDatasetFactory(input_dir, split),
        provider_factory=LongCatFactory(),
        devices=devices,
    )
    return stage(
        "longcat",
        output_dir,
        seconds=time.perf_counter() - started_at,
        sample_count=store_sample_count(output_dir),
    )


@dataclass(frozen=True)
class StoreDatasetFactory:
    input_dir: Path
    split: str

    def __call__(self) -> AnyDataset:
        return AnyDataset(Spec(source=Source.STORE, path=str(self.input_dir), split=self.split))


def flat_text_schema() -> dict[tuple[Role, Modality], TextReq]:
    return {
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT, TextView.SPEAKERS}),
            meta=frozenset({TextMeta.SOURCE_INDEX, TextMeta.LANG}),
        )
    }


def config_from_args(args: argparse.Namespace) -> StoreLongCatViewConfig:
    return StoreLongCatViewConfig(
        input_dir=args.input_dir.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        split=args.split,
        devices=args.devices,
        max_shard_samples=args.max_shard_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        read_prefetch=args.read_prefetch,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
    )


def run_config(config: StoreLongCatViewConfig) -> dict[str, Any]:
    return {
        "input_dir": str(config.input_dir),
        "output_dir": str(config.output_dir),
        "split": config.split,
        "devices": config.devices,
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "read_prefetch": config.read_prefetch,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
        "resume": True,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--max-shard-samples", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--read-prefetch", dest="read_prefetch", type=int)
    parser.add_argument("--write-workers", type=int, default=1)
    parser.add_argument("--write-prefetch", type=int)
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
