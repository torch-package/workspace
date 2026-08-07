"""Materialize a LongCat view over a published streaming-S2ST waveform store."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from anydataset.store import ViewMaterializer
from anydataset.store.reader import read_store_manifest
from anydataset.types import Modality, Role, Sample, TextMeta, TextReq, TextView
from torch.utils.data import Dataset

from scripts.wmt19_tts.io import Stage, is_ready_store, ready_stage, stage, write_json
from zhuyin.datasets._audio_tokenizers import audio_tokenizer
from zhuyin.datasets.wmt19 import streaming_s2st
from zhuyin.env import context


@dataclass(frozen=True)
class CodecViewConfig:
    root: Path
    split: str
    devices: str
    max_shard_samples: int
    batch_size: int
    num_workers: int
    read_prefetch: int | None
    write_workers: int
    write_prefetch: int | None
    input_id: str | None
    provider_id: str


@dataclass(frozen=True)
class WaveformFactory:
    root: Path
    split: str

    def __call__(self) -> Dataset[Sample]:
        dataset = streaming_s2st.waveform(root=self.root, split=self.split).load()
        return cast(Dataset[Sample], cast(object, dataset))


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    with context():
        config = config_from_args(args)
        started_at = time.perf_counter()
        result = prepare_codec_view(config)
        summary = {
            "config": run_config(config),
            "stage": result,
            "seconds": time.perf_counter() - started_at,
        }
        write_json(
            config.root / "reports" / "prepare_streaming_s2st_longcat_summary.json",
            summary,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


def prepare_codec_view(config: CodecViewConfig) -> Stage:
    """Encode each published waveform sample exactly once."""

    output = config.root / streaming_s2st.Codec.LONGCAT.value
    source_count = read_store_manifest(config.root / "base").sample_count
    if is_ready_store(output):
        result = ready_stage(streaming_s2st.Codec.LONGCAT.value, output)
        _validate_sample_count(source_count, cast(int, result["sample_count"]))
        return result

    source = WaveformFactory(config.root, config.split)
    started_at = time.perf_counter()
    ViewMaterializer(
        output,
        split=config.split,
        max_shard_samples=config.max_shard_samples,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        prefetch_factor=config.read_prefetch,
        write_workers=config.write_workers,
        write_prefetch=config.write_prefetch,
        keep_schema=pair_text_schema(),
        input_id=config.input_id or input_id(config.root / "base"),
        provider_id=config.provider_id,
    ).write(
        dataset_factory=source,
        provider_factory=audio_tokenizer("longcat"),
        devices=config.devices,
    )
    manifest = read_store_manifest(output)
    _validate_sample_count(source_count, manifest.sample_count)
    return stage(
        streaming_s2st.Codec.LONGCAT.value,
        output,
        seconds=time.perf_counter() - started_at,
        sample_count=manifest.sample_count,
    )


def input_id(store: Path) -> str:
    """Derive a stable semantic identity from a ready base-store manifest."""

    manifest = read_store_manifest(store)
    provenance = ",".join(
        f"{key}={value}" for key, value in sorted(manifest.provenance.items())
    )
    return (
        f"streaming-s2st-{manifest.dataset_id}-{manifest.split}-"
        f"{manifest.sample_count}-{provenance or 'no-provenance'}"
    )


def pair_text_schema() -> dict[tuple[Role, Modality], TextReq]:
    requirement = TextReq(
        views=frozenset({TextView.TEXT}),
        meta=frozenset({TextMeta.LANG}),
    )
    return {
        (Role.SOURCE, Modality.TEXT): requirement,
        (Role.TARGET, Modality.TEXT): requirement,
    }


def config_from_args(args: argparse.Namespace) -> CodecViewConfig:
    return CodecViewConfig(
        root=streaming_s2st.dataset_root(args.root).resolve(),
        split=args.split,
        devices=args.devices,
        max_shard_samples=args.max_shard_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        read_prefetch=args.read_prefetch,
        write_workers=args.write_workers,
        write_prefetch=args.write_prefetch,
        input_id=args.input_id,
        provider_id=args.provider_id,
    )


def run_config(config: CodecViewConfig) -> dict[str, Any]:
    return {
        "root": str(config.root),
        "waveform_store": str(config.root / "base"),
        "codec_store": str(config.root / streaming_s2st.Codec.LONGCAT.value),
        "split": config.split,
        "devices": config.devices,
        "max_shard_samples": config.max_shard_samples,
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "read_prefetch": config.read_prefetch,
        "write_workers": config.write_workers,
        "write_prefetch": config.write_prefetch,
        "input_id": config.input_id,
        "provider_id": config.provider_id,
        "resume": True,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--max-shard-samples", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--read-prefetch", type=int)
    parser.add_argument("--write-workers", type=int, default=1)
    parser.add_argument("--write-prefetch", type=int)
    parser.add_argument("--input-id")
    parser.add_argument("--provider-id", default="longcat")
    return parser.parse_args(argv)


def _validate_sample_count(source_count: int, codec_count: int) -> None:
    if codec_count != source_count:
        raise RuntimeError(
            "streaming-S2ST codec materialization changed the sample count: "
            f"{source_count} -> {codec_count}."
        )


if __name__ == "__main__":
    main()
