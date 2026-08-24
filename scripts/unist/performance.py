"""Measure the UniST BiCodec-to-LongCat materialization pipeline."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import torch
from anydataset.types import AudioItem, AudioView, Modality, Role

from scripts._telemetry import gpu_monitor
from scripts.unist.longcat import Config, UniSTSourceFactory
from scripts.unist.longcat import run as materialize

_BICODEC_SEMANTIC_RATE = 50.0


def run(config: argparse.Namespace) -> dict[str, object]:
    source_factory = UniSTSourceFactory(config.split, config.revision)
    valid_audio_seconds = _valid_audio_seconds(source_factory, config.samples)
    telemetry_root = config.output_root.with_name(config.output_root.name + "-telemetry")
    materializer_config = Config(
        split=config.split,
        revision=config.revision,
        output_root=config.output_root,
        device=config.device,
        max_shard_samples=100_000,
        batch_size=1,
        commit_samples=config.commit_samples,
        max_new_samples=config.samples,
        finalize=False,
    )
    started = time.perf_counter()
    with gpu_monitor(
        telemetry_root, "unist-longcat", config.telemetry_interval
    ):
        result = materialize(materializer_config)
    elapsed = time.perf_counter() - started
    semantic_tokens = valid_audio_seconds * _BICODEC_SEMANTIC_RATE
    return {
        "schema": "unist-longcat-performance-v1",
        "config": {
            "split": config.split,
            "samples": config.samples,
            "device": config.device,
            "commit_samples": config.commit_samples,
            "telemetry_interval_seconds": config.telemetry_interval,
            "output_root": str(config.output_root),
        },
        "elapsed_seconds": elapsed,
        "samples_per_second": config.samples / elapsed,
        "valid_audio_seconds": valid_audio_seconds,
        "valid_audio_seconds_per_second": valid_audio_seconds / elapsed,
        "semantic_tokens": semantic_tokens,
        "semantic_tokens_per_second": semantic_tokens / elapsed,
        "materializer": result,
        "gpu": _telemetry_summary(telemetry_root),
    }


def _valid_audio_seconds(source_factory: UniSTSourceFactory, samples: int) -> float:
    source = source_factory()
    try:
        total = 0.0
        for index in range(min(samples, len(source))):
            sample = source[index]
            for role in (Role.SOURCE, Role.TARGET):
                audio = cast(AudioItem, sample[role, Modality.AUDIO])
                value = audio.views[AudioView.BICODEC]
                if not isinstance(value, Mapping):
                    raise TypeError("UniST BiCodec view must be a mapping.")
                semantic = value["semantic"]
                if not isinstance(semantic, torch.Tensor):
                    raise TypeError("UniST semantic codes must be tensors.")
                total += semantic.shape[0] / _BICODEC_SEMANTIC_RATE
        return total
    finally:
        close = getattr(source, "close", None)
        if callable(close):
            close()


def _telemetry_summary(report_root: Path) -> dict[str, object]:
    csv_path = report_root / "gpu_unist-longcat.csv"
    if not csv_path.is_file():
        return {"available": False, "csv_path": str(csv_path)}
    from scripts._telemetry import summarize_gpu_csv

    return summarize_gpu_csv(csv_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision")
    parser.add_argument("--samples", type=_positive_int, default=1024)
    parser.add_argument("--commit-samples", type=_positive_int, default=64)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--telemetry-interval", type=float, default=1.0)
    return parser.parse_args(argv)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    if config.telemetry_interval < 0:
        raise ValueError("telemetry interval must be non-negative.")
    report = run(config)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
