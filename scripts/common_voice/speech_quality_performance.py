"""Measure the pinned speech-quality predicate on Common Voice waveforms.

The probe loads one Common Voice training prefix, evaluates it with one
configured batch size, and writes throughput plus GPU telemetry. The caller
should launch separate processes for separate batch sizes so model allocator
state does not leak between measurements.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from anydataset.types import AudioItem, AudioMeta, Modality, Role

from scripts._argparse import positive_int
from scripts._io import write_json
from scripts._telemetry import gpu_monitor
from zhuyin.datasets.common_voice import (
    DEFAULT_LANGUAGE,
    DEFAULT_SPEECH_SAMPLE_RATE,
    CommonVoice,
)
from zhuyin.datasets.speech_quality import SpeechQualityFactory, evaluator_identity

if TYPE_CHECKING:
    from anydataset.dataset import MapStyleABC
    from anydataset.filter import FilterDecision
    from anydataset.types import Sample


DEFAULT_SAMPLES = 256
DEFAULT_BATCH_SIZE = 16
DEFAULT_WARMUP_BATCHES = 1
DEFAULT_REPEATS = 3
DEFAULT_TELEMETRY_INTERVAL = 1.0


def main(argv: Sequence[str] | None = None) -> int:
    config = config_from_args(parse_args(argv))
    report = run(config)
    write_json(config.report, report)
    print(report)
    return 0


def run(config: ProbeConfig) -> dict[str, object]:
    """Run one isolated Common Voice speech-quality performance point."""

    os.environ["ANYDATASET_FILTER_DEVICE"] = config.device
    source = CommonVoice(
        root=config.source_root,
        language=config.language,
        split=config.split,
        sample_rate=DEFAULT_SPEECH_SAMPLE_RATE,
    )
    dataset = source.load()
    try:
        samples, read_seconds, audio_seconds = _read_prefix(dataset, config.samples)
        load_started = time.perf_counter()
        predicate = SpeechQualityFactory()()
        load_seconds = time.perf_counter() - load_started

        for _ in range(config.warmup_batches):
            _evaluate(predicate, samples[: config.batch_size], config.device)

        started = time.perf_counter()
        counts: Counter[str] = Counter()
        with gpu_monitor(
            config.report.parent, f"batch-{config.batch_size}", config.telemetry_interval
        ):
            for _ in range(config.repeats):
                for offset in range(0, len(samples), config.batch_size):
                    decisions = _evaluate(
                        predicate,
                        samples[offset : offset + config.batch_size],
                        config.device,
                    )
                    counts.update(_label_value(decision.label) for decision in decisions)
        elapsed = time.perf_counter() - started
    finally:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()

    evaluated_samples = len(samples) * config.repeats
    return {
        "schema": "common-voice-speech-quality-performance-v1",
        "config": {
            "batch_size": config.batch_size,
            "device": config.device,
            "language": config.language,
            "repeats": config.repeats,
            "sample_rate": DEFAULT_SPEECH_SAMPLE_RATE,
            "samples": len(samples),
            "split": config.split,
            "source_root": None if config.source_root is None else str(config.source_root),
            "telemetry_interval_seconds": config.telemetry_interval,
            "warmup_batches": config.warmup_batches,
        },
        "evaluator_identity": evaluator_identity(),
        "evaluator_load_seconds": load_seconds,
        "read_seconds": read_seconds,
        "audio_seconds": audio_seconds,
        "evaluated_samples": evaluated_samples,
        "evaluation_seconds": elapsed,
        "samples_per_second": evaluated_samples / elapsed,
        "audio_seconds_per_second": audio_seconds * config.repeats / elapsed,
        "label_counts": dict(counts),
        "gpu": _telemetry_summary(config.report.parent, config.batch_size),
    }


class ProbeConfig:
    def __init__(
        self,
        *,
        report: Path,
        source_root: Path | None,
        language: str,
        split: str,
        device: str,
        samples: int,
        batch_size: int,
        warmup_batches: int,
        repeats: int,
        telemetry_interval: float,
    ) -> None:
        self.report = report
        self.source_root = source_root
        self.language = language
        self.split = split
        self.device = device
        self.samples = samples
        self.batch_size = batch_size
        self.warmup_batches = warmup_batches
        self.repeats = repeats
        self.telemetry_interval = telemetry_interval


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--language", default=DEFAULT_LANGUAGE)
    parser.add_argument("--split", default="train")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=positive_int, default=DEFAULT_SAMPLES)
    parser.add_argument("--batch-size", type=positive_int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--warmup-batches", type=int, default=DEFAULT_WARMUP_BATCHES)
    parser.add_argument("--repeats", type=positive_int, default=DEFAULT_REPEATS)
    parser.add_argument("--telemetry-interval", type=float, default=DEFAULT_TELEMETRY_INTERVAL)
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> ProbeConfig:
    if args.warmup_batches < 0:
        raise ValueError("warmup_batches must be non-negative.")
    if args.telemetry_interval < 0:
        raise ValueError("telemetry_interval must be non-negative.")
    return ProbeConfig(
        report=args.report,
        source_root=args.source_root,
        language=args.language,
        split=args.split,
        device=args.device,
        samples=args.samples,
        batch_size=args.batch_size,
        warmup_batches=args.warmup_batches,
        repeats=args.repeats,
        telemetry_interval=args.telemetry_interval,
    )


def _read_prefix(dataset: MapStyleABC, requested: int) -> tuple[tuple[Sample, ...], float, float]:
    started = time.perf_counter()
    samples: list[Sample] = []
    audio_seconds = 0.0
    for index in range(min(len(dataset), requested)):
        sample = dataset[index]
        samples.append(sample)
        audio = cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])
        audio_seconds += float(audio.meta[AudioMeta.DURATION])
    elapsed = time.perf_counter() - started
    if not samples:
        raise RuntimeError("Common Voice probe found no samples in the requested prefix.")
    return tuple(samples), elapsed, audio_seconds


def _evaluate(
    predicate: object, samples: Sequence[Sample], device: str
) -> tuple[FilterDecision, ...]:
    if not samples:
        return ()
    call_batch = getattr(predicate, "call_batch", None)
    if not callable(call_batch):
        raise TypeError("speech quality predicate does not expose call_batch().")
    result = call_batch(samples)
    decisions = tuple(cast(Iterable[FilterDecision], result))
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()
    return cast(tuple[FilterDecision, ...], decisions)


def _label_value(label: object) -> str:
    if isinstance(label, str):
        return label
    value = getattr(label, "value", None)
    if isinstance(value, str):
        return value
    raise TypeError("speech quality decision labels must be strings.")


def _telemetry_summary(report_dir: Path, batch_size: int) -> dict[str, object]:
    path = report_dir / f"gpu_batch-{batch_size}.csv"
    if not path.is_file():
        return {"available": False, "csv_path": str(path)}
    from scripts._telemetry import summarize_gpu_csv

    return summarize_gpu_csv(path)


if __name__ == "__main__":
    raise SystemExit(main())
