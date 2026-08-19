"""Profile the Common Voice BiCodec provider without materializing a store.

The probe loads a bounded waveform prefix, collates the same schema used by
the materializer, and calls the pinned provider directly.  It records a small
Chrome trace around provider calls plus one-second ``nvidia-smi`` telemetry,
so CPU preprocessing, CUDA kernels, and provider-boundary time can be
distinguished from the read/write pipeline.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from anydataset.dataset.collate import SchemaBatch, collate_fn
from anydataset.types import AudioView, Modality, Role

from scripts._argparse import positive_int
from scripts._io import write_json
from scripts._telemetry import gpu_monitor, summarize_gpu_csv
from zhuyin._model_factories import audio_tokenizer_factory
from zhuyin.datasets.common_voice import DEFAULT_LANGUAGE, CommonVoice


def main(argv: Sequence[str] | None = None) -> int:
    config = _config(parse_args(argv))
    report = run(config)
    write_json(config.report, report)
    # tempfile.NamedTemporaryFile uses 0600 regardless of the process umask;
    # profiler reports are shared debug artifacts, so publish them readable.
    config.report.chmod(0o666)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def run(config: "ProfileConfig") -> dict[str, object]:
    """Run a bounded direct provider profile and return its JSON report."""

    if not torch.cuda.is_available() or not config.device.startswith("cuda"):
        raise RuntimeError("BiCodec provider profiling requires a CUDA device.")

    source = CommonVoice(
        root=config.source_root,
        language=config.language,
        split=config.split,
        sample_rate=16_000,
    )
    dataset = source.load()
    try:
        requested_samples = config.samples
        if config.measure_samples is not None:
            requested_samples = max(
                requested_samples,
                config.measure_samples + config.warmup_batches * config.batch_size,
            )
        samples = tuple(
            dataset[index] for index in range(min(len(dataset), requested_samples))
        )
        if not samples:
            raise RuntimeError("Common Voice profile found no samples.")
        if config.measure_samples is not None and len(samples) < config.measure_samples:
            raise RuntimeError(
                f"Common Voice profile found only {len(samples)} samples; "
                f"{config.measure_samples} are required."
            )
        batches = tuple(
            _collate(
                samples[offset : offset + config.batch_size],
                reader_pinned=config.reader_pinned,
            )
            for offset in range(0, len(samples), config.batch_size)
        )

        load_started = time.perf_counter()
        provider = audio_tokenizer_factory(
            "bicodec",
            non_blocking=config.non_blocking,
        )(config.device)
        _synchronize(config.device)
        load_seconds = time.perf_counter() - load_started

        for batch in batches[: config.warmup_batches]:
            provider.call_batch(batch)
            _synchronize(config.device)

        remaining = batches[config.warmup_batches :]
        if not remaining:
            remaining = batches
        if config.measure_samples is None:
            profile_batches = tuple(
                remaining[index % len(remaining)] for index in range(config.profile_batches)
            )
        else:
            selected: list[Any] = []
            selected_samples = 0
            for batch in remaining:
                selected.append(batch)
                selected_samples += _batch_size(batch)
                if selected_samples >= config.measure_samples:
                    break
            if selected_samples < config.measure_samples:
                raise RuntimeError(
                    f"Only {selected_samples} measurable samples remain after warmup; "
                    f"{config.measure_samples} are required."
                )
            profile_batches = tuple(selected)

        config.report.parent.mkdir(parents=True, exist_ok=True)
        csv_label = config.report.stem
        started = time.perf_counter()
        elapsed_by_batch: list[float] = []
        with gpu_monitor(config.report.parent, csv_label, config.telemetry_interval):
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
                profile_memory=True,
                with_stack=False,
            ) as profiler:
                for batch in profile_batches:
                    batch_started = time.perf_counter()
                    provider.call_batch(batch)
                    _synchronize(config.device)
                    elapsed_by_batch.append(time.perf_counter() - batch_started)
                    profiler.step()
        elapsed = time.perf_counter() - started

        trace_path = config.trace
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        profiler.export_chrome_trace(str(trace_path))
    finally:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()

    telemetry_path = config.report.parent / f"gpu-{csv_label}.csv"
    telemetry = summarize_gpu_csv(telemetry_path) if telemetry_path.is_file() else {"available": False}
    measured_samples = sum(_batch_size(batch) for batch in profile_batches)
    return {
        "schema": "common-voice-bicodec-provider-profile-v1",
        "config": {
            "batch_size": config.batch_size,
            "device": config.device,
            "language": config.language,
            "measure_samples": config.measure_samples,
            "non_blocking": config.non_blocking,
            "reader_pinned": config.reader_pinned,
            "profile_batches": config.profile_batches,
            "samples": len(samples),
            "source_root": None if config.source_root is None else str(config.source_root),
            "split": config.split,
            "telemetry_interval_seconds": config.telemetry_interval,
            "warmup_batches": config.warmup_batches,
        },
        "provider": "bicodec",
        "provider_load_seconds": load_seconds,
        "provider_call_seconds": {
            "mean": sum(elapsed_by_batch) / len(elapsed_by_batch),
            "min": min(elapsed_by_batch),
            "max": max(elapsed_by_batch),
            "total": sum(elapsed_by_batch),
        },
        "measured_samples": measured_samples,
        "profile_elapsed_seconds": elapsed,
        "samples_per_second": measured_samples / elapsed,
        "trace": str(trace_path),
        "telemetry": telemetry,
    }


class ProfileConfig:
    def __init__(
        self,
        *,
        report: Path,
        trace: Path,
        source_root: Path | None,
        language: str,
        split: str,
        device: str,
        samples: int,
        batch_size: int,
        warmup_batches: int,
        profile_batches: int,
        telemetry_interval: float,
        measure_samples: int | None = None,
        non_blocking: bool = False,
        reader_pinned: bool = False,
    ) -> None:
        self.report = report
        self.trace = trace
        self.source_root = source_root
        self.language = language
        self.split = split
        self.device = device
        self.samples = samples
        self.batch_size = batch_size
        self.warmup_batches = warmup_batches
        self.profile_batches = profile_batches
        self.telemetry_interval = telemetry_interval
        self.measure_samples = measure_samples
        self.non_blocking = non_blocking
        self.reader_pinned = reader_pinned


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--language", default=DEFAULT_LANGUAGE)
    parser.add_argument("--split", default="train")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=positive_int, default=256)
    parser.add_argument("--measure-samples", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int, default=24)
    parser.add_argument("--warmup-batches", type=positive_int, default=2)
    parser.add_argument("--profile-batches", type=positive_int, default=8)
    parser.add_argument("--telemetry-interval", type=float, default=1.0)
    parser.add_argument("--non-blocking", action="store_true")
    parser.add_argument(
        "--reader-pinned",
        action="store_true",
        help="Pin collated waveform buffers once at the reader boundary.",
    )
    return parser.parse_args(argv)


def _config(args: argparse.Namespace) -> ProfileConfig:
    if args.telemetry_interval < 0:
        raise ValueError("telemetry_interval must be non-negative.")
    return ProfileConfig(
        report=args.report,
        trace=args.trace,
        source_root=args.source_root,
        language=args.language,
        split=args.split,
        device=args.device,
        samples=args.samples,
        batch_size=args.batch_size,
        warmup_batches=args.warmup_batches,
        profile_batches=args.profile_batches,
        telemetry_interval=args.telemetry_interval,
        measure_samples=args.measure_samples,
        non_blocking=args.non_blocking,
        reader_pinned=args.reader_pinned,
    )


def _collate(samples: Sequence[Any], *, reader_pinned: bool = False) -> Any:
    ref = (Role.DEFAULT, Modality.AUDIO)
    views: set[Any] = set()
    meta: set[Any] = set()
    for sample in samples:
        item = sample[ref]
        views.update(item.views)
        meta.update(item.meta)
    schema = {ref: Modality.AUDIO.requirement(views, meta)}
    batch = collate_fn(schema)(samples)
    if reader_pinned:
        batch = _pin_waveform(batch)
    return batch


def _batch_size(batch: Any) -> int:
    ref = (Role.DEFAULT, Modality.AUDIO)
    waveform, _ = batch.sample[ref].views[AudioView.WAVEFORM]
    return int(waveform.size(0))


def _pin_waveform(batch: SchemaBatch) -> SchemaBatch:
    """Pin one collated waveform buffer before it enters the provider."""
    sample = dict(batch.sample)
    for ref, item in sample.items():
        if ref[1] is not Modality.AUDIO or AudioView.WAVEFORM not in item.views:
            continue
        waveform, sample_rate = item.views[AudioView.WAVEFORM]
        if isinstance(waveform, torch.Tensor) and waveform.device.type == "cpu":
            if not waveform.is_pinned():
                waveform = waveform.pin_memory()
            views = dict(item.views)
            views[AudioView.WAVEFORM] = (waveform, sample_rate)
            sample[ref] = type(item)(views=views, meta=item.meta)
    return SchemaBatch(sample=sample, masks=batch.masks)


def _synchronize(device: str) -> None:
    torch.cuda.synchronize(torch.device(device))


if __name__ == "__main__":
    raise SystemExit(main())
