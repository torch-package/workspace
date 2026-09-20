"""Profile the two independent UniST reconstruction stages separately.

The waveform profile measures the exact paired BiCodec detokenizer path.  The
GLM4 profile reads the independently materialized waveform resource and
measures only the GLM4 padded-batch provider.  The two profiles therefore run
under their compatible, independent runtimes.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

import torch
from anydataset.dataset.collate import SchemaBatch, collate_fn
from anydataset.types import (
    AudioItem,
    AudioReq,
    AudioView,
    Modality,
    Role,
    Sample,
    Schema,
)

from scripts._argparse import positive_int
from scripts._audio_tokenizers import audio_tokenizer_factory
from scripts._io import write_json
from scripts._telemetry import gpu_monitor, summarize_gpu_csv
from zhuyin.datasets.unist import DEFAULT_DATASET_REVISION, UniST
from zhuyin.datasets.unist_reconstruction import (
    UniSTBicodecWaveformProvider,
    UniSTDecodedWaveform,
)

_ROLES = (Role.SOURCE, Role.TARGET)


@dataclass(frozen=True)
class ProfileConfig:
    stage: str
    report: Path
    trace: Path | None
    split: str
    revision: str
    device: str
    samples: int
    batch_sizes: tuple[int, ...]
    warmup_batches: int
    measure_batches: int
    telemetry_interval: float
    waveform_root: Path | None
    waveform_timeout: float


class _Measurement(TypedDict):
    batch_size: int
    measured_batches: int
    measured_samples: int
    mean_batch_seconds: float
    samples_per_second: float
    min_batch_seconds: float
    max_batch_seconds: float
    torch_peak_allocated_mib: float
    torch_peak_reserved_mib: float


def main(argv: Sequence[str] | None = None) -> int:
    config = _config(_parse_args(argv))
    report = run(config)
    write_json(config.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def run(config: ProfileConfig) -> dict[str, object]:
    if not torch.cuda.is_available() or not config.device.startswith("cuda"):
        raise RuntimeError("UniST reconstruction profiling requires a CUDA device.")
    source = UniST(split=config.split, revision=config.revision)
    waveform_resource = None
    if config.stage == "waveform":
        dataset = source.load()
    else:
        waveform_resource = UniSTDecodedWaveform(source, root=config.waveform_root)
        dataset = waveform_resource.open_live(
            timeout=config.waveform_timeout,
            poll_interval=0.5,
        )
    try:
        samples = _read_profile_samples(
            dataset,
            config.samples,
            timeout=config.waveform_timeout if waveform_resource is not None else 0,
        )
        if not samples:
            raise RuntimeError("UniST profile found no samples.")
        config.report.parent.mkdir(parents=True, exist_ok=True)
        with gpu_monitor(
            config.report.parent,
            config.report.stem,
            config.telemetry_interval,
        ):
            if config.stage == "waveform":
                result = _profile_waveform(samples, config)
            else:
                result = _profile_glm4(samples, config)
    finally:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()
    telemetry_path = config.report.parent / f"gpu-{config.report.stem}.csv"
    result["telemetry"] = (
        summarize_gpu_csv(telemetry_path) if telemetry_path.is_file() else {"available": False}
    )
    result["config"] = {
        "stage": config.stage,
        "split": config.split,
        "revision": config.revision,
        "device": config.device,
        "samples": len(samples),
        "batch_sizes": list(config.batch_sizes),
        "warmup_batches": config.warmup_batches,
        "measure_batches": config.measure_batches,
        "telemetry_interval_seconds": config.telemetry_interval,
    }
    if waveform_resource is not None:
        result["waveform_input"] = {
            "root": str(waveform_resource.output_dir),
            "live": True,
            "timeout_seconds": config.waveform_timeout,
        }
    return result


def _read_profile_samples(
    dataset: Any,
    limit: int,
    *,
    timeout: float,
) -> tuple[Sample, ...]:
    deadline = time.monotonic() + timeout
    while True:
        available = min(len(dataset), limit)
        if available:
            return tuple(dataset[index] for index in range(available))
        if timeout <= 0 or time.monotonic() >= deadline:
            raise RuntimeError(
                "GLM4 profile found no committed waveform samples. "
                "Start the independent waveform materializer first or increase "
                "--waveform-timeout."
            )
        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))


def _profile_waveform(samples: Sequence[Sample], config: ProfileConfig) -> dict[str, object]:
    started = time.perf_counter()
    provider = UniSTBicodecWaveformProvider(config.device)
    _synchronize(config.device)
    load_seconds = time.perf_counter() - started
    measurements = _sweep(
        samples,
        config,
        make_batch=lambda values: tuple(values),
        call=lambda batch: provider.call_batch(cast(Sequence[Sample], batch)),
    )
    return {
        "schema": "unist-reconstruction-waveform-profile-v1",
        "stage": "waveform",
        "provider": "bicodec-detokenizer",
        "provider_load_seconds": load_seconds,
        "measured_samples": sum(item["measured_samples"] for item in measurements),
        "measurements": measurements,
    }


def _profile_glm4(samples: Sequence[Sample], config: ProfileConfig) -> dict[str, object]:
    load_started = time.perf_counter()
    provider = audio_tokenizer_factory("glm4")(config.device)
    _synchronize(config.device)
    load_seconds = time.perf_counter() - load_started
    schema = _waveform_schema()
    batches = tuple(
        tuple(
            collate_fn(schema)(samples[offset : offset + size])
            for offset in range(0, len(samples), size)
        )
        for size in config.batch_sizes
    )
    measurements = _sweep_batches(
        batches,
        config,
        call=lambda batch: provider.call_batch(cast(SchemaBatch, batch)),
    )
    return {
        "schema": "unist-reconstruction-glm4-profile-v1",
        "stage": "glm4",
        "provider": "glm4-independent-waveform-input",
        "provider_load_seconds": load_seconds,
        "measured_samples": sum(item["measured_samples"] for item in measurements),
        "measurements": measurements,
    }


def _sweep(
    samples: Sequence[Sample],
    config: ProfileConfig,
    *,
    make_batch: Callable[[Sequence[Sample]], Any],
    call: Callable[[Any], Any],
) -> list[_Measurement]:
    return _sweep_batches(
        tuple(
            tuple(
                make_batch(samples[offset : offset + size])
                for offset in range(0, len(samples), size)
            )
            for size in config.batch_sizes
        ),
        config,
        call=call,
    )


def _sweep_batches(
    batches_by_size: Sequence[Sequence[Any]],
    config: ProfileConfig,
    *,
    call: Callable[[Any], Any],
) -> list[_Measurement]:
    measurements: list[_Measurement] = []
    traced = False
    for size, batches in zip(config.batch_sizes, batches_by_size, strict=True):
        if not batches:
            continue
        for batch in batches[: config.warmup_batches]:
            call(batch)
            _synchronize(config.device)
        selected = tuple(batches[index % len(batches)] for index in range(config.measure_batches))
        torch.cuda.reset_peak_memory_stats(torch.device(config.device))
        elapsed: list[float] = []
        measured_samples = 0
        for index, batch in enumerate(selected):
            if config.trace is not None and not traced and index == 0:
                _trace_call(call, batch, config)
                traced = True
            started = time.perf_counter()
            call(batch)
            _synchronize(config.device)
            elapsed.append(time.perf_counter() - started)
            measured_samples += _batch_samples(batch)
        total = sum(elapsed)
        measurements.append(
            {
                "batch_size": size,
                "measured_batches": len(selected),
                "measured_samples": measured_samples,
                "mean_batch_seconds": total / len(elapsed),
                "samples_per_second": measured_samples / total,
                "min_batch_seconds": min(elapsed),
                "max_batch_seconds": max(elapsed),
                "torch_peak_allocated_mib": torch.cuda.max_memory_allocated(
                    torch.device(config.device)
                )
                / (1024 * 1024),
                "torch_peak_reserved_mib": torch.cuda.max_memory_reserved(
                    torch.device(config.device)
                )
                / (1024 * 1024),
            }
        )
    return measurements


def _trace_call(call: Callable[[Any], Any], batch: Any, config: ProfileConfig) -> None:
    trace = config.trace
    if trace is None:
        return
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as profiler:
        call(batch)
        _synchronize(config.device)
        profiler.step()
    trace.parent.mkdir(parents=True, exist_ok=True)
    profiler.export_chrome_trace(str(trace))


def _waveform_schema() -> Schema:
    return {
        (role, Modality.AUDIO): AudioReq(
            views=frozenset({AudioView.WAVEFORM}),
            meta=frozenset(),
        )
        for role in _ROLES
    }


def _batch_samples(batch: Any) -> int:
    if isinstance(batch, SchemaBatch):
        item = cast(AudioItem, batch.sample[Role.SOURCE, Modality.AUDIO])
        waveform = cast(tuple[torch.Tensor, int], item.views[AudioView.WAVEFORM])[0]
        return int(waveform.shape[0])
    return len(batch)


def _synchronize(device: str) -> None:
    torch.cuda.synchronize(torch.device(device))


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("waveform", "glm4"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--revision", default=DEFAULT_DATASET_REVISION)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=positive_int, default=256)
    parser.add_argument("--batch-sizes", type=_batch_sizes, default=(1, 2, 4, 8))
    parser.add_argument("--warmup-batches", type=positive_int, default=2)
    parser.add_argument("--measure-batches", type=positive_int, default=8)
    parser.add_argument("--telemetry-interval", type=float, default=1.0)
    parser.add_argument("--waveform-root", type=Path)
    parser.add_argument("--waveform-timeout", type=float, default=1_800.0)
    return parser.parse_args(argv)


def _config(args: argparse.Namespace) -> ProfileConfig:
    if args.telemetry_interval < 0:
        raise ValueError("telemetry_interval must not be negative.")
    if args.waveform_timeout < 0:
        raise ValueError("waveform_timeout must not be negative.")
    return ProfileConfig(
        stage=args.stage,
        report=args.report,
        trace=args.trace,
        split=args.split,
        revision=args.revision,
        device=args.device,
        samples=args.samples,
        batch_sizes=args.batch_sizes,
        warmup_batches=args.warmup_batches,
        measure_batches=args.measure_batches,
        telemetry_interval=args.telemetry_interval,
        waveform_root=args.waveform_root,
        waveform_timeout=args.waveform_timeout,
    )


def _batch_sizes(value: str) -> tuple[int, ...]:
    result = tuple(positive_int(item.strip()) for item in value.split(","))
    if not result:
        raise argparse.ArgumentTypeError("batch sizes must not be empty")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
