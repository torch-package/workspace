"""Build a persistent Common Voice BiCodec batching-cost estimate sidecar.

The command reads audio headers once and writes one conservative semantic-token
planning estimate per source row. Container metadata can differ slightly from
the decoded waveform length, so this sidecar is not an exact effective-token
counter. Producer runs can pass the JSON array through
``tokenizer_view --costs-file`` without decoding waveforms or rescanning files.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from zhuyin.datasets.common_voice import CommonVoice

_CONV_KERNEL = (10, 3, 3, 3, 3, 2, 2)
_CONV_STRIDE = (5, 2, 2, 2, 2, 2, 2)
_ROOT_FIELD = "__anydataset_root__"


def build_costs(
    dataset: Any,
    *,
    sample_rate: int = 16_000,
    progress_every: int = 10_000,
) -> tuple[int, ...]:
    """Return header-derived semantic-token planning estimates."""

    _positive_int(sample_rate, "sample_rate")
    _positive_int(progress_every, "progress_every")
    try:
        import torchaudio
    except ImportError as exc:
        raise ImportError("BiCodec cost generation requires torchaudio.") from exc
    torchaudio_module: Any = torchaudio

    costs: list[int] = []
    for index in range(len(dataset)):
        row = dataset.cost_row(index)
        path = _audio_path(row)
        info = torchaudio_module.info(str(path))
        source_rate = int(info.sample_rate)
        frames = int(info.num_frames)
        if source_rate <= 0 or frames <= 0:
            raise ValueError(f"Audio header has invalid rate or frame count: {path}")
        samples = math.ceil(frames * sample_rate / source_rate)
        cost = _semantic_length(samples)
        if cost <= 0:
            raise ValueError(f"Audio is shorter than the BiCodec receptive field: {path}")
        costs.append(cost)
        if progress_every and (index + 1) % progress_every == 0:
            print(f"scanned {index + 1} / {len(dataset)}", flush=True)
    return tuple(costs)


def write_costs(costs: Sequence[int], output: str | Path) -> Path:
    """Write a validated JSON cost array atomically."""

    values = tuple(costs)
    if not values or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError("costs must contain positive integers.")
    target = Path(output).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(json.dumps(list(values), separators=(",", ":")), encoding="utf-8")
    temporary.replace(target)
    return target


def _audio_path(row: object) -> Path:
    if not isinstance(row, Mapping):
        raise TypeError("Common Voice cost rows must be mappings.")
    root = row.get(_ROOT_FIELD)
    relative = row.get("path")
    if not isinstance(root, str) or not root or not isinstance(relative, str) or not relative:
        raise ValueError("Common Voice cost rows must contain an audio root and path.")
    return Path(root) / "clips" / relative


def _semantic_length(samples: int) -> int:
    values = samples
    for kernel, stride in zip(_CONV_KERNEL, _CONV_STRIDE, strict=True):
        values = (values - kernel) // stride + 1
    return values


def _positive_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress-every", type=int, default=10_000)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    dataset = CommonVoice(
        root=args.root,
        split=args.split,
    ).load()
    try:
        costs = build_costs(
            dataset,
            sample_rate=args.sample_rate,
            progress_every=args.progress_every,
        )
    finally:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()
    output = write_costs(costs, args.output)
    print(json.dumps({"output": str(output), "samples": len(costs)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
