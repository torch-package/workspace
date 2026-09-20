"""Build versioned Common Voice audio-tokenizer planning-cost sidecars.

The workflow reads canonical ``AudioView.FILE`` paths and delegates unit-count
estimation to AnyTrain's pinned, model-free backend estimator. The artifact is
only a batching plan: it is bound to one logical source, ordered row universe,
and estimator identity, and is never evidence that token materialization is
correct.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from anydataset.types import AudioItem, AudioView, Modality, Role

from scripts._argparse import positive_int
from scripts._audio_tokenizers import audio_tokenizer_binding
from scripts._io import write_json
from zhuyin.datasets.common_voice import DEFAULT_LANGUAGE, CommonVoice

if TYPE_CHECKING:
    from anytrain.audio.codec import AudioPlanningEstimator


SCHEMA_VERSION = 1
ROW_ID_PREFIX = "common-voice-cost-rows-v1"
SUPPORTED_TOKENIZERS = ("bicodec", "glm4")


@dataclass(frozen=True)
class _AudioHeader:
    sample_rate: int
    num_frames: int


@dataclass(frozen=True)
class CostSidecar:
    """Persistent batching costs bound to one ordered Common Voice source."""

    tokenizer: str
    source_id: str
    rows_id: str
    sample_count: int
    estimator_id: str
    costs: tuple[int, ...]

    def __post_init__(self) -> None:
        _tokenizer(self.tokenizer)
        _non_empty_string(self.source_id, "source_id")
        _non_empty_string(self.rows_id, "rows_id")
        _non_empty_string(self.estimator_id, "estimator_id")
        _positive_int(self.sample_count, "sample_count")
        _costs(self.costs)
        if len(self.costs) != self.sample_count:
            raise ValueError("cost sidecar sample_count must match the number of costs.")

    def get(self, index: int, *, timeout: float | None = None) -> int:
        """Read an already published cost without evaluating or loading samples."""
        if type(index) is not int or not 0 <= index < self.sample_count:
            raise IndexError(f"cost index outside published sidecar: {index!r}")
        return self.costs[index]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "tokenizer": self.tokenizer,
            "source_id": self.source_id,
            "rows_id": self.rows_id,
            "sample_count": self.sample_count,
            "estimator_id": self.estimator_id,
            "costs": list(self.costs),
        }

    @classmethod
    def from_dict(cls, value: object) -> CostSidecar:
        if not isinstance(value, Mapping):
            raise TypeError("cost sidecar must be a JSON object.")
        expected = {
            "schema_version",
            "tokenizer",
            "source_id",
            "rows_id",
            "sample_count",
            "estimator_id",
            "costs",
        }
        if set(value) != expected:
            missing = sorted(expected - set(value))
            extra = sorted(set(value) - expected)
            raise ValueError(
                f"cost sidecar fields do not match schema: missing={missing}, extra={extra}."
            )
        schema_version = value["schema_version"]
        if isinstance(schema_version, bool) or not isinstance(schema_version, int):
            raise TypeError("cost sidecar schema_version must be an integer.")
        if schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported cost sidecar schema_version: {schema_version!r}.")
        costs = value["costs"]
        if not isinstance(costs, list):
            raise TypeError("cost sidecar costs must be a JSON array.")
        return cls(
            tokenizer=_string(value["tokenizer"], "tokenizer"),
            source_id=_string(value["source_id"], "source_id"),
            rows_id=_string(value["rows_id"], "rows_id"),
            sample_count=_integer(value["sample_count"], "sample_count"),
            estimator_id=_string(value["estimator_id"], "estimator_id"),
            costs=tuple(_integer(cost, f"costs[{index}]") for index, cost in enumerate(costs)),
        )


def build_costs(
    dataset: Any,
    *,
    tokenizer: str,
    source_id: str,
    progress_every: int = 10_000,
) -> CostSidecar:
    """Scan public file views and build one validated planning sidecar."""

    estimator = _estimator(tokenizer)
    _non_empty_string(source_id, "source_id")
    _positive_int(progress_every, "progress_every")

    paths, rows_id = _ordered_audio_paths(dataset)
    costs: list[int] = []
    total = len(paths)
    for index, path in enumerate(paths):
        header = _audio_header(path)
        costs.append(estimator.estimate(header.num_frames, header.sample_rate))
        if progress_every and (index + 1) % progress_every == 0:
            print(f"scanned {index + 1} / {total}", flush=True)
    return CostSidecar(
        tokenizer=tokenizer,
        source_id=source_id,
        rows_id=rows_id,
        sample_count=total,
        estimator_id=estimator.identity,
        costs=tuple(costs),
    )


def migrate_legacy_costs(
    dataset: Any,
    costs: Sequence[int],
    *,
    tokenizer: str,
    source_id: str,
) -> CostSidecar:
    """Explicitly bind one legacy integer array to the current source contract."""

    values = tuple(costs)
    _costs(values)
    paths, rows_id = _ordered_audio_paths(dataset)
    if len(values) != len(paths):
        raise ValueError(
            f"legacy cost count {len(values)} does not match source sample count {len(paths)}."
        )
    estimator = _estimator(tokenizer)
    return CostSidecar(
        tokenizer=tokenizer,
        source_id=source_id,
        rows_id=rows_id,
        sample_count=len(paths),
        estimator_id=estimator.identity,
        costs=values,
    )


def validate_costs(
    sidecar: CostSidecar,
    dataset: Any,
    *,
    tokenizer: str,
    source_id: str,
) -> tuple[int, ...]:
    """Validate a sidecar against the exact producer source before batching."""

    if sidecar.tokenizer != tokenizer:
        raise ValueError(
            f"cost sidecar tokenizer {sidecar.tokenizer!r} does not match {tokenizer!r}."
        )
    if sidecar.source_id != source_id:
        raise ValueError("cost sidecar source_id does not match the Common Voice source.")
    estimator = _estimator(tokenizer)
    if sidecar.estimator_id != estimator.identity:
        raise ValueError("cost sidecar estimator_id does not match AnyTrain.")
    paths, rows_id = _ordered_audio_paths(dataset)
    if sidecar.sample_count != len(paths):
        raise ValueError("cost sidecar sample_count does not match the source.")
    if sidecar.rows_id != rows_id:
        raise ValueError("cost sidecar ordered row identity does not match the source.")
    return sidecar.costs


def load_costs(
    path: str | Path,
    *,
    source: CommonVoice,
    tokenizer: str,
) -> CostSidecar:
    """Validate one sidecar against a caller-frozen Common Voice source."""

    sidecar = read_costs(path)
    dataset = source.load()
    try:
        source_id = _source_id(source, tokenizer=tokenizer)
        validate_costs(
            sidecar,
            dataset,
            tokenizer=tokenizer,
            source_id=source_id,
        )
        return sidecar
    finally:
        _close(dataset)


def default_path(source: CommonVoice, *, tokenizer: str) -> Path:
    from anydataset.cache import anydataset_cost_home
    digest = hashlib.sha256(_source_id(source, tokenizer=tokenizer).encode()).hexdigest()
    return anydataset_cost_home() / "workspace-common-voice" / f"{digest}.json"


def read_costs(path: str | Path) -> CostSidecar:
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        return CostSidecar.from_dict(json.load(handle))


def write_costs(sidecar: CostSidecar, output: str | Path) -> Path:
    """Atomically publish one validated cost sidecar."""

    if not isinstance(sidecar, CostSidecar):
        raise TypeError("sidecar must be a CostSidecar.")
    target = Path(output).expanduser()
    write_json(target, sidecar.to_dict())
    return target


def _ordered_audio_paths(dataset: Any) -> tuple[tuple[Path, ...], str]:
    spec = getattr(dataset, "spec", None)
    root_value = getattr(spec, "path", None)
    if not isinstance(root_value, str) or not root_value:
        raise TypeError("Common Voice cost source must expose a concrete spec.path.")
    root = Path(root_value).expanduser()
    digest = hashlib.sha256()
    paths: list[Path] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        audio = sample.get((Role.DEFAULT, Modality.AUDIO))
        if not isinstance(audio, AudioItem):
            raise TypeError(f"Common Voice sample {index} is missing default audio.")
        value = audio.views.get(AudioView.FILE)
        if not isinstance(value, (str, Path)):
            raise TypeError(
                f"Common Voice sample {index} AudioView.FILE must be a filesystem path."
            )
        path = Path(value).expanduser()
        try:
            relative = path.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Common Voice sample {index} file is outside spec.path: {path}."
            ) from exc
        encoded = json.dumps(
            relative.as_posix(),
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        paths.append(path)
    if not paths:
        raise ValueError("Common Voice cost source must not be empty.")
    return tuple(paths), f"{ROW_ID_PREFIX}:{digest.hexdigest()}"


def _audio_header(path: Path) -> _AudioHeader:
    """Read sample rate and frame count from one audio container header.

    TorchAudio removed ``info`` in the current runtime.  PyAV is a direct
    workspace dependency and exposes the same stream-level timing fields
    without decoding the waveform.  Header durations can be fractional; a
    ceiling keeps the planner conservative when a container rounds its
    duration metadata.
    """

    try:
        import av
    except ImportError as exc:
        raise ImportError("Audio-tokenizer cost generation requires PyAV (av>=14).") from exc

    with av.open(str(path), mode="r") as container:
        streams = tuple(container.streams.audio)
        if not streams:
            raise ValueError(f"audio file has no audio stream: {path}")
        stream = streams[0]
        sample_rate_value = getattr(stream, "sample_rate", None)
        if sample_rate_value is None:
            sample_rate_value = getattr(stream, "rate", None)
        if (
            isinstance(sample_rate_value, bool)
            or not isinstance(sample_rate_value, int)
            or sample_rate_value <= 0
        ):
            raise ValueError(f"audio stream has no positive integer sample rate metadata: {path}")
        source_rate = sample_rate_value

        frame_count = getattr(stream, "frames", None)
        if isinstance(frame_count, int) and not isinstance(frame_count, bool) and frame_count > 0:
            return _AudioHeader(sample_rate=source_rate, num_frames=frame_count)

        duration_ticks = getattr(stream, "duration", None)
        time_base = getattr(stream, "time_base", None)
        if (
            isinstance(duration_ticks, bool)
            or not isinstance(duration_ticks, int)
            or duration_ticks <= 0
            or time_base is None
        ):
            raise ValueError(f"audio stream has no finite duration metadata: {path}")
        try:
            duration = duration_ticks * Fraction(str(time_base))
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"audio stream duration metadata is invalid: {path}") from exc
        if duration <= 0:
            raise ValueError(f"audio stream duration must be positive: {path}")
        source_frames = _positive_int(
            _ceil_fraction(duration * source_rate),
            "audio frame count",
        )
    return _AudioHeader(sample_rate=source_rate, num_frames=source_frames)


def _source_id(source: CommonVoice, *, tokenizer: str) -> str:
    return _string(
        source.tokenize(tokenizer).input_id,
        "Common Voice source identity",
    )


def _estimator(tokenizer: str) -> AudioPlanningEstimator:
    _tokenizer(tokenizer)
    binding = audio_tokenizer_binding(tokenizer)
    try:
        from anytrain.audio.codec import audio_planning_estimator
    except ImportError as exc:
        raise ImportError("Audio-tokenizer costs require AnyTrain planning contracts.") from exc
    estimator = audio_planning_estimator(tokenizer)
    identity = estimator.backend_identity
    expected = (binding.preset, binding.artifact, binding.revision)
    observed = (identity.preset, identity.artifact, identity.revision)
    if observed != expected:
        raise RuntimeError(
            f"AnyTrain planning backend identity drift: expected {expected!r}, got {observed!r}."
        )
    return estimator


def _tokenizer(value: object) -> str:
    name = _string(value, "tokenizer")
    if name not in SUPPORTED_TOKENIZERS:
        available = ", ".join(SUPPORTED_TOKENIZERS)
        raise ValueError(f"planning costs require one of these tokenizers: {available}.")
    return name


def _costs(values: object) -> tuple[int, ...]:
    if not isinstance(values, tuple) or not values:
        raise ValueError("costs must be a non-empty tuple of positive integers.")
    for index, value in enumerate(values):
        _positive_int(value, f"costs[{index}]")
    return values


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    _non_empty_string(value, name)
    return value


def _non_empty_string(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value:
        raise ValueError(f"{name} must not be empty.")


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    return value


def _positive_int(value: object, name: str) -> int:
    output = _integer(value, name)
    if output <= 0:
        raise ValueError(f"{name} must be positive.")
    return output


def _ceil_fraction(value: Fraction) -> int:
    if value <= 0:
        raise ValueError("fraction must be positive.")
    return (value.numerator + value.denominator - 1) // value.denominator


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--language", default=DEFAULT_LANGUAGE)
    parser.add_argument("--split", default="train")
    parser.add_argument("--tokenizer", choices=SUPPORTED_TOKENIZERS, default="bicodec")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--legacy-costs", type=Path)
    parser.add_argument("--progress-every", type=positive_int, default=10_000)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    source = CommonVoice(
        root=args.root,
        language=args.language,
        split=args.split,
    ).freeze()
    dataset = source.load()
    try:
        source_id = _source_id(source, tokenizer=args.tokenizer)
        if args.legacy_costs is None:
            sidecar = build_costs(
                dataset,
                tokenizer=args.tokenizer,
                source_id=source_id,
                progress_every=args.progress_every,
            )
        else:
            with args.legacy_costs.open(encoding="utf-8") as handle:
                legacy = json.load(handle)
            if not isinstance(legacy, list):
                raise TypeError("legacy costs must be a JSON integer array.")
            sidecar = migrate_legacy_costs(
                dataset,
                tuple(legacy),
                tokenizer=args.tokenizer,
                source_id=source_id,
            )
    finally:
        _close(dataset)
    output = write_costs(sidecar, args.output or default_path(source, tokenizer=args.tokenizer))
    print(
        json.dumps(
            {
                "output": str(output),
                "samples": sidecar.sample_count,
                "tokenizer": sidecar.tokenizer,
                "estimator_id": sidecar.estimator_id,
            },
            sort_keys=True,
        )
    )
    return 0


def _close(dataset: Any) -> None:
    close = getattr(dataset, "close", None)
    if callable(close):
        close()
        return
    inner = getattr(dataset, "dataset", None)
    close = getattr(inner, "close", None)
    if callable(close):
        close()


if __name__ == "__main__":
    raise SystemExit(main())
