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
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Protocol, cast

from anydataset.types import AudioItem, AudioView, Modality, Role

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets.common_voice import DEFAULT_LANGUAGE, CommonVoice

if TYPE_CHECKING:
    from anytrain.audio.codec import AudioPlanningEstimator


SCHEMA_VERSION = 1
ROW_ID_PREFIX = "common-voice-cost-rows-v1"
SUPPORTED_TOKENIZERS = ("bicodec", "glm4")


class _AudioMetadata(Protocol):
    sample_rate: int
    num_frames: int


class _Torchaudio(Protocol):
    def info(self, uri: str) -> _AudioMetadata: ...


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
            raise ValueError(
                "cost sidecar sample_count must match the number of costs."
            )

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
        if value["schema_version"] != SCHEMA_VERSION:
            raise ValueError(
                "unsupported cost sidecar schema_version: "
                f"{value['schema_version']!r}."
            )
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
    try:
        import torchaudio
    except ImportError as exc:
        raise ImportError("Audio-tokenizer cost generation requires torchaudio.") from exc
    audio = cast(_Torchaudio, torchaudio)

    paths, rows_id = _ordered_audio_paths(dataset)
    costs: list[int] = []
    total = len(paths)
    for index, path in enumerate(paths):
        info = audio.info(str(path))
        source_rate = _positive_int(int(info.sample_rate), "audio sample_rate")
        source_frames = _positive_int(int(info.num_frames), "audio frame count")
        costs.append(estimator.estimate(source_frames, source_rate))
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
            f"legacy cost count {len(values)} does not match source sample count "
            f"{len(paths)}."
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
) -> tuple[int, ...]:
    """Load and validate one sidecar for a Common Voice tokenizer producer."""

    sidecar = read_costs(path)
    dataset = source.load()
    try:
        source_id = _source_id(source, dataset, tokenizer=tokenizer)
        return validate_costs(
            sidecar,
            dataset,
            tokenizer=tokenizer,
            source_id=source_id,
        )
    finally:
        _close(dataset)


def read_costs(path: str | Path) -> CostSidecar:
    with Path(path).expanduser().open(encoding="utf-8") as handle:
        return CostSidecar.from_dict(json.load(handle))


def write_costs(sidecar: CostSidecar, output: str | Path) -> Path:
    """Atomically publish one validated cost sidecar."""

    if not isinstance(sidecar, CostSidecar):
        raise TypeError("sidecar must be a CostSidecar.")
    target = Path(output).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        sidecar.to_dict(),
        allow_nan=False,
        ensure_ascii=True,
        indent=2,
        sort_keys=True,
    ) + "\n"
    with TemporaryDirectory(prefix=f".{target.name}.", dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        staged.write_text(payload, encoding="utf-8")
        os.replace(staged, target)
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


def _source_id(source: CommonVoice, dataset: Any, *, tokenizer: str) -> str:
    binding = source._tokenization_binding(tokenizer)
    factory = binding.input_id_factory
    if factory is None:
        raise RuntimeError("Common Voice tokenization binding has no input_id_factory.")
    value = factory(dataset)
    return _string(value, "Common Voice source identity")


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
            f"AnyTrain planning backend identity drift: expected {expected!r}, "
            f"got {observed!r}."
        )
    return estimator


def _tokenizer(value: object) -> str:
    name = _string(value, "tokenizer")
    if name not in SUPPORTED_TOKENIZERS:
        available = ", ".join(SUPPORTED_TOKENIZERS)
        raise ValueError(
            f"planning costs require one of these tokenizers: {available}."
        )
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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--language", default=DEFAULT_LANGUAGE)
    parser.add_argument("--split", default="train")
    parser.add_argument("--tokenizer", choices=SUPPORTED_TOKENIZERS, default="bicodec")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-costs", type=Path)
    parser.add_argument("--progress-every", type=int, default=10_000)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    source = CommonVoice(
        root=args.root,
        language=args.language,
        split=args.split,
    )
    dataset = source.load()
    try:
        source_id = _source_id(source, dataset, tokenizer=args.tokenizer)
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
    output = write_costs(sidecar, args.output)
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
