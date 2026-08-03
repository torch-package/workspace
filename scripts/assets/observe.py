"""Observe every public workspace asset through its real loading entrance.

The observer keeps a deliberate registry of logical assets instead of
reflecting over public functions.  Path and environment helpers contribute
metadata, while dataset and tokenizer entrances are opened independently so
one unavailable asset does not hide the state of the others.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence, Set, Sized
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from typing import NamedTuple, Protocol, cast

_LEVELS = ("resolve", "open", "sample")
_MAX_SUMMARY_ITEMS = 12
_STABLE_QUANTIZERS = (
    "1x46656_400bps",
    "2x15625_700bps",
    "4x729_1000bps",
)

Resolver = Callable[[str], dict[str, object]]
Loader = Callable[[str], object]
Inspector = Callable[[object], dict[str, object]]
Sampler = Callable[[object, int], object]


class AssetProbe(NamedTuple):
    """One logical asset and the operations needed to observe it."""

    name: str
    entry: str
    resolve: Resolver
    load: Loader
    inspect: Inspector
    sample: Sampler | None


class _MapAsset(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> object: ...


class _DatasetSpec(Protocol):
    source: object
    path: str
    split: str | None
    version: str | None
    load_options: Mapping[str, object]


class _SpecAsset(_MapAsset, Protocol):
    spec: _DatasetSpec


class _GridSelection(Protocol):
    def load(self, *, view: object | None = None) -> object: ...


class _SpeakerGridAsset(Protocol):
    shape: Sequence[int]
    source_indices: Sequence[int]
    speaker_ids: Sequence[str]
    text_roles: Sequence[object]
    cells: Sized

    def __len__(self) -> int: ...

    def select(
        self,
        *,
        source: int,
        text: object,
        speaker: str,
    ) -> _GridSelection: ...


class _CodecBPEAsset(Protocol):
    vocab_size: int
    codebook_sizes: Sequence[int]


def asset_probes() -> tuple[AssetProbe, ...]:
    """Return the complete, stable logical asset registry."""

    probes = [
        AssetProbe(
            "common_voice",
            "zhuyin.datasets.common_voice.common_voice",
            _resolve_common_voice,
            _load_common_voice,
            _inspect_common_voice,
            _sample_dataset,
        ),
        AssetProbe(
            "prepared_aut",
            "zhuyin.datasets.aut.prepared_aut",
            _resolve_prepared_aut,
            _load_prepared_aut,
            _inspect_dataset,
            _sample_dataset,
        ),
        _moss_probe("waveform"),
        _moss_probe("text"),
        _moss_probe("longcat"),
        _moss_probe("dac"),
    ]
    probes.extend(_moss_probe("stable", quantizer=value) for value in _STABLE_QUANTIZERS)
    probes.append(_moss_probe("unicodec"))
    probes.extend(
        (
            _qwen_probe(None),
            _qwen_probe("bicodec"),
            _qwen_probe("longcat"),
            AssetProbe(
                "codec_bpe.longcat",
                "zhuyin.tokenizers.codec_bpe.codec_bpe",
                _resolve_codec_bpe,
                _load_codec_bpe,
                _inspect_codec_bpe,
                None,
            ),
        )
    )
    return tuple(probes)


def observe(
    *,
    names: Sequence[str] | None = None,
    level: str = "open",
    split: str = "train",
    sample_index: int = 0,
    progress: bool = False,
) -> dict[str, object]:
    """Observe selected assets and return one JSON-compatible report.

    ``resolve`` only resolves the configured physical path. ``open`` also
    invokes the real loader and reads structural metadata. ``sample`` reads one
    bounded sample in addition to the open checks.
    """

    if level not in _LEVELS:
        expected = ", ".join(_LEVELS)
        raise ValueError(f"level must be one of: {expected}.")
    if isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0:
        raise ValueError("sample_index must be a non-negative integer.")
    if not isinstance(split, str) or not split:
        raise ValueError("split must be a non-empty string.")

    probes = _selected_probes(asset_probes(), names)
    assets: list[dict[str, object]] = []
    for position, probe in enumerate(probes, start=1):
        if progress:
            print(
                f"[{position}/{len(probes)}] observing {probe.name}",
                file=sys.stderr,
                flush=True,
            )
        assets.append(
            _observe_asset(
                probe,
                level=level,
                split=split,
                sample_index=sample_index,
            )
        )

    statuses = ("ready", "empty", "missing", "unsupported", "error")
    summary = {status: sum(asset["status"] == status for asset in assets) for status in statuses}
    summary["total"] = len(assets)
    return {
        "schema_version": 1,
        "level": level,
        "split": split,
        "environment": _environment(),
        "summary": summary,
        "assets": assets,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Run the asset observer CLI."""

    args = parse_args(argv)
    report = observe(
        names=args.only,
        level=args.level,
        split=args.split,
        sample_index=args.sample_index,
        progress=not args.quiet,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    summary = report["summary"]
    if (
        args.strict
        and isinstance(summary, Mapping)
        and summary.get("ready") != summary.get("total")
    ):
        raise SystemExit(1)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse asset observer arguments."""

    names = tuple(probe.name for probe in asset_probes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=_LEVELS, default="open")
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample-index", type=_non_negative_int, default=0)
    parser.add_argument(
        "--only",
        action="append",
        choices=names,
        help="observe only this asset; repeat to select more than one",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit with status 1 after printing the report if any asset is not ready",
    )
    parser.add_argument("--quiet", action="store_true", help="do not print progress to stderr")
    return parser.parse_args(argv)


def _selected_probes(
    probes: tuple[AssetProbe, ...],
    names: Sequence[str] | None,
) -> tuple[AssetProbe, ...]:
    if names is None:
        return probes
    requested = set(names)
    available = {probe.name for probe in probes}
    unknown = requested - available
    if unknown:
        expected = ", ".join(sorted(available))
        actual = ", ".join(sorted(unknown))
        raise ValueError(f"unknown assets: {actual}; expected one or more of: {expected}.")
    return tuple(probe for probe in probes if probe.name in requested)


def _observe_asset(
    probe: AssetProbe,
    *,
    level: str,
    split: str,
    sample_index: int,
) -> dict[str, object]:
    started = time.perf_counter()
    result: dict[str, object] = {
        "name": probe.name,
        "entry": probe.entry,
        "status": "ready",
        "phase": "resolve",
    }
    phase = "resolve"
    caught: list[warnings.WarningMessage]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result.update(probe.resolve(split))
            if level == "resolve":
                _classify_resolved_path(result)
            else:
                phase = "open"
                result["phase"] = phase
                asset = probe.load(split)
                result["runtime_type"] = _type_name(asset)
                result.update(probe.inspect(asset))
                if result.get("empty") is True:
                    result["status"] = "empty"
                if level == "sample":
                    phase = "sample"
                    result["phase"] = phase
                    if probe.sample is None:
                        result["sample"] = None
                        result["sample_supported"] = False
                    elif result.get("empty") is True:
                        result["sample"] = None
                    else:
                        result["sample"] = _summarize(probe.sample(asset, sample_index))
        except Exception as error:
            result["status"] = _error_status(error)
            result["phase"] = phase
            result["error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }

    result["warnings"] = [
        {
            "category": item.category.__name__,
            "message": str(item.message),
        }
        for item in caught
    ]
    result["elapsed_seconds"] = round(time.perf_counter() - started, 6)
    return result


def _environment() -> dict[str, object]:
    result: dict[str, object] = {"status": "ready"}
    errors: list[dict[str, str]] = []
    caught: list[warnings.WarningMessage]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            from zhuyin import env
        except Exception as error:
            return {
                "status": _error_status(error),
                "errors": [
                    {
                        "field": "module",
                        "type": type(error).__name__,
                        "message": str(error),
                    }
                ],
                "warnings": [],
            }

        values: tuple[tuple[str, Callable[[], object]], ...] = (
            ("location", lambda: env.location().value),
            ("static_home", env.static_home),
            ("dynamic_home", env.dynamic_home),
            ("datasets_home", env.datasets_home),
        )
        for field, load in values:
            try:
                value = load()
                result[field] = str(value) if isinstance(value, Path) else value
            except Exception as error:
                result[field] = None
                errors.append(
                    {
                        "field": field,
                        "type": type(error).__name__,
                        "message": str(error),
                    }
                )

    if errors:
        result["status"] = "error"
        result["errors"] = errors
    result["warnings"] = [
        {
            "category": item.category.__name__,
            "message": str(item.message),
        }
        for item in caught
    ]
    return result


def _moss_probe(view: str, *, quantizer: str | None = None) -> AssetProbe:
    suffix = f"stable.{quantizer}" if view == "stable" else view
    if view == "longcat":
        entry = "zhuyin.datasets.wmt19.moss_tts.codec(Codec.LONGCAT)"
    elif view == "stable":
        entry = f"zhuyin.datasets.wmt19.moss_tts.stable(quantizer={quantizer!r})"
    else:
        entry = f"zhuyin.datasets.wmt19.moss_tts.{view}"
    return AssetProbe(
        f"wmt19.moss_tts.{suffix}",
        entry,
        partial(_resolve_moss, view=view, quantizer=quantizer),
        partial(_load_moss, view=view, quantizer=quantizer),
        _inspect_dataset,
        _sample_dataset,
    )


def _qwen_probe(codec: str | None) -> AssetProbe:
    view = "waveform" if codec is None else codec
    entry = "zhuyin.datasets.wmt19.qwen_tts.speaker_grid"
    if codec is not None:
        entry = f"{entry}(codec={codec!r})"
    return AssetProbe(
        f"wmt19.qwen_tts.{view}",
        entry,
        partial(_resolve_qwen, codec=codec),
        partial(_load_qwen, codec=codec),
        _inspect_qwen,
        partial(_sample_qwen, codec=codec),
    )


def _resolve_common_voice(split: str) -> dict[str, object]:
    from zhuyin.datasets.common_voice import dataset_root

    return {
        "kind": "dataset",
        "split": split,
        **_path_info(dataset_root()),
    }


def _load_common_voice(split: str) -> object:
    from zhuyin.datasets.common_voice import common_voice

    return common_voice(split=split)


def _inspect_common_voice(dataset: object) -> dict[str, object]:
    result = _inspect_dataset(dataset)
    spec = cast(_SpecAsset, dataset).spec
    languages = cast(Sequence[str], spec.load_options.get("subdirs", ()))
    result["spec"] = {
        "source": _enum_value(spec.source),
        "path": str(spec.path),
        "split": spec.split,
        "version": spec.version,
        "languages": list(languages),
    }
    return result


def _resolve_prepared_aut(split: str) -> dict[str, object]:
    from zhuyin.datasets.aut import (
        CHECKPOINT,
        DEFAULT_REVISION,
        FEATURE_DIM,
        SAMPLE_RATE,
        TRANSFORMERS_VERSION,
        store_path,
    )

    return {
        "kind": "dataset",
        "split": split,
        "revision": DEFAULT_REVISION,
        "checkpoint": CHECKPOINT,
        "transformers_version": TRANSFORMERS_VERSION,
        "feature_dim": FEATURE_DIM,
        "sample_rate": SAMPLE_RATE,
        **_path_info(store_path(split=split, revision=DEFAULT_REVISION)),
    }


def _load_prepared_aut(split: str) -> object:
    from zhuyin.datasets.aut import prepared_aut

    return prepared_aut(split=split)


def _resolve_moss(
    split: str,
    *,
    view: str,
    quantizer: str | None,
) -> dict[str, object]:
    from zhuyin.datasets.wmt19 import moss_tts

    if view in {"waveform", "text"}:
        store_dir = "base"
    elif view == "stable":
        if quantizer is None:
            raise ValueError("stable asset probe requires a quantizer.")
        store_dir = moss_tts.stable_store_dir(moss_tts.StableQuantizer(quantizer))
    else:
        store_dir = moss_tts.Codec(view).value
    result: dict[str, object] = {
        "kind": "dataset",
        "split": split,
        "view": view,
        "store_dir": store_dir,
        "filter": "location_default",
        **_path_info(moss_tts.dataset_root() / store_dir),
    }
    if quantizer is not None:
        resolved = moss_tts.StableQuantizer(quantizer)
        result["quantizer"] = resolved.value
        result["codebook_sizes"] = list(resolved.codebook_sizes)
    return result


def _load_moss(
    split: str,
    *,
    view: str,
    quantizer: str | None,
) -> object:
    from zhuyin.datasets.wmt19 import moss_tts

    if view == "waveform":
        selected = moss_tts.waveform(split=split)
    elif view == "text":
        selected = moss_tts.text(split=split)
    elif view == "longcat":
        selected = moss_tts.codec(moss_tts.Codec.LONGCAT, split=split)
    elif view == "dac":
        selected = moss_tts.dac(split=split)
    elif view == "stable":
        if quantizer is None:
            raise ValueError("stable asset probe requires a quantizer.")
        selected = moss_tts.stable(
            split=split,
            quantizer=moss_tts.StableQuantizer(quantizer),
        )
    elif view == "unicodec":
        selected = moss_tts.unicodec(split=split)
    else:
        raise ValueError(f"unsupported MOSS-TTS asset view: {view!r}.")
    return selected.load()


def _resolve_qwen(split: str, *, codec: str | None) -> dict[str, object]:
    from zhuyin.datasets.qwen_tts_grid import (
        speaker_grid_manifest_path,
        speaker_grid_resource,
        speaker_grid_root,
        speaker_grid_summary_manifest_path,
    )

    root = speaker_grid_root(codec=codec)
    resource = speaker_grid_resource(codec)
    return {
        "kind": "speaker_grid",
        "split": split,
        "view": resource.name,
        "root_env": resource.root_env,
        "manifest_path": str(speaker_grid_manifest_path(root)),
        "summary_manifest_path": str(speaker_grid_summary_manifest_path(root)),
        **_path_info(root),
    }


def _load_qwen(split: str, *, codec: str | None) -> object:
    from zhuyin.datasets.wmt19 import qwen_tts

    return qwen_tts.speaker_grid(codec=codec, split=split).load()


def _inspect_qwen(grid: object) -> dict[str, object]:
    resolved = cast(_SpeakerGridAsset, grid)
    shape = tuple(resolved.shape)
    source_indices = tuple(resolved.source_indices)
    speaker_ids = tuple(resolved.speaker_ids)
    text_roles = tuple(resolved.text_roles)
    return {
        "shape": list(shape),
        "sample_count": len(resolved),
        "cell_count": len(resolved.cells),
        "source_indices": _axis_summary(source_indices),
        "text_roles": [_enum_value(value) for value in text_roles],
        "speaker_ids": _bounded_values(speaker_ids),
        "empty": any(size == 0 for size in shape),
    }


def _sample_qwen(grid: object, sample_index: int, *, codec: str | None) -> object:
    from anydataset.types import AudioView

    resolved = cast(_SpeakerGridAsset, grid)
    source_indices = tuple(resolved.source_indices)
    if sample_index >= len(source_indices):
        raise IndexError(
            f"sample index {sample_index} is out of range for {len(source_indices)} sources."
        )
    expected_view = AudioView.WAVEFORM if codec is None else AudioView(codec)
    return resolved.select(
        source=source_indices[sample_index],
        text=resolved.text_roles[0],
        speaker=resolved.speaker_ids[0],
    ).load(view=expected_view)


def _resolve_codec_bpe(split: str) -> dict[str, object]:
    del split
    from zhuyin.tokenizers.codec_bpe import codec_bpe_path

    path = codec_bpe_path()
    state = path / "codec_bpe.json"
    result = {
        "kind": "tokenizer",
        "artifact_file": str(state),
        **_path_info(path),
    }
    if state.is_file():
        result["artifact_bytes"] = state.stat().st_size
    return result


def _load_codec_bpe(split: str) -> object:
    del split
    from zhuyin.tokenizers.codec_bpe import codec_bpe, codec_bpe_path

    return codec_bpe(codec_bpe_path())


def _inspect_codec_bpe(tokenizer: object) -> dict[str, object]:
    resolved = cast(_CodecBPEAsset, tokenizer)
    return {
        "vocab_size": resolved.vocab_size,
        "codebook_sizes": list(resolved.codebook_sizes),
    }


def _inspect_dataset(dataset: object) -> dict[str, object]:
    count = len(cast(_MapAsset, dataset))
    return {
        "sample_count": count,
        "empty": count == 0,
    }


def _sample_dataset(dataset: object, sample_index: int) -> object:
    return cast(_MapAsset, dataset)[sample_index]


def _path_info(path: Path) -> dict[str, object]:
    result: dict[str, object] = {"path": str(path)}
    try:
        if path.is_dir():
            result["path_type"] = "directory"
        elif path.is_file():
            result["path_type"] = "file"
        elif path.exists():
            result["path_type"] = "other"
        else:
            result["path_type"] = "missing"
    except OSError as error:
        result["path_type"] = "error"
        result["path_error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
    return result


def _classify_resolved_path(result: dict[str, object]) -> None:
    path_type = result.get("path_type")
    if path_type == "missing":
        path = result.get("path")
        result["status"] = "missing"
        result["error"] = {
            "type": "FileNotFoundError",
            "message": f"resolved asset path does not exist: {path}",
        }
    elif path_type == "error":
        result["status"] = "error"
        result["error"] = result["path_error"]
    elif path_type != "directory":
        path = result.get("path")
        result["status"] = "error"
        result["error"] = {
            "type": "NotADirectoryError",
            "message": f"resolved asset path is not a directory: {path}",
        }


def _axis_summary(values: Sequence[int]) -> dict[str, object]:
    result: dict[str, object] = {"count": len(values)}
    if values:
        result["first"] = values[0]
        result["last"] = values[-1]
    return result


def _bounded_values(values: Sequence[object]) -> object:
    normalized = [_enum_value(value) for value in values[:_MAX_SUMMARY_ITEMS]]
    if len(values) <= _MAX_SUMMARY_ITEMS:
        return normalized
    return {
        "count": len(values),
        "items": normalized,
        "truncated": True,
    }


def _summarize(value: object, *, depth: int = 0) -> object:
    if depth >= 6:
        return {"type": _type_name(value), "truncated": True}
    if isinstance(value, Enum):
        return value.value
    if value is None:
        return value
    if isinstance(value, (bool, int, float)):
        return {"type": type(value).__name__}
    if isinstance(value, str):
        return {"type": "str", "length": len(value)}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"type": type(value).__name__, "length": len(value)}
    if isinstance(value, Path):
        return {"type": "path"}

    try:
        from torch import Tensor
    except ImportError:
        Tensor = ()  # type: ignore[assignment,misc]
    if isinstance(value, Tensor):
        return {
            "type": "torch.Tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    if isinstance(value, Mapping):
        items = list(value.items())
        summary = {
            _summary_key(key): _summarize(item, depth=depth + 1)
            for key, item in items[:_MAX_SUMMARY_ITEMS]
        }
        result: dict[str, object] = {
            "type": _type_name(value),
            "length": len(items),
            "items": summary,
        }
        if len(items) > _MAX_SUMMARY_ITEMS:
            result["truncated"] = True
        return result
    if is_dataclass(value) and not isinstance(value, type):
        values = {
            field.name: _summarize(getattr(value, field.name), depth=depth + 1)
            for field in fields(value)
        }
        return {"type": _type_name(value), "fields": values}
    if isinstance(value, Sequence):
        result = {
            "type": _type_name(value),
            "length": len(value),
            "items": [_summarize(item, depth=depth + 1) for item in value[:_MAX_SUMMARY_ITEMS]],
        }
        if len(value) > _MAX_SUMMARY_ITEMS:
            result["truncated"] = True
        return result
    if isinstance(value, Set):
        items = sorted(value, key=_summary_key)
        result = {
            "type": _type_name(value),
            "length": len(items),
            "items": [_summarize(item, depth=depth + 1) for item in items[:_MAX_SUMMARY_ITEMS]],
        }
        if len(items) > _MAX_SUMMARY_ITEMS:
            result["truncated"] = True
        return result
    return {"type": _type_name(value)}


def _summary_key(value: object) -> str:
    if isinstance(value, tuple):
        return ".".join(_summary_key(item) for item in value)
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, str):
        return value
    return f"<{type(value).__name__}>"


def _enum_value(value: object) -> object:
    return value.value if isinstance(value, Enum) else value


def _type_name(value: object) -> str:
    kind = type(value)
    return f"{kind.__module__}.{kind.__qualname__}"


def _error_status(error: Exception) -> str:
    if isinstance(error, FileNotFoundError):
        return "missing"
    if isinstance(error, NotImplementedError):
        return "unsupported"
    return "error"


def _non_negative_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be an integer.") from error
    if result < 0:
        raise argparse.ArgumentTypeError("value must be non-negative.")
    return result


if __name__ == "__main__":
    main()
