"""Observe every public workspace asset through its real loading entrance.

The registry stores assets in a namespace tree. A node may own an
:class:`AssetProbe` and additional derived-view children; dataset and tokenizer
entrances are opened independently so one unavailable asset does not hide the
state of the others.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import warnings
import wave
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import partial
from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import Any, NamedTuple, Protocol, cast

from zhuyin.assets import RegisteredAsset as MaterializedRegistration
from zhuyin.tokenizers.codec_bpe import CONFIGS as CODEC_BPE_CONFIGS
from zhuyin.tokenizers.codec_bpe import CodecBPEConfig

_LEVELS = ("resolve", "open", "sample")
_MAX_SUMMARY_ITEMS = 12
_MAX_AUDIO_SECONDS = 15.0
_MAX_AUDIO_BYTES = 5 * 1024 * 1024
_COMMON_VOICE_SPLITS = ("train", "dev", "test", "validated", "invalidated", "other")
_WMT19_SPLITS = ("train[:64]", "train", "validation", "test")

Resolver = Callable[[str], dict[str, object]]
Loader = Callable[[str], object]
Inspector = Callable[[object], dict[str, object]]
Sampler = Callable[[object, int], object]
Selection = Mapping[str, str]
ViewDescriber = Callable[[Selection], dict[str, object]]
Previewer = Callable[[Selection], dict[str, object]]


class AssetBrowser(NamedTuple):
    """Independent lazy browser owned by one logical asset entrance."""

    describe: ViewDescriber
    preview: Previewer


class AssetProbe(NamedTuple):
    """Operations needed to observe one logical asset."""

    entry: str
    resolve: Resolver
    load: Loader
    inspect: Inspector
    sample: Sampler | None
    browser: AssetBrowser | None = None


class RegisteredAsset(NamedTuple):
    """One registry leaf, identified only by its canonical namespace path."""

    path: tuple[str, ...]
    probe: AssetProbe

    @property
    def name(self) -> str:
        """Return the slash-delimited asset ID used by the CLI and reports."""

        return _render_path(self.path)


class AssetNode:
    """One logical asset node which may also own derived-view children."""

    def __init__(self, path: tuple[str, ...] = ()) -> None:
        self.path = path
        self.children: dict[str, AssetNode] = {}
        self.probe: AssetProbe | None = None

    def group(self, segment: str) -> AssetNode:
        """Return or create a namespace child."""

        segment = _asset_segment(segment)
        child = self.children.get(segment)
        if child is None:
            child = AssetNode((*self.path, segment))
            self.children[segment] = child
        return child

    def define(self, probe: AssetProbe) -> AssetProbe:
        """Bind a probe to this node without preventing derived children."""

        if not isinstance(probe, AssetProbe):
            raise TypeError(f"asset node must use AssetProbe, got {type(probe).__name__}.")
        if self.probe is not None:
            raise ValueError(f"duplicate asset path {_render_path(self.path)!r}.")
        self.probe = probe
        return probe

    def asset(self, segment: str, probe: AssetProbe) -> AssetProbe:
        """Register one executable leaf below this namespace node."""

        segment = _asset_segment(segment)
        if not isinstance(probe, AssetProbe):
            raise TypeError(f"asset leaf must use AssetProbe, got {type(probe).__name__}.")
        path = (*self.path, segment)
        child = self.children.get(segment)
        if child is None:
            child = AssetNode(path)
            self.children[segment] = child
        return child.define(probe)

    def assets(self) -> Iterable[RegisteredAsset]:
        """Yield defined assets in stable depth-first insertion order."""

        if self.probe is not None:
            yield RegisteredAsset(self.path, self.probe)
        for child in self.children.values():
            yield from child.assets()


class AssetRegistry:
    """Register probes in a namespace tree and flatten them in DFS order."""

    def __init__(self) -> None:
        self._root = AssetNode()

    def group(self, *segments: str) -> AssetNode:
        """Return or create a namespace path for hierarchical registration."""

        if not segments:
            raise ValueError("asset namespace must contain at least one segment.")
        node = self._root
        for segment in segments:
            node = node.group(segment)
        return node

    def assets(self) -> tuple[RegisteredAsset, ...]:
        """Return all defined assets in stable depth-first insertion order."""

        return tuple(self._root.assets())

    def select(self, paths: str | Sequence[str] | None = None) -> tuple[RegisteredAsset, ...]:
        """Select leaf or namespace paths, preserving global DFS order.

        Selecting a node includes its own asset and every descendant view.
        Overlapping selectors are deduplicated because each asset is visited once.
        """

        if paths is None:
            return self.assets()
        values = (paths,) if isinstance(paths, str) else tuple(paths)
        selected = tuple(dict.fromkeys(_asset_path(value) for value in values))
        for path in selected:
            if self._find(path) is None:
                raise ValueError(f"unknown asset path {_render_path(path)!r}.")
        return tuple(
            leaf
            for leaf in self.assets()
            if any(leaf.path[: len(path)] == path for path in selected)
        )

    def get(self, path: str | Sequence[str]) -> RegisteredAsset:
        """Return the one executable asset at an exact namespace path."""

        resolved = _asset_path(path)
        node = self._find(resolved)
        if node is None:
            raise ValueError(f"unknown asset path {_render_path(resolved)!r}.")
        if node.probe is None:
            raise ValueError(f"asset path {_render_path(resolved)!r} is a namespace, not an asset.")
        return RegisteredAsset(resolved, node.probe)

    def _find(self, path: Sequence[str]) -> AssetNode | None:
        node = self._root
        for segment in path:
            node = node.children.get(segment)
            if node is None:
                return None
        return node


def _asset_segment(segment: str) -> str:
    if (
        not isinstance(segment, str)
        or not segment
        or segment.strip() != segment
        or "/" in segment
        or "." in segment
    ):
        raise ValueError(f"invalid asset namespace segment: {segment!r}.")
    return segment


def _asset_path(path: str | Sequence[str]) -> tuple[str, ...]:
    segments = tuple(path.split("/")) if isinstance(path, str) else tuple(path)
    if not segments:
        raise ValueError("asset path must contain at least one namespace segment.")
    return tuple(_asset_segment(segment) for segment in segments)


def _render_path(path: Sequence[str]) -> str:
    return "/".join(path)


_ASSETS = AssetRegistry()


class _MapAsset(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> object: ...


class _DatasetSpec(Protocol):
    id: str
    source: object
    path: str
    split: str | None
    version: str | None
    load_options: Mapping[str, object]


class _SpecAsset(_MapAsset, Protocol):
    spec: _DatasetSpec


class _GridSelection(Protocol):
    def load(self, *, view: object | None = None) -> object: ...


class _SpeakerGridRow(Protocol):
    source_index: int
    role: object


class _SpeakerGridAsset(Protocol):
    shape: Sequence[int]
    source_indices: Sequence[int]
    speaker_ids: Sequence[str]
    text_roles: Sequence[object]
    row_specs: Sequence[_SpeakerGridRow]
    audio_ref: tuple[object, object]
    cells: _MapAsset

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


def registered_assets(selectors: Sequence[str] | None = None) -> tuple[RegisteredAsset, ...]:
    """Return all defined assets or selected logical branches."""

    return _ASSETS.select(selectors)


def observe(
    *,
    selectors: Sequence[str] | None = None,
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

    assets_to_observe = registered_assets(selectors)
    assets: list[dict[str, object]] = []
    for position, registered in enumerate(assets_to_observe, start=1):
        if progress:
            print(
                f"[{position}/{len(assets_to_observe)}] observing {registered.name}",
                file=sys.stderr,
                flush=True,
            )
        assets.append(
            _observe_asset(
                registered,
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


def preview(
    asset: str,
    selection: Selection | None = None,
) -> dict[str, object]:
    """Describe or lazily preview exactly one browser-enabled asset.

    Selection values are strings so the API maps directly onto repeated CLI
    ``--select KEY=VALUE`` arguments. Missing required selections return a
    descriptor with ``preview=null``; a complete selection reads exactly one
    sample through the asset-owned browser.
    """

    started = time.perf_counter()
    result: dict[str, object] = {
        "schema_version": 1,
        "asset": asset,
        "status": "ready",
        "phase": "describe",
    }
    caught: list[warnings.WarningMessage]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            requested = _selection(selection)
            registered = _ASSETS.get(asset)
            result["asset"] = registered.name
            result["entry"] = registered.probe.entry
            browser = registered.probe.browser
            if browser is None:
                raise NotImplementedError(
                    f"asset {registered.name!r} does not define a preview browser."
                )
            descriptor = browser.describe(requested)
            normalized, missing = _validate_browser_selection(descriptor, requested)
            result["view"] = descriptor
            result["selection"] = normalized
            result["missing"] = missing
            if missing:
                result["preview"] = None
            else:
                result["phase"] = "preview"
                result["preview"] = browser.preview(normalized)
        except Exception as error:
            result["status"] = _error_status(error)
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


def main(argv: Sequence[str] | None = None) -> None:
    """Run the asset observer CLI."""

    values = list(sys.argv[1:] if argv is None else argv)
    if values and values[0] == "preview":
        _preview_main(values[1:])
        return

    args = parse_args(values)
    report = observe(
        selectors=args.only,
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


def _preview_main(argv: Sequence[str]) -> None:
    args = parse_preview_args(argv)
    report = preview(args.asset, _selection_mapping(args.select))
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if report["status"] != "ready":
        raise SystemExit(1)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse asset observer arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=_LEVELS, default="open")
    parser.add_argument("--split", default="train")
    parser.add_argument("--sample-index", type=_non_negative_int, default=0)
    parser.add_argument(
        "--only",
        action="append",
        metavar="PATH",
        type=_asset_selector,
        help="observe only this asset or namespace branch; repeat to select more than one",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit with status 1 after printing the report if any asset is not ready",
    )
    parser.add_argument("--quiet", action="store_true", help="do not print progress to stderr")
    return parser.parse_args(argv)


def parse_preview_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the exact-asset lazy preview command."""

    parser = argparse.ArgumentParser(
        prog="python -m scripts.assets.observe preview",
        description="Describe or preview exactly one workspace asset.",
    )
    parser.add_argument("asset", metavar="ASSET", help="exact registered asset path")
    parser.add_argument(
        "--select",
        action="append",
        type=_selection_pair,
        default=[],
        metavar="KEY=VALUE",
        help="asset-owned selection; repeat for multiple dimensions",
    )
    return parser.parse_args(argv)


def _observe_asset(
    registered: RegisteredAsset,
    *,
    level: str,
    split: str,
    sample_index: int,
) -> dict[str, object]:
    probe = registered.probe
    started = time.perf_counter()
    result: dict[str, object] = {
        "name": registered.name,
        "entry": probe.entry,
        # Capability discovery is metadata-only; opening the browser remains lazy.
        "preview_supported": probe.browser is not None,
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
                if "state" not in result:
                    _classify_resolved_path(result)
            elif result.get("state") == "empty":
                phase = "open"
                result["phase"] = phase
                result["empty"] = True
                if level == "sample":
                    result["sample"] = None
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
            ("filter_roots", env.filter_cache_roots),
        )
        for field, load in values:
            try:
                value = load()
                if isinstance(value, Path):
                    result[field] = str(value)
                elif isinstance(value, tuple) and all(isinstance(item, Path) for item in value):
                    result[field] = [str(item) for item in value]
                else:
                    result[field] = value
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


def _qwen_probe(tokenizer: str | None) -> AssetProbe:
    entry = "zhuyin.datasets.wmt19.qwen_tts.speaker_grid"
    if tokenizer is not None:
        entry = f"{entry}(tokenizer={tokenizer!r})"
    return AssetProbe(
        entry,
        partial(_resolve_qwen, tokenizer=tokenizer),
        partial(_load_qwen, tokenizer=tokenizer),
        _inspect_qwen,
        partial(_sample_qwen, tokenizer=tokenizer),
        AssetBrowser(
            partial(_describe_qwen, tokenizer=tokenizer),
            partial(_preview_qwen, tokenizer=tokenizer),
        ),
    )


def _materialized_probe(registered: MaterializedRegistration) -> AssetProbe:
    return AssetProbe(
        f"{registered.entry}(...).load()",
        partial(_resolve_materialized, registered=registered),
        partial(_load_materialized, registered=registered),
        _inspect_dataset,
        _sample_dataset,
    )


def _resolve_materialized(
    split: str,
    *,
    registered: MaterializedRegistration,
) -> dict[str, object]:
    del split
    observation = registered.observe()
    result: dict[str, object] = {
        "kind": "dataset",
        "family": registered.family,
        "parameters": dict(registered.parameters),
        "state": observation.state,
        "completed_samples": observation.completed_samples,
        "expected_samples": observation.expected_samples,
        "sealed": observation.sealed,
        **_path_info(observation.output_dir),
    }
    resource = registered.build()
    qwen_lineage = getattr(resource, "resolved_qwen_lineage", None)
    if qwen_lineage is not None:
        if not isinstance(qwen_lineage, str) or not qwen_lineage:
            raise ValueError("materialized Qwen lineage must be a non-empty string.")
        result["qwen_lineage"] = qwen_lineage
    return result


def _load_materialized(
    split: str,
    *,
    registered: MaterializedRegistration,
) -> object:
    del split
    return registered.build().load()


def _materialized_leaf(registered: MaterializedRegistration) -> str:
    return ",".join(
        f"{_asset_parameter(name)}={_asset_parameter(value)}"
        for name, value in registered.parameters
    )


def _asset_parameter(value: object) -> str:
    rendered = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
    return "".join(
        character
        if character.isascii() and (character.isalnum() or character in "-_")
        else f"%{ord(character):02X}"
        for character in rendered.strip('"')
    )


def _resolve_common_voice(split: str) -> dict[str, object]:
    from zhuyin.datasets.common_voice import dataset_root

    return {
        "kind": "dataset",
        "split": split,
        **_path_info(dataset_root()),
    }


def _resolve_wmt19(split: str) -> dict[str, object]:
    from anydataset import anydataset_home

    dataset = cast(_SpecAsset, _load_wmt19(split))
    cache_path = anydataset_home() / "cache" / "sources" / dataset.spec.id
    return {
        "kind": "dataset",
        "split": split,
        "source_path": dataset.spec.path,
        "spec_id": dataset.spec.id,
        **_path_info(cache_path),
    }


def _load_wmt19(split: str) -> object:
    from zhuyin.datasets.wmt19 import WMT19

    return WMT19(split=split).load()


def _inspect_wmt19(dataset: object) -> dict[str, object]:
    result = _inspect_dataset(dataset)
    spec = cast(_SpecAsset, dataset).spec
    result["spec"] = {
        "source": _enum_value(spec.source),
        "path": str(spec.path),
        "split": spec.split,
        "version": spec.version,
        "load_options": dict(spec.load_options),
    }
    return result


def _describe_wmt19(selection: Selection) -> dict[str, object]:
    selected = selection.get("split")
    splits = _WMT19_SPLITS
    if selected is not None and selected not in splits:
        splits = (selected, *splits)
    return {
        "kind": "structure",
        "selectors": [
            _choice_selector("split", "Split", splits),
            _integer_selector("sample_index", "Sample", minimum=0),
        ],
    }


def _preview_wmt19(selection: Selection) -> dict[str, object]:
    split = selection["split"]
    sample_index = _selected_integer(selection["sample_index"], "sample_index")
    dataset = cast(_MapAsset, _load_wmt19(split))
    sample_count = len(dataset)
    if sample_index >= sample_count:
        raise IndexError(
            f"sample index {sample_index} is out of range for {sample_count} samples."
        )
    return {
        "kind": "structure",
        "metadata": {
            "split": split,
            "sample_index": sample_index,
            "sample_count": sample_count,
        },
        "fields": _preview_fields(dataset[sample_index]),
    }


def _load_common_voice(split: str) -> object:
    from zhuyin.datasets.common_voice import CommonVoice

    return CommonVoice(split=split).load()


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


def _describe_common_voice(selection: Selection) -> dict[str, object]:
    spec = cast(_SpecAsset, _load_common_voice("train")).spec
    languages = tuple(cast(Sequence[str], spec.load_options.get("subdirs", ())))
    splits = _COMMON_VOICE_SPLITS
    language = selection.get("language")
    if language in languages:
        root = Path(spec.path) / language
        available = tuple(split for split in splits if (root / f"{split}.tsv").is_file())
        if available:
            splits = available
    return {
        "kind": "audio",
        "selectors": [
            _choice_selector("language", "Language", languages),
            _choice_selector("split", "Split", splits),
            _integer_selector("sample_index", "Sample", minimum=0),
        ],
    }


def _preview_common_voice(selection: Selection) -> dict[str, object]:
    from anydataset.types import AudioItem, AudioView, Modality, Role

    language = selection["language"]
    split = selection["split"]
    sample_index = _selected_integer(selection["sample_index"], "sample_index")
    spec = cast(_SpecAsset, _load_common_voice("train")).spec
    dataset = _load_common_voice_language(Path(spec.path), language=language, split=split)
    sample_count = len(dataset)
    if sample_index >= sample_count:
        raise IndexError(
            f"sample index {sample_index} is out of range for {sample_count} samples."
        )
    sample = cast(Mapping[object, object], dataset[sample_index])
    audio_ref = (Role.DEFAULT, Modality.AUDIO)
    audio = sample.get(audio_ref)
    if not isinstance(audio, AudioItem):
        raise TypeError("Common Voice sample must contain default audio.")
    if AudioView.FILE not in audio.views:
        raise ValueError("Common Voice default audio must contain AudioView.FILE.")
    waveform, sample_rate = _decode_audio_payload(audio.views[AudioView.FILE])
    return {
        "kind": "audio",
        "metadata": {
            "language": language,
            "split": split,
            "sample_index": sample_index,
            "sample_count": sample_count,
        },
        "fields": _preview_fields(
            sample,
            excluded={"default.audio.views.file"},
        ),
        "media": _audio_media(waveform, sample_rate),
    }


def _load_common_voice_language(corpus_root: Path, *, language: str, split: str) -> _MapAsset:
    from zhuyin.datasets.common_voice import CommonVoice

    return cast(_MapAsset, CommonVoice(root=corpus_root / language, split=split).load())


def _resolve_qwen(split: str, *, tokenizer: str | None) -> dict[str, object]:
    from zhuyin.datasets.wmt19.qwen_tts import (
        speaker_grid_manifest_path,
        speaker_grid_resource,
        speaker_grid_root,
        speaker_grid_summary_manifest_path,
    )

    root = speaker_grid_root(tokenizer=tokenizer)
    resource = speaker_grid_resource(tokenizer=tokenizer)
    return {
        "kind": "speaker_grid",
        "split": split,
        "view": resource.name,
        "manifest_path": str(speaker_grid_manifest_path(root)),
        "summary_manifest_path": str(speaker_grid_summary_manifest_path(root)),
        **_path_info(root),
    }


def _load_qwen(split: str, *, tokenizer: str | None) -> object:
    from zhuyin.datasets.wmt19 import qwen_tts

    return qwen_tts.speaker_grid(tokenizer=tokenizer, split=split).load()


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


def _sample_qwen(grid: object, sample_index: int, *, tokenizer: str | None) -> object:
    from anydataset.types import AudioView

    resolved = cast(_SpeakerGridAsset, grid)
    source_indices = tuple(resolved.source_indices)
    if sample_index >= len(source_indices):
        raise IndexError(
            f"sample index {sample_index} is out of range for {len(source_indices)} sources."
        )
    expected_view = AudioView.WAVEFORM if tokenizer is None else AudioView(tokenizer)
    return resolved.select(
        source=source_indices[sample_index],
        text=resolved.text_roles[0],
        speaker=resolved.speaker_ids[0],
    ).load(view=expected_view)


def _describe_qwen(selection: Selection, *, tokenizer: str | None) -> dict[str, object]:
    split = selection.get("split", "train")
    if split != "train":
        split = "train"
    grid = cast(_SpeakerGridAsset, _load_qwen(split, tokenizer=tokenizer))
    source_indices = tuple(grid.source_indices)
    source = _integer_selector("source_index", "Source", minimum=0)
    if source_indices:
        source["minimum"] = min(source_indices)
        source["maximum"] = max(source_indices)
    return {
        "kind": "audio" if tokenizer is None else "structure",
        "selectors": [
            _choice_selector("split", "Split", ("train",)),
            source,
            _choice_selector("text_role", "Text", tuple(grid.text_roles)),
            _choice_selector("speaker_id", "Speaker", tuple(grid.speaker_ids)),
        ],
    }


def _preview_qwen(selection: Selection, *, tokenizer: str | None) -> dict[str, object]:
    from anydataset.types import AudioItem, AudioView

    split = selection["split"]
    source_index = _selected_integer(selection["source_index"], "source_index")
    text_role = selection["text_role"]
    speaker_id = selection["speaker_id"]
    grid = cast(_SpeakerGridAsset, _load_qwen(split, tokenizer=tokenizer))
    row_index = next(
        (
            index
            for index, row in enumerate(grid.row_specs)
            if row.source_index == source_index and str(_enum_value(row.role)) == text_role
        ),
        None,
    )
    if row_index is None:
        raise ValueError(
            f"Qwen TTS grid has no row for source {source_index} and text {text_role!r}."
        )
    try:
        speaker_index = tuple(grid.speaker_ids).index(speaker_id)
    except ValueError as error:
        raise ValueError(f"Qwen TTS grid has no speaker {speaker_id!r}.") from error
    flat_index = row_index * len(grid.speaker_ids) + speaker_index
    sample = cast(Mapping[object, object], grid.cells[flat_index])
    audio = sample.get(grid.audio_ref)
    if not isinstance(audio, AudioItem):
        raise TypeError(f"Qwen TTS sample must contain audio at {grid.audio_ref!r}.")

    expected = AudioView.WAVEFORM if tokenizer is None else AudioView(tokenizer)
    if expected not in audio.views:
        raise ValueError(f"Qwen TTS sample does not contain AudioView.{expected.name}.")
    metadata = {
        "split": split,
        "source_index": source_index,
        "text_role": text_role,
        "speaker_id": speaker_id,
        "flat_index": flat_index,
    }
    fields = _preview_fields(sample)
    if tokenizer is None:
        waveform, sample_rate = _waveform_pair(audio.views[AudioView.WAVEFORM])
        return {
            "kind": "audio",
            "metadata": metadata,
            "fields": fields,
            "media": _audio_media(waveform, sample_rate),
        }

    _validate_tokenizer_preview(expected, audio.views[expected])
    return {
        "kind": "structure",
        "metadata": metadata,
        "fields": fields,
    }


def _codec_bpe_probe(config: CodecBPEConfig) -> AssetProbe:
    return AssetProbe(
        f'zhuyin.audio_tokenizers.bpe("{config.codec_name}")',
        partial(_resolve_codec_bpe, config=config),
        partial(_load_codec_bpe, config=config),
        _inspect_codec_bpe,
        None,
    )


def _resolve_codec_bpe(split: str, *, config: CodecBPEConfig) -> dict[str, object]:
    del split
    from zhuyin._audio_tokenizers import bpe_path

    path = bpe_path(
        config.codec_name,
        vocab_size=config.vocab_size,
        min_frequency=config.min_frequency,
        max_token_length=config.max_token_length,
        codebook_sizes=config.codebook_sizes,
        sample_limit=config.sample_limit,
    )
    state = path / "codec_bpe.json"
    result = {
        "kind": "tokenizer",
        "parameters": {
            "vocab_size": config.vocab_size,
            "min_frequency": config.min_frequency,
            "max_token_length": config.max_token_length,
            "codebook_sizes": list(config.codebook_sizes),
            "sample_limit": config.sample_limit,
        },
        "artifact_file": str(state),
        **_path_info(path),
    }
    if state.is_file():
        result["artifact_bytes"] = state.stat().st_size
    return result


def _load_codec_bpe(split: str, *, config: CodecBPEConfig) -> object:
    del split
    from zhuyin import audio_tokenizers

    return audio_tokenizers.bpe(
        config.codec_name,
        vocab_size=config.vocab_size,
        min_frequency=config.min_frequency,
        max_token_length=config.max_token_length,
        codebook_sizes=config.codebook_sizes,
        sample_limit=config.sample_limit,
    )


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


def _validate_tokenizer_preview(view: object, value: object) -> None:
    from anydataset.types import AudioView

    expected = (
        frozenset({"semantic", "acoustic"})
        if view is AudioView.LONGCAT
        else frozenset({"semantic", "global"})
    )
    if not isinstance(value, Mapping):
        raise TypeError(f"AudioView.{cast(AudioView, view).name} must be a structured mapping.")
    actual = frozenset(value)
    if actual != expected:
        fields = ", ".join(sorted(expected))
        raise ValueError(
            f"AudioView.{cast(AudioView, view).name} must contain exactly: {fields}."
        )


def _preview_fields(
    value: object,
    *,
    excluded: Set[str] | None = None,
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    _flatten_preview(value, path="", excluded=frozenset(excluded or ()), result=result)
    return result


def _flatten_preview(
    value: object,
    *,
    path: str,
    excluded: frozenset[str],
    result: list[dict[str, object]],
) -> None:
    if path in excluded:
        return
    try:
        from torch import Tensor
    except ImportError:
        Tensor = ()  # type: ignore[assignment,misc]
    if isinstance(value, Tensor):
        result.append(
            {
                "path": path,
                "type": "torch.Tensor",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "device": str(value.device),
            }
        )
        return
    if is_dataclass(value) and not isinstance(value, type):
        for dataclass_field in fields(value):
            _flatten_preview(
                getattr(value, dataclass_field.name),
                path=_join_preview_path(path, dataclass_field.name),
                excluded=excluded,
                result=result,
            )
        return
    if isinstance(value, Mapping):
        if not value:
            result.append({"path": path, "type": _type_name(value), "value": {}})
            return
        for key, item in value.items():
            _flatten_preview(
                item,
                path=_join_preview_path(path, _summary_key(key)),
                excluded=excluded,
                result=result,
            )
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if not value:
            result.append({"path": path, "type": _type_name(value), "value": []})
            return
        for index, item in enumerate(value[:_MAX_SUMMARY_ITEMS]):
            _flatten_preview(
                item,
                path=_join_preview_path(path, str(index)),
                excluded=excluded,
                result=result,
            )
        if len(value) > _MAX_SUMMARY_ITEMS:
            result.append(
                {
                    "path": path,
                    "type": _type_name(value),
                    "length": len(value),
                    "truncated": True,
                }
            )
        return
    leaf: dict[str, object] = {"path": path, "type": _preview_type(value)}
    if isinstance(value, Enum):
        leaf["value"] = value.value
    elif value is None or isinstance(value, (bool, int, float, str)):
        leaf["value"] = value
    elif isinstance(value, Path):
        leaf["value"] = str(value)
    elif isinstance(value, (bytes, bytearray, memoryview)):
        leaf["length"] = len(value)
    result.append(leaf)


def _join_preview_path(parent: str, child: str) -> str:
    return child if not parent else f"{parent}.{child}"


def _preview_type(value: object) -> str:
    if isinstance(value, Enum):
        return "enum"
    if value is None:
        return "null"
    if isinstance(value, Path):
        return "path"
    return type(value).__name__


def _decode_audio_payload(payload: object) -> tuple[object, int]:
    from anydataset.types import FileBytes

    source: object
    audio_format: str | None = None
    if isinstance(payload, FileBytes):
        source = payload.open()
        audio_format = payload.suffix.removeprefix(".")
    elif isinstance(payload, (bytes, bytearray, memoryview)):
        source = BytesIO(bytes(payload))
    elif isinstance(payload, (str, PathLike)):
        path = Path(cast(str | PathLike[str], payload)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"audio file does not exist: {path}")
        source = str(path)
    else:
        raise TypeError("AudioView.FILE must contain FileBytes, bytes, or a file path.")

    torchaudio = _torchaudio()
    options: dict[str, object] = {"channels_first": True}
    if audio_format is not None:
        options["format"] = audio_format
    try:
        waveform, sample_rate = torchaudio.load(source, **options)
    except Exception as error:
        raise ValueError("failed to decode AudioView.FILE for preview.") from error
    return waveform, int(sample_rate)


def _torchaudio() -> Any:
    try:
        import torchaudio
    except ImportError as error:
        raise ImportError("audio preview requires torchaudio.") from error
    return torchaudio


def _waveform_pair(value: object) -> tuple[object, int]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
        or len(value) != 2
    ):
        raise TypeError("AudioView.WAVEFORM must contain (waveform, sample_rate).")
    sample_rate = value[1]
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise TypeError("AudioView.WAVEFORM sample_rate must be a positive integer.")
    return value[0], sample_rate


def _audio_media(waveform: object, sample_rate: int) -> dict[str, object]:
    import torch

    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise TypeError("audio preview sample_rate must be a positive integer.")
    tensor = torch.as_tensor(waveform)
    source_shape = list(tensor.shape)
    source_dtype = str(tensor.dtype)
    while tensor.ndim > 2 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2:
        raise ValueError(
            "audio preview requires [channel, frame] waveform data after singleton selections."
        )
    channels, source_frames = (int(size) for size in tensor.shape)
    if channels <= 0 or source_frames <= 0:
        raise ValueError("audio preview waveform must not be empty.")
    byte_frames = max(1, (_MAX_AUDIO_BYTES - 44) // (channels * 2))
    time_frames = max(1, int(sample_rate * _MAX_AUDIO_SECONDS))
    preview_frames = min(source_frames, byte_frames, time_frames)
    clipped = tensor[:, :preview_frames].detach().to(device="cpu", dtype=torch.float32)
    clipped = torch.nan_to_num(clipped).clamp(-1.0, 1.0)
    pcm = (clipped * 32767.0).round().to(torch.int16).transpose(0, 1).contiguous()
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.numpy().tobytes())
    payload = output.getvalue()
    if len(payload) > _MAX_AUDIO_BYTES:
        raise ValueError("encoded audio preview exceeds its byte limit.")
    return {
        "mime_type": "audio/wav",
        "encoding": "base64",
        "data": base64.b64encode(payload).decode("ascii"),
        "sample_rate": sample_rate,
        "channels": channels,
        "frames": source_frames,
        "duration_seconds": round(source_frames / sample_rate, 6),
        "shape": [channels, source_frames],
        "source_shape": source_shape,
        "dtype": source_dtype,
        "preview_frames": preview_frames,
        "preview_duration_seconds": round(preview_frames / sample_rate, 6),
        "truncated": preview_frames < source_frames,
    }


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


def _selection(value: Selection | None) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("selection must be a string mapping.")
    result: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise TypeError("selection keys must be non-empty strings.")
        if not isinstance(item, str) or not item:
            raise TypeError(f"selection {key!r} must be a non-empty string.")
        result[key] = item
    return result


def _validate_browser_selection(
    descriptor: Mapping[str, object],
    selection: Mapping[str, str],
) -> tuple[dict[str, str], list[str]]:
    selectors = descriptor.get("selectors")
    if isinstance(selectors, (str, bytes)) or not isinstance(selectors, Sequence):
        raise TypeError("asset browser descriptor must contain a selectors sequence.")

    definitions: dict[str, Mapping[str, object]] = {}
    for item in selectors:
        if not isinstance(item, Mapping):
            raise TypeError("asset browser selectors must be mappings.")
        key = item.get("key")
        if not isinstance(key, str) or not key:
            raise TypeError("asset browser selector keys must be non-empty strings.")
        if key in definitions:
            raise ValueError(f"asset browser repeats selector {key!r}.")
        definitions[key] = item

    unknown = sorted(set(selection).difference(definitions))
    if unknown:
        raise ValueError(f"unknown asset selections: {', '.join(unknown)}.")

    normalized: dict[str, str] = {}
    for key, value in selection.items():
        definition = definitions[key]
        kind = definition.get("type")
        if kind == "integer":
            integer = _selected_integer(value, key)
            minimum = definition.get("minimum")
            maximum = definition.get("maximum")
            if isinstance(minimum, int) and integer < minimum:
                raise ValueError(f"selection {key!r} must be at least {minimum}.")
            if isinstance(maximum, int) and integer > maximum:
                raise ValueError(f"selection {key!r} must be at most {maximum}.")
            normalized[key] = str(integer)
            continue
        if kind != "choice":
            raise ValueError(f"asset browser selector {key!r} has unknown type {kind!r}.")
        options = definition.get("options")
        if isinstance(options, (str, bytes)) or not isinstance(options, Sequence):
            raise TypeError(f"choice selector {key!r} must contain an options sequence.")
        allowed = {
            option.get("value")
            for option in options
            if isinstance(option, Mapping) and isinstance(option.get("value"), str)
        }
        if value not in allowed and definition.get("options_truncated") is not True:
            raise ValueError(f"selection {key!r} has unknown value {value!r}.")
        normalized[key] = value

    missing = [
        key
        for key, definition in definitions.items()
        if definition.get("required") is True and key not in normalized
    ]
    return normalized, missing


def _choice_selector(
    key: str,
    label: str,
    values: Sequence[object],
) -> dict[str, object]:
    return {
        "key": key,
        "label": label,
        "type": "choice",
        "required": True,
        "options": [
            {"value": str(_enum_value(value)), "label": str(_enum_value(value))}
            for value in values
        ],
    }


def _integer_selector(
    key: str,
    label: str,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> dict[str, object]:
    result: dict[str, object] = {
        "key": key,
        "label": label,
        "type": "integer",
        "required": True,
        "minimum": minimum,
    }
    if maximum is not None:
        result["maximum"] = maximum
    return result


def _selected_integer(value: str, key: str) -> int:
    try:
        result = int(value)
    except ValueError as error:
        raise ValueError(f"selection {key!r} must be an integer.") from error
    if result < 0:
        raise ValueError(f"selection {key!r} must be non-negative.")
    return result


def _selection_pair(value: str) -> tuple[str, str]:
    key, separator, item = value.partition("=")
    if not separator or not key or not item:
        raise argparse.ArgumentTypeError("selection must use non-empty KEY=VALUE syntax.")
    return key, item


def _selection_mapping(values: Sequence[tuple[str, str]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, value in values:
        if key in result:
            raise ValueError(f"selection {key!r} was provided more than once.")
        result[key] = value
    return result


def _non_negative_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("value must be an integer.") from error
    if result < 0:
        raise argparse.ArgumentTypeError("value must be non-negative.")
    return result


def _asset_selector(value: str) -> str:
    try:
        _ASSETS.select(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return value


def _register_assets() -> None:
    """Populate the namespace tree from public asset loader definitions."""

    datasets = _ASSETS.group("datasets")
    datasets.asset(
        "common_voice",
        AssetProbe(
            "zhuyin.datasets.common_voice.CommonVoice(...).load()",
            _resolve_common_voice,
            _load_common_voice,
            _inspect_common_voice,
            _sample_dataset,
            AssetBrowser(_describe_common_voice, _preview_common_voice),
        ),
    )
    wmt19 = datasets.group("wmt19")
    wmt19.define(
        AssetProbe(
            "zhuyin.datasets.wmt19.WMT19(...).load()",
            _resolve_wmt19,
            _load_wmt19,
            _inspect_wmt19,
            _sample_dataset,
            AssetBrowser(_describe_wmt19, _preview_wmt19),
        )
    )
    qwen = wmt19.group("qwen_tts")
    qwen.define(_qwen_probe(None))
    from zhuyin.datasets.wmt19 import qwen_tts

    for tokenizer in qwen_tts.Tokenizer:
        qwen.asset(tokenizer.value, _qwen_probe(tokenizer.value))

    from zhuyin.assets import registered_assets as materialized_assets

    for registered in materialized_assets():
        family = _ASSETS.group(*registered.family.split("/"))
        family.asset(_materialized_leaf(registered), _materialized_probe(registered))

    audio_tokenizers = _ASSETS.group("audio_tokenizers")
    for config in CODEC_BPE_CONFIGS:
        bpe = audio_tokenizers.group(config.codec_name).group("bpe")
        bpe.asset(config.name, _codec_bpe_probe(config))


_register_assets()


if __name__ == "__main__":
    main()
