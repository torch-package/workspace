"""Observe public workspace assets through schema-v1 JSON and preview IPC."""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TypedDict

from zhuyin.assets import builtin_materialized_asset_catalog
from zhuyin.tokenizers.audio_bpe import Artifact

from ._catalog import (
    AssetBrowser,
    AssetNode,
    AssetProbe,
    ObserverCatalog,
    RegisteredAsset,
    Selection,
    _asset_parameter,
    _asset_path,
    _asset_segment,
    _classify_resolved_path,
    _inspect_dataset,
    _load_materialized,
    _materialized_leaf,
    _materialized_probe,
    _path_info,
    _render_path,
    _resolve_materialized,
    _sample_dataset,
    opened,
)
from ._datasets import (
    _codec_bpe_probe,
    _describe_common_voice,
    _describe_qwen,
    _describe_wmt19,
    _inspect_codec_bpe,
    _inspect_common_voice,
    _inspect_qwen,
    _inspect_wmt19,
    _load_codec_bpe,
    _load_common_voice,
    _load_common_voice_language,
    _load_qwen,
    _load_wmt19,
    _preview_common_voice,
    _preview_qwen,
    _preview_wmt19,
    _qwen_probe,
    _resolve_codec_bpe,
    _resolve_common_voice,
    _resolve_qwen,
    _resolve_wmt19,
    _sample_qwen,
)
from ._preview import (
    _audio_media,
    _axis_summary,
    _bounded_values,
    _choice_selector,
    _decode_audio_payload,
    _enum_value,
    _flatten_preview,
    _integer_selector,
    _join_preview_path,
    _preview_fields,
    _preview_type,
    _selected_integer,
    _selection,
    _summarize,
    _summary_key,
    _torchaudio,
    _type_name,
    _validate_browser_selection,
    _waveform_pair,
)

_LEVELS = ("resolve", "open", "sample")
_AUDIO_BPE_ARTIFACTS = (
    Artifact(
        tokenizer="longcat",
        stream="semantic",
        requested_vocab_size=100_000,
        min_frequency=0,
        max_token_length=None,
        sample_limit=None,
    ),
    Artifact(
        tokenizer="longcat",
        stream="semantic",
        requested_vocab_size=10_000,
        min_frequency=0,
        max_token_length=None,
        sample_limit=None,
    ),
    Artifact(
        tokenizer="longcat",
        stream="semantic",
        requested_vocab_size=1_000,
        min_frequency=0,
        max_token_length=None,
        sample_limit=None,
    ),
)

# Keep the former single-module private helpers importable while callers migrate
# to the stable internal boundaries. The CLI and JSON surface remain unchanged.
__all__ = [
    "AssetBrowser",
    "AssetNode",
    "AssetProbe",
    "ObserverCatalog",
    "RegisteredAsset",
    "Selection",
    "_ASSETS",
    "_asset_parameter",
    "_asset_path",
    "_asset_segment",
    "_audio_media",
    "_axis_summary",
    "_bounded_values",
    "_choice_selector",
    "_decode_audio_payload",
    "_describe_common_voice",
    "_describe_qwen",
    "_describe_wmt19",
    "_enum_value",
    "_flatten_preview",
    "_inspect_codec_bpe",
    "_inspect_dataset",
    "_inspect_qwen",
    "_integer_selector",
    "_join_preview_path",
    "_load_codec_bpe",
    "_load_common_voice_language",
    "_load_materialized",
    "_load_qwen",
    "_load_wmt19",
    "_path_info",
    "_preview_fields",
    "_preview_qwen",
    "_preview_type",
    "_render_path",
    "_resolve_codec_bpe",
    "_resolve_materialized",
    "_resolve_qwen",
    "_sample_qwen",
    "_selected_integer",
    "_summary_key",
    "_torchaudio",
    "_waveform_pair",
    "main",
    "observe",
    "parse_args",
    "parse_preview_args",
    "preview",
    "registered_assets",
]


class ErrorReport(TypedDict):
    """Stable schema-v1 exception payload."""

    type: str
    message: str


class WarningReport(TypedDict):
    """Stable schema-v1 warning payload."""

    category: str
    message: str


class AssetReport(TypedDict):
    """Required schema-v1 fields emitted for every observed asset."""

    name: str
    entry: str
    preview_supported: bool
    status: str
    phase: str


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
    """Observe selected assets and return one schema-v1 JSON-compatible report."""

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
    """Describe or lazily preview exactly one browser-enabled asset."""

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
            result["error"] = _error_report(error)

    result["warnings"] = _warning_reports(caught)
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
    base: AssetReport = {
        "name": registered.name,
        "entry": probe.entry,
        "preview_supported": probe.browser is not None,
        "status": "ready",
        "phase": "resolve",
    }
    result: dict[str, object] = dict(base)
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
                with opened(asset):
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
            result["error"] = _error_report(error)

    result["warnings"] = _warning_reports(caught)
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
    result["warnings"] = _warning_reports(caught)
    return result


def _error_status(error: Exception) -> str:
    if isinstance(error, FileNotFoundError):
        return "missing"
    if isinstance(error, NotImplementedError):
        return "unsupported"
    return "error"


def _error_report(error: Exception) -> ErrorReport:
    return {"type": type(error).__name__, "message": str(error)}


def _warning_reports(values: Sequence[warnings.WarningMessage]) -> list[WarningReport]:
    return [{"category": item.category.__name__, "message": str(item.message)} for item in values]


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


def _build_catalog() -> ObserverCatalog:
    """Adapt every explicit workspace resource into one observer namespace."""

    catalog = ObserverCatalog()
    datasets = catalog.group("datasets")
    datasets.asset(
        "common_voice",
        AssetProbe(
            entry="zhuyin.datasets.common_voice.CommonVoice(...).load()",
            resolve=_resolve_common_voice,
            load=_load_common_voice,
            inspect=_inspect_common_voice,
            sample=_sample_dataset,
            browser=AssetBrowser(
                describe=_describe_common_voice,
                preview=_preview_common_voice,
            ),
        ),
    )
    wmt19 = datasets.group("wmt19")
    wmt19.define(
        AssetProbe(
            entry="zhuyin.datasets.wmt19.WMT19(...).load()",
            resolve=_resolve_wmt19,
            load=_load_wmt19,
            inspect=_inspect_wmt19,
            sample=_sample_dataset,
            browser=AssetBrowser(
                describe=_describe_wmt19,
                preview=_preview_wmt19,
            ),
        )
    )
    qwen = wmt19.group("qwen_tts")
    qwen.define(_qwen_probe(None))
    from zhuyin.datasets.wmt19 import SpeakerGridTokenizer

    for tokenizer in SpeakerGridTokenizer:
        qwen.asset(tokenizer.value, _qwen_probe(tokenizer.value))

    for registered in builtin_materialized_asset_catalog().assets():
        family = catalog.group(*registered.family.split("/"))
        family.asset(_materialized_leaf(registered), _materialized_probe(registered))

    audio_tokenizers = catalog.group("audio_tokenizers")
    for artifact in _AUDIO_BPE_ARTIFACTS:
        bpe = audio_tokenizers.group(artifact.tokenizer).group("bpe")
        bpe.asset(artifact.name, _codec_bpe_probe(artifact))
    return catalog


_ASSETS = _build_catalog()


if __name__ == "__main__":
    main()
