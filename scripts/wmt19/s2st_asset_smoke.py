"""Read-only smoke test for the bidirectional WMT19 S2ST asset chain.

The script opens both generated-translation directions, their Qwen
translation-speech branches, and the two published read-time filter views:
the WMT19 ``model_v2`` translation selection and the ``generated``
speech-quality selection.  It validates sample IDs, texts, role/audio shape,
and subset relationships without producing any translation, waveform, or
decision data.

Run it from the workspace environment, for example::

    python -m scripts.wmt19.s2st_asset_smoke --samples 2

Use ``--status-only`` when the stores should be inspected without opening
sample rows.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from anydataset.dataset import MapStyleABC
from anydataset.types import AudioItem, AudioView, Modality, Role, TextItem, TextView

from scripts._argparse import positive_int
from scripts._materialization import status_value
from zhuyin.datasets.speech_quality import SpeechQualityProfile
from zhuyin.datasets.wmt19 import translations
from zhuyin.datasets.wmt19.translation import DIRECTIONS, Direction
from zhuyin.datasets.wmt19.translation_speech import QWEN_LINEAGES
from zhuyin.datasets.wmt19.wmt19 import Filter


@dataclass(frozen=True)
class Config:
    """Read-only chain and bounded sample inspection options."""

    split: str
    samples: int
    translation_filter: Filter
    speech_filter: SpeechQualityProfile
    provider: str
    qwen_lineage: str | None
    translation_root: Path | None
    speech_root: Path | None
    status_only: bool


def main(argv: Sequence[str] | None = None) -> int:
    """Open and validate both WMT19 S2ST directions."""

    config = config_from_args(parse_args(argv))
    report = run(config)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def run(config: Config) -> dict[str, object]:
    """Return a JSON-compatible validation report for the configured chain."""

    raw_resource = translations(
        root=config.translation_root,
        split=config.split,
        filter=None,
    )
    filtered_resource = raw_resource.filter(config.translation_filter)
    directions: dict[str, object] = {}
    for direction in DIRECTIONS:
        directions[direction.branch_id] = _inspect_direction(
            direction,
            raw_resource.direction(
                source=direction.source_language,
                target=direction.target_language,
            ),
            filtered_resource.direction(
                source=direction.source_language,
                target=direction.target_language,
            ),
            config,
        )
    return {
        "chain": [
            "wmt19.translation",
            f"wmt19.translation.filter:{config.translation_filter.value}",
            f"wmt19.translation_speech:{config.provider}/{config.qwen_lineage}",
            f"wmt19.translation_speech.quality:{config.speech_filter.value}",
        ],
        "config": {
            "provider": config.provider,
            "qwen_lineage": config.qwen_lineage,
            "samples": config.samples,
            "speech_filter": config.speech_filter.value,
            "split": config.split,
            "status_only": config.status_only,
            "translation_filter": config.translation_filter.value,
        },
        "directions": directions,
        "ok": True,
    }


def _inspect_direction(
    direction: Direction,
    raw_translation: Any,
    filtered_translation: Any,
    config: Config,
) -> dict[str, object]:
    speech = raw_translation.synthesize(
        config.provider,
        root=config.speech_root,
        qwen_lineage=config.qwen_lineage,
    )
    filtered_speech = speech.quality(config.speech_filter)
    statuses = {
        "translation": status_value(raw_translation.status()),
        "translation_filter": status_value(filtered_translation.status()),
        "tts": status_value(speech.status()),
        "tts_filter": status_value(filtered_speech.selection_status()),
    }
    result: dict[str, object] = {
        "source": direction.source_language.value,
        "target": direction.target_language.value,
        "statuses": statuses,
    }
    if config.status_only:
        return result

    translation = raw_translation.load()
    selected_translation = filtered_translation.load()
    tts = speech.load()
    selected_tts = filtered_speech.load()
    try:
        translation_rows = _sample_rows(translation, config.samples)
        selected_translation_rows = _sample_rows(selected_translation, config.samples)
        tts_rows = _sample_rows(tts, config.samples)
        selected_tts_rows = _sample_rows(selected_tts, config.samples)
        if not translation_rows:
            raise RuntimeError(f"{direction.branch_id} has no readable translation samples.")
        if not tts_rows:
            raise RuntimeError(f"{direction.branch_id} has no readable TTS samples.")
        _validate_translation_rows(direction, translation_rows, direction.branch_id)
        _validate_translation_rows(
            direction,
            selected_translation_rows,
            f"{direction.branch_id} translation filter",
        )
        _validate_speech_rows(direction, tts_rows, direction.branch_id)
        _validate_speech_rows(
            direction,
            selected_tts_rows,
            f"{direction.branch_id} speech filter",
        )
        _validate_subset(
            len(translation),
            selected_translation_rows,
            f"{direction.branch_id} translation filter",
        )
        _validate_subset(len(tts), selected_tts_rows, f"{direction.branch_id} speech filter")
        _validate_text_alignment(translation, translation_rows, tts_rows, direction.branch_id)
        result["samples"] = {
            "translation": _report_rows(translation_rows, include_audio=False),
            "translation_filter": _report_rows(selected_translation_rows, include_audio=False),
            "tts": _report_rows(tts_rows, include_audio=True),
            "tts_filter": _report_rows(selected_tts_rows, include_audio=True),
        }
    finally:
        _close(selected_tts)
        _close(tts)
        _close(selected_translation)
        _close(translation)
    return result


def _report_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    include_audio: bool,
) -> list[dict[str, object]]:
    """Project internal rows to JSON-safe text and audio contract fields."""

    result: list[dict[str, object]] = []
    for row in rows:
        sample = _sample(row)
        value: dict[str, object] = {
            "global_index": row["global_index"],
            "index": row["index"],
            "sample_id": row["sample_id"],
            "source_text": _text(sample, Role.SOURCE, "report"),
            "target_text": _text(sample, Role.TARGET, "report"),
        }
        if include_audio:
            value["audio_views"] = {
                role.value: sorted(
                    view.value for view in _audio_item(sample, role, "report").views
                )
                for role in (Role.SOURCE, Role.TARGET)
            }
        result.append(value)
    return result


def _sample_rows(dataset: MapStyleABC, limit: int) -> list[dict[str, object]]:
    """Read at most ``limit`` rows and retain only stable validation fields."""

    indexed = cast(Any, dataset)
    count = min(len(indexed), limit)
    return [
        {
            "global_index": indexed.global_index(index),
            "index": index,
            "sample_id": indexed.sample_id(index),
            "sample": indexed[index],
        }
        for index in range(count)
    ]


def _validate_translation_rows(
    direction: Direction,
    rows: Sequence[Mapping[str, object]],
    label: str,
) -> None:
    for row in rows:
        sample = _sample(row)
        _text(sample, Role.SOURCE, label)
        _text(sample, Role.TARGET, label)
        source = _text(sample, direction.source_role, label)
        target = _text(sample, direction.target_role, label)
        if not source or not target:
            raise ValueError(f"{label} contains an empty {direction.branch_id} text pair.")


def _validate_speech_rows(
    direction: Direction,
    rows: Sequence[Mapping[str, object]],
    label: str,
) -> None:
    for row in rows:
        sample = _sample(row)
        _validate_translation_rows(direction, (row,), label)
        for role in (Role.SOURCE, Role.TARGET):
            item = _audio_item(sample, role, label)
            if AudioView.WAVEFORM not in item.views and AudioView.FILE not in item.views:
                raise ValueError(f"{label} sample has no readable {role.value} audio view.")


def _validate_subset(
    parent_size: int,
    child: Sequence[Mapping[str, object]],
    label: str,
) -> None:
    invalid = [
        (row["sample_id"], row["global_index"])
        for row in child
        if not isinstance(row["global_index"], int)
        or not 0 <= row["global_index"] < parent_size
    ]
    if invalid:
        raise ValueError(f"{label} is not a subset of its unfiltered view: {invalid!r}.")


def _validate_text_alignment(
    translation_dataset: MapStyleABC,
    translation: Sequence[Mapping[str, object]],
    tts: Sequence[Mapping[str, object]],
    branch_id: str,
) -> None:
    indexed = cast(Any, translation_dataset)
    text_by_id = {row["sample_id"]: row for row in translation}
    checked = 0
    for row in tts:
        translation_sample: Mapping[Any, Any] | None = None
        global_index = row["global_index"]
        if (
            isinstance(global_index, int)
            and 0 <= global_index < len(indexed)
            and indexed.sample_id(global_index) == row["sample_id"]
        ):
            value = indexed[global_index]
            if isinstance(value, Mapping):
                translation_sample = value
        if translation_sample is None:
            translation_row = text_by_id.get(row["sample_id"])
            if translation_row is None:
                continue
            translation_sample = _sample(translation_row)
        speech_sample = _sample(row)
        for role in (Role.SOURCE, Role.TARGET):
            if _text(translation_sample, role, branch_id) != _text(speech_sample, role, branch_id):
                raise ValueError(
                    f"{branch_id} TTS text does not align with translation at "
                    f"sample_id={row['sample_id']!r}."
                )
        checked += 1
    if tts and checked == 0:
        raise ValueError(f"{branch_id} TTS rows did not align with any translation sample ID.")


def _text(sample: Mapping[Any, Any], role: Role, label: str) -> str:
    item = sample.get((role, Modality.TEXT))
    if not isinstance(item, TextItem):
        raise TypeError(f"{label} sample has no {role.value} text item.")
    value = item.views.get(TextView.TEXT)
    if not isinstance(value, str):
        raise TypeError(f"{label} {role.value} text view is not a string.")
    return value


def _audio_item(sample: Mapping[Any, Any], role: Role, label: str) -> AudioItem:
    item = sample.get((role, Modality.AUDIO))
    if not isinstance(item, AudioItem):
        raise TypeError(f"{label} sample has no {role.value} audio item.")
    return item


def _sample(row: Mapping[str, object]) -> Mapping[Any, Any]:
    value = row.get("sample")
    if not isinstance(value, Mapping):
        raise TypeError("internal smoke row does not contain a sample mapping.")
    return value


def _close(value: object) -> None:
    close = getattr(value, "close", None)
    if callable(close):
        close()


def config_from_args(args: argparse.Namespace) -> Config:
    """Convert CLI arguments into the immutable smoke-test contract."""

    return Config(
        split=args.split,
        samples=args.samples,
        translation_filter=args.translation_filter,
        speech_filter=args.speech_filter,
        provider=args.provider,
        qwen_lineage=args.qwen_lineage,
        translation_root=args.translation_root,
        speech_root=args.speech_root,
        status_only=args.status_only,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse read-only chain inspection arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train")
    parser.add_argument("--samples", type=positive_int, default=2)
    parser.add_argument(
        "--translation-filter",
        type=Filter,
        choices=(Filter.DEFAULT, Filter.MODEL_V1, Filter.MODEL_V2),
        default=Filter.MODEL_V2,
    )
    parser.add_argument(
        "--speech-filter",
        type=SpeechQualityProfile,
        choices=tuple(SpeechQualityProfile),
        default=SpeechQualityProfile.GENERATED,
    )
    parser.add_argument("--provider", choices=("qwen",), default="qwen")
    parser.add_argument("--qwen-lineage", choices=QWEN_LINEAGES, default="cycle_v3")
    parser.add_argument("--translation-root", type=Path)
    parser.add_argument("--speech-root", type=Path)
    parser.add_argument("--status-only", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
