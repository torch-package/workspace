"""Own physical resources for ``zhuyin.datasets.wmt19.qwen_tts``."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike, environ
from pathlib import Path
from typing import Any, Literal, cast

from anydataset.dataset.speaker import SpeakerAudioRow
from anydataset.types import Role

from zhuyin.env import Location, datasets_home, location

SPEAKER_GRID_MANIFEST_NAME = "speaker_grid_manifest.jsonl"
SPEAKER_GRID_SUMMARY_MANIFEST_NAME = "speaker_grid_manifest.json"
SPEAKER_GRID_DEFAULT_SPLIT = "train"
SPEAKER_GRID_DEFAULT_OFFSET = 0
SPEAKER_GRID_DEFAULT_LIMIT = 10_000
SPEAKER_GRID_DEFAULT_VARIANT = "train_0_10000"
QWEN_TTS_RESOURCE_DIR = Path("wmt19") / "qwen_tts"
QWEN_TRANSLATION_SPEECH_LINEAGES = ("cycle_v1", "random_v2")
_FIELDS = frozenset({"flat_index", "source_index", "role", "speaker_id"})


@dataclass(frozen=True)
class SpeakerGridResource:
    """Relative path contract for one physical speaker-grid store."""

    name: str
    relative_dir: Path


@dataclass(frozen=True)
class TranslationSpeechResource:
    """Logical identity and physical path for one Qwen speech lineage."""

    lineage: str
    relative_dir: Path
    dataset_id: str
    input_schema: str
    input_prefix: str
    speaker_mode: Literal["cycle", "random"]
    speaker_identity_mode: str
    speaker_seeded: bool


_WAVEFORM_RESOURCE = SpeakerGridResource(
    name="waveform",
    relative_dir=Path("speaker_grid") / "waveform",
)
_TOKENIZER_RESOURCES = {
    name: SpeakerGridResource(
        name=name,
        relative_dir=Path("speaker_grid") / "tokenizer" / name,
    )
    for name in ("bicodec", "glm4", "longcat")
}
_TRANSLATION_SPEECH_RESOURCES = {
    "cycle_v1": TranslationSpeechResource(
        lineage="cycle_v1",
        relative_dir=QWEN_TTS_RESOURCE_DIR / "machine_translation" / "qwen3-0.6b",
        dataset_id="wmt19-qwen-translation-speech-v1",
        input_schema="workspace-wmt19-translation-speech-input-v1",
        input_prefix="wmt19-translation-speech-v1",
        speaker_mode="cycle",
        speaker_identity_mode="pair-cycle",
        speaker_seeded=False,
    ),
    "random_v2": TranslationSpeechResource(
        lineage="random_v2",
        relative_dir=(
            QWEN_TTS_RESOURCE_DIR / "machine_translation" / "qwen3-0.6b-random-speaker-v1"
        ),
        dataset_id="wmt19-qwen-translation-speech-v2",
        input_schema="workspace-wmt19-translation-speech-input-v2",
        input_prefix="wmt19-translation-speech-v2",
        speaker_mode="random",
        speaker_identity_mode="pair-random-v1",
        speaker_seeded=True,
    ),
}


def speaker_grid_resource(tokenizer: str | None = None) -> SpeakerGridResource:
    """Return the resource contract for the waveform store or one tokenizer view."""

    if tokenizer is None:
        return _WAVEFORM_RESOURCE
    try:
        return _TOKENIZER_RESOURCES[tokenizer]
    except KeyError as error:
        expected = ", ".join(sorted(_TOKENIZER_RESOURCES))
        raise ValueError(
            f"unsupported Qwen TTS speaker-grid tokenizer {tokenizer!r}; expected one of: "
            f"{expected}."
        ) from error


def speaker_grid_variant(
    *,
    split: str = SPEAKER_GRID_DEFAULT_SPLIT,
    offset: int = SPEAKER_GRID_DEFAULT_OFFSET,
    limit: int = SPEAKER_GRID_DEFAULT_LIMIT,
) -> str:
    """Return the standard speaker-grid variant name for a source slice."""

    return (
        f"{_non_empty_value(split, name='split')}_"
        f"{_non_negative_int(offset, name='offset')}_"
        f"{_positive_int(limit, name='limit')}"
    )


def qwen_tts_datasets_home() -> Path:
    """Resolve the datasets home shared by Qwen translation and speech assets."""

    configured = environ.get("QWEN_TTS_DATASETS_HOME")
    if configured is not None:
        if not configured:
            raise ValueError("QWEN_TTS_DATASETS_HOME must not be empty when set.")
        return Path(configured).expanduser()
    return datasets_home()


def translation_speech_resource(
    lineage: str | None = None,
) -> TranslationSpeechResource:
    """Resolve one Qwen speech lineage without inspecting a physical root."""

    selected = _default_translation_speech_lineage() if lineage is None else lineage
    if not isinstance(selected, str):
        raise TypeError("Qwen translation speech lineage must be a string or None.")
    try:
        return _TRANSLATION_SPEECH_RESOURCES[selected]
    except KeyError as error:
        expected = ", ".join(QWEN_TRANSLATION_SPEECH_LINEAGES)
        raise ValueError(
            f"unsupported Qwen translation speech lineage {selected!r}; "
            f"expected one of: {expected}."
        ) from error


def _default_translation_speech_lineage() -> str:
    if location() is Location.FUDAN:
        return "cycle_v1"
    return "random_v2"


def speaker_grid_datasets_root() -> Path:
    """Resolve the canonical ``wmt19/qwen_tts`` datasets root."""

    return qwen_tts_datasets_home() / QWEN_TTS_RESOURCE_DIR


def speaker_grid_root(
    root: str | PathLike[str] | None = None,
    *,
    tokenizer: str | None = None,
    variant: str = SPEAKER_GRID_DEFAULT_VARIANT,
) -> Path:
    """Resolve the physical root for a waveform or tokenizer speaker-grid store."""

    if root is not None:
        return Path(root).expanduser()
    resource = speaker_grid_resource(tokenizer)
    return speaker_grid_datasets_root() / resource.relative_dir / _non_empty_value(
        variant,
        name="variant",
    )


def speaker_grid_manifest_path(root: str | PathLike[str]) -> Path:
    """Return the strict JSONL speaker-grid manifest path under one store."""

    return Path(root).expanduser() / SPEAKER_GRID_MANIFEST_NAME


def speaker_grid_summary_manifest_path(root: str | PathLike[str]) -> Path:
    """Return the human-readable speaker-grid summary manifest path."""

    return Path(root).expanduser() / SPEAKER_GRID_SUMMARY_MANIFEST_NAME


def copy_speaker_grid_manifest(input_root: Path, output_root: Path) -> None:
    """Copy the speaker-grid manifest and validate the destination contract."""

    source = speaker_grid_manifest_path(input_root)
    target = speaker_grid_manifest_path(output_root)
    payload = source.read_bytes()
    if target.exists() and target.read_bytes() != payload:
        raise ValueError(
            f"tokenizer grid manifest differs from source grid manifest: {target}."
        )
    if not target.exists():
        target.write_bytes(payload)
    load_speaker_grid_manifest(output_root)


def load_speaker_grid_manifest(
    root: Path,
) -> tuple[tuple[str, ...], tuple[SpeakerAudioRow, ...]]:
    path = speaker_grid_manifest_path(root)
    if not path.is_file():
        raise FileNotFoundError(f"Qwen TTS speaker-grid manifest does not exist: {path}.")
    entries = tuple(
        _entry(value, flat_index=index, path=path)
        for index, value in enumerate(_lines(path))
    )
    if not entries:
        raise ValueError(f"Qwen TTS speaker-grid manifest is empty: {path}.")

    first_source, first_role, _ = entries[0]
    speaker_ids: list[str] = []
    for source_index, role, speaker_id in entries:
        if (source_index, role) != (first_source, first_role):
            break
        speaker_ids.append(speaker_id)
    speakers = tuple(speaker_ids)
    if len(set(speakers)) != len(speakers):
        raise ValueError("the first speaker-grid manifest row has duplicate speaker ids.")
    if len(entries) % len(speakers) != 0:
        raise ValueError(
            "speaker-grid manifest entry count must be divisible by speaker count."
        )

    rows: list[SpeakerAudioRow] = []
    row_keys: set[tuple[int, Role]] = set()
    for text_index, start in enumerate(range(0, len(entries), len(speakers))):
        group = entries[start : start + len(speakers)]
        source_index, role, _ = group[0]
        key = (source_index, role)
        if key in row_keys:
            raise ValueError(
                f"speaker-grid manifest repeats row {key!r} at text index {text_index}."
            )
        row_keys.add(key)
        if any((entry[0], entry[1]) != key for entry in group):
            raise ValueError(
                f"speaker-grid manifest text row {text_index} mixes source indices or roles."
            )
        actual_speakers = tuple(entry[2] for entry in group)
        if actual_speakers != speakers:
            raise ValueError(
                f"speaker-grid manifest text row {text_index} has speakers "
                f"{actual_speakers!r}; expected {speakers!r}."
            )
        rows.append(SpeakerAudioRow(source_index=source_index, role=role))
    return speakers, tuple(rows)


def _lines(path: Path) -> tuple[Any, ...]:
    values: list[Any] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                values.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON in {path} at line {line_number}: {error.msg}."
                ) from error
    return tuple(values)


def _entry(
    value: object,
    *,
    flat_index: int,
    path: Path,
) -> tuple[int, Role, str]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} line {flat_index + 1} must be a JSON object.")
    entry = cast(Mapping[object, object], value)
    if frozenset(entry) != _FIELDS:
        raise ValueError(
            f"{path} line {flat_index + 1} must contain exactly {sorted(_FIELDS)!r}."
        )
    actual_flat_index = _integer(entry["flat_index"], name="flat_index")
    if actual_flat_index != flat_index:
        raise ValueError(
            f"{path} line {flat_index + 1} has flat_index {actual_flat_index}; "
            f"expected {flat_index}."
        )
    return (
        _integer(entry["source_index"], name="source_index"),
        _role(entry["role"]),
        _string(entry["speaker_id"], name="speaker_id"),
    )


def _integer(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"speaker-grid manifest {name} must be an integer.")
    if value < 0:
        raise ValueError(f"speaker-grid manifest {name} must be non-negative.")
    return value


def _role(value: object) -> Role:
    role_name = _string(value, name="role")
    try:
        return Role(role_name)
    except ValueError as error:
        raise ValueError(f"unknown role in speaker-grid manifest: {role_name!r}.") from error


def _string(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"speaker-grid manifest {name} must be a non-empty string.")
    return value


def _non_empty_value(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"speaker-grid {name} must be a non-empty string.")
    return value


def _non_negative_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"speaker-grid {name} must be a non-negative integer.")
    return value


def _positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"speaker-grid {name} must be a positive integer.")
    return value


__all__ = [
    "QWEN_TTS_RESOURCE_DIR",
    "QWEN_TRANSLATION_SPEECH_LINEAGES",
    "SPEAKER_GRID_DEFAULT_LIMIT",
    "SPEAKER_GRID_DEFAULT_OFFSET",
    "SPEAKER_GRID_DEFAULT_SPLIT",
    "SPEAKER_GRID_DEFAULT_VARIANT",
    "SPEAKER_GRID_MANIFEST_NAME",
    "SPEAKER_GRID_SUMMARY_MANIFEST_NAME",
    "SpeakerGridResource",
    "TranslationSpeechResource",
    "copy_speaker_grid_manifest",
    "load_speaker_grid_manifest",
    "speaker_grid_datasets_root",
    "speaker_grid_manifest_path",
    "qwen_tts_datasets_home",
    "speaker_grid_resource",
    "speaker_grid_root",
    "speaker_grid_summary_manifest_path",
    "speaker_grid_variant",
    "translation_speech_resource",
]
