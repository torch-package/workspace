"""Read the row and speaker axes of a prepared Qwen TTS role-speaker grid."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from anydataset.dataset.speaker import SpeakerAudioRow
from anydataset.types import Role

ROLE_SPEAKER_MANIFEST_NAME = "role_speaker_manifest.jsonl"
_FIELDS = frozenset({"flat_index", "source_index", "role", "speaker_id"})


def load_role_speaker_grid(
    root: Path,
) -> tuple[tuple[str, ...], tuple[SpeakerAudioRow, ...]]:
    path = root / ROLE_SPEAKER_MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"Qwen TTS role-speaker manifest does not exist: {path}.")
    entries = tuple(
        _entry(value, flat_index=index, path=path)
        for index, value in enumerate(_lines(path))
    )
    if not entries:
        raise ValueError(f"Qwen TTS role-speaker manifest is empty: {path}.")

    first_source, first_role, _ = entries[0]
    speaker_ids: list[str] = []
    for source_index, role, speaker_id in entries:
        if (source_index, role) != (first_source, first_role):
            break
        speaker_ids.append(speaker_id)
    speakers = tuple(speaker_ids)
    if len(set(speakers)) != len(speakers):
        raise ValueError("the first role-speaker manifest row has duplicate speaker ids.")
    if len(entries) % len(speakers) != 0:
        raise ValueError(
            "role-speaker manifest entry count must be divisible by speaker count."
        )

    rows: list[SpeakerAudioRow] = []
    row_keys: set[tuple[int, Role]] = set()
    for text_index, start in enumerate(range(0, len(entries), len(speakers))):
        group = entries[start : start + len(speakers)]
        source_index, role, _ = group[0]
        key = (source_index, role)
        if key in row_keys:
            raise ValueError(
                f"role-speaker manifest repeats row {key!r} at text index {text_index}."
            )
        row_keys.add(key)
        if any((entry[0], entry[1]) != key for entry in group):
            raise ValueError(
                f"role-speaker manifest text row {text_index} mixes source indices or roles."
            )
        actual_speakers = tuple(entry[2] for entry in group)
        if actual_speakers != speakers:
            raise ValueError(
                f"role-speaker manifest text row {text_index} has speakers "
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
        raise TypeError(f"role-speaker manifest {name} must be an integer.")
    if value < 0:
        raise ValueError(f"role-speaker manifest {name} must be non-negative.")
    return value


def _role(value: object) -> Role:
    role_name = _string(value, name="role")
    try:
        return Role(role_name)
    except ValueError as error:
        raise ValueError(f"unknown role in role-speaker manifest: {role_name!r}.") from error


def _string(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"role-speaker manifest {name} must be a non-empty string.")
    return value
