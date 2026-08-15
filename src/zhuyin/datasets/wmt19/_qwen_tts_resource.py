"""Own private physical resources for the WMT19 Qwen speaker grid."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike, environ
from pathlib import Path
from typing import Any, Literal, cast

from anydataset.types import AudioView, Role

from zhuyin.datasets.wmt19._qwen_translation_speech import qwen_speech_provider_id
from zhuyin.env import datasets_home

SPEAKER_GRID_MANIFEST_NAME = "speaker_grid_manifest.jsonl"
SPEAKER_GRID_SUMMARY_MANIFEST_NAME = "speaker_grid_manifest.json"
SPEAKER_GRID_DEFAULT_SPLIT = "train"
SPEAKER_GRID_DEFAULT_OFFSET = 0
SPEAKER_GRID_DEFAULT_LIMIT = 10_000
SPEAKER_GRID_DEFAULT_VARIANT = "train_0_10000"
QWEN_TTS_RESOURCE_DIR = Path("wmt19") / "qwen_tts"
QWEN_TRANSLATION_SPEECH_LINEAGES = ("cycle_v1", "random_v2", "cycle_v2", "cycle_v3")
DEFAULT_QWEN_TRANSLATION_SPEECH_LINEAGE = "cycle_v3"
QWEN_TRANSLATION_SPEECH_LINEAGE_ENV = "WMT19_QWEN_SPEECH_LINEAGE"
SPEAKER_GRID_V2_PROVIDER_ID = qwen_speech_provider_id(
    prefix="qwen-tts-speaker-grid-opus-v2",
    adapter="workspace-wmt19-qwen-speaker-grid-v2",
)
_LEGACY_FIELDS = frozenset({"flat_index", "source_index", "role", "speaker_id"})
_FIELDS = _LEGACY_FIELDS | {"sample_id"}


@dataclass(frozen=True)
class SpeakerGridResource:
    """Relative path contract for one physical speaker-grid store."""

    name: str
    relative_dir: Path
    audio_view: AudioView


@dataclass(frozen=True)
class SpeakerGridRow:
    """One WMT19 text row in a text-major flat speaker-grid manifest."""

    source_index: int
    role: Role
    sample_id: str | None = None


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
    selected_input: bool
    engine: Literal["torch", "vllm_omni"]
    batch_size: int


_WAVEFORM_RESOURCE = SpeakerGridResource(
    name="waveform",
    relative_dir=Path("speaker_grid") / "waveform",
    audio_view=AudioView.WAVEFORM,
)
_TOKENIZER_RESOURCES = {
    name: SpeakerGridResource(
        name=name,
        relative_dir=Path("speaker_grid") / "tokenizer" / name,
        audio_view=AudioView(name),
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
        selected_input=False,
        engine="torch",
        batch_size=32,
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
        selected_input=False,
        engine="torch",
        batch_size=32,
    ),
    "cycle_v2": TranslationSpeechResource(
        lineage="cycle_v2",
        relative_dir=(
            QWEN_TTS_RESOURCE_DIR
            / "machine_translation"
            / "qwen3-0.6b-model-v2-selection-v1"
        ),
        dataset_id="wmt19-qwen-translation-speech-v3",
        input_schema="workspace-wmt19-translation-speech-input-v3",
        input_prefix="wmt19-translation-speech-v3",
        speaker_mode="cycle",
        speaker_identity_mode="pair-cycle",
        speaker_seeded=False,
        selected_input=True,
        engine="torch",
        batch_size=32,
    ),
    "cycle_v3": TranslationSpeechResource(
        lineage="cycle_v3",
        relative_dir=(
            QWEN_TTS_RESOURCE_DIR
            / "machine_translation"
            / "qwen3-0.6b-model-v2-selection-v1-vllm-omni-v1"
        ),
        dataset_id="wmt19-qwen-translation-speech-v4",
        input_schema="workspace-wmt19-translation-speech-input-v4",
        input_prefix="wmt19-translation-speech-v4",
        speaker_mode="cycle",
        speaker_identity_mode="pair-cycle",
        speaker_seeded=False,
        selected_input=True,
        engine="vllm_omni",
        batch_size=4,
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


def published_speaker_grid_variant(
    *,
    split: str = SPEAKER_GRID_DEFAULT_SPLIT,
    source_filter: str | None = "default",
    offset: int = SPEAKER_GRID_DEFAULT_OFFSET,
    limit: int = SPEAKER_GRID_DEFAULT_LIMIT,
    roles: tuple[Role | str, ...] = (Role.SOURCE, Role.TARGET),
    speaker_ids: tuple[str, ...] = ("vivian", "ryan"),
    provider_id: str = SPEAKER_GRID_V2_PROVIDER_ID,
) -> str:
    """Return the versioned path shared by waveform and derived grid jobs."""

    base = speaker_grid_variant(split=split, offset=offset, limit=limit)
    payload = {
        "source_filter": source_filter,
        "roles": [Role(role).value for role in roles],
        "speaker_ids": [
            _non_empty_value(speaker_id, name="speaker_id") for speaker_id in speaker_ids
        ],
        "provider_id": _non_empty_value(provider_id, name="provider_id"),
        "output": AudioView.FILE.value,
    }
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    return f"{base}_v2_{digest[:12]}"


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
    selected = environ.get(QWEN_TRANSLATION_SPEECH_LINEAGE_ENV)
    if selected is None:
        return DEFAULT_QWEN_TRANSLATION_SPEECH_LINEAGE
    if not selected:
        raise ValueError(f"{QWEN_TRANSLATION_SPEECH_LINEAGE_ENV} must not be empty.")
    return selected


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
    return (
        speaker_grid_datasets_root()
        / resource.relative_dir
        / _non_empty_value(
            variant,
            name="variant",
        )
    )


def speaker_grid_manifest_path(root: str | PathLike[str]) -> Path:
    """Return the strict JSONL speaker-grid manifest path under one store."""

    return Path(root).expanduser() / SPEAKER_GRID_MANIFEST_NAME


def speaker_grid_summary_manifest_path(root: str | PathLike[str]) -> Path:
    """Return the human-readable speaker-grid summary manifest path."""

    return Path(root).expanduser() / SPEAKER_GRID_SUMMARY_MANIFEST_NAME


def load_speaker_grid_manifest(
    root: Path,
) -> tuple[tuple[str, ...], tuple[SpeakerGridRow, ...]]:
    path = speaker_grid_manifest_path(root)
    if not path.is_file():
        raise FileNotFoundError(f"Qwen TTS speaker-grid manifest does not exist: {path}.")
    payload = path.read_bytes()
    entries = tuple(
        _entry(value, flat_index=index, path=path)
        for index, value in enumerate(_lines(path, payload))
    )
    if not entries:
        raise ValueError(f"Qwen TTS speaker-grid manifest is empty: {path}.")
    _validate_summary(root, payload, len(entries))

    first = entries[0]
    speaker_ids: list[str] = []
    for entry in entries:
        if (entry.source_index, entry.role) != (first.source_index, first.role):
            break
        speaker_ids.append(entry.speaker_id)
    speakers = tuple(speaker_ids)
    if len(set(speakers)) != len(speakers):
        raise ValueError("the first speaker-grid manifest row has duplicate speaker ids.")
    if len(entries) % len(speakers) != 0:
        raise ValueError("speaker-grid manifest entry count must be divisible by speaker count.")

    rows: list[SpeakerGridRow] = []
    row_keys: set[tuple[int, Role]] = set()
    for text_index, start in enumerate(range(0, len(entries), len(speakers))):
        group = entries[start : start + len(speakers)]
        first_entry = group[0]
        source_index = first_entry.source_index
        role = first_entry.role
        key = (source_index, role)
        if key in row_keys:
            raise ValueError(
                f"speaker-grid manifest repeats row {key!r} at text index {text_index}."
            )
        row_keys.add(key)
        if any((entry.source_index, entry.role) != key for entry in group):
            raise ValueError(
                f"speaker-grid manifest text row {text_index} mixes source indices or roles."
            )
        actual_speakers = tuple(entry.speaker_id for entry in group)
        if actual_speakers != speakers:
            raise ValueError(
                f"speaker-grid manifest text row {text_index} has speakers "
                f"{actual_speakers!r}; expected {speakers!r}."
            )
        sample_ids = {entry.sample_id for entry in group}
        if len(sample_ids) != 1:
            raise ValueError(f"speaker-grid manifest text row {text_index} mixes sample ids.")
        rows.append(
            SpeakerGridRow(
                source_index=source_index,
                role=role,
                sample_id=sample_ids.pop(),
            )
        )
    return speakers, tuple(rows)


@dataclass(frozen=True)
class _SpeakerGridCell:
    source_index: int
    role: Role
    speaker_id: str
    sample_id: str | None


def _lines(path: Path, payload: bytes) -> tuple[Any, ...]:
    values: list[Any] = []
    try:
        lines = payload.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError(f"speaker-grid manifest is not valid UTF-8: {path}.") from error
    for line_number, line in enumerate(lines, start=1):
        try:
            values.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid JSON in {path} at line {line_number}: {error.msg}."
            ) from error
    return tuple(values)


def _validate_summary(root: Path, payload: bytes, entry_count: int) -> None:
    path = speaker_grid_summary_manifest_path(root)
    if not path.is_file():
        return
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid Qwen TTS speaker-grid summary manifest: {path}.") from error
    if not isinstance(value, Mapping):
        raise TypeError(f"Qwen TTS speaker-grid summary must be a JSON object: {path}.")
    if value.get("schema") != "workspace-wmt19-qwen-speaker-grid-manifest-v2":
        return
    digest = value.get("manifest_sha256")
    if not isinstance(digest, str) or not digest:
        raise ValueError(f"Qwen TTS speaker-grid v2 summary is missing manifest_sha256: {path}.")
    actual_digest = hashlib.sha256(payload).hexdigest()
    if digest != actual_digest:
        raise ValueError(
            "Qwen TTS speaker-grid manifest digest does not match its summary; "
            "the sidecar publication is incomplete."
        )
    if value.get("flat_sample_count") != entry_count:
        raise ValueError(
            "Qwen TTS speaker-grid summary flat_sample_count does not match the JSONL manifest."
        )


def _entry(
    value: object,
    *,
    flat_index: int,
    path: Path,
) -> _SpeakerGridCell:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} line {flat_index + 1} must be a JSON object.")
    entry = cast(Mapping[object, object], value)
    fields = frozenset(entry)
    if fields not in {_LEGACY_FIELDS, _FIELDS}:
        raise ValueError(
            f"{path} line {flat_index + 1} must contain exactly "
            f"{sorted(_LEGACY_FIELDS)!r} or {sorted(_FIELDS)!r}."
        )
    actual_flat_index = _integer(entry["flat_index"], name="flat_index")
    if actual_flat_index != flat_index:
        raise ValueError(
            f"{path} line {flat_index + 1} has flat_index {actual_flat_index}; "
            f"expected {flat_index}."
        )
    return _SpeakerGridCell(
        source_index=_integer(entry["source_index"], name="source_index"),
        role=_role(entry["role"]),
        speaker_id=_string(entry["speaker_id"], name="speaker_id"),
        sample_id=(
            None if "sample_id" not in entry else _string(entry["sample_id"], name="sample_id")
        ),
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
    "SpeakerGridRow",
    "TranslationSpeechResource",
    "load_speaker_grid_manifest",
    "published_speaker_grid_variant",
    "speaker_grid_datasets_root",
    "speaker_grid_manifest_path",
    "qwen_tts_datasets_home",
    "speaker_grid_resource",
    "speaker_grid_root",
    "speaker_grid_summary_manifest_path",
    "speaker_grid_variant",
    "translation_speech_resource",
]
