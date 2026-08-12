"""Schema-v1 selectors, summaries, fields, and bounded audio previews."""

from __future__ import annotations

import base64
import wave
from collections.abc import Mapping, Sequence, Set
from dataclasses import fields, is_dataclass
from enum import Enum
from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import Any, TypedDict, cast

from ._catalog import Selection, opened

_MAX_SUMMARY_ITEMS = 12
_MAX_AUDIO_SECONDS = 15.0
_MAX_AUDIO_BYTES = 5 * 1024 * 1024


class PreviewField(TypedDict, total=False):
    """One stable schema-v1 flattened preview field."""

    path: str
    type: str
    value: object
    shape: list[int]
    dtype: str
    device: str
    length: int
    truncated: bool


class AudioMedia(TypedDict):
    """Bounded schema-v1 playable audio payload."""

    mime_type: str
    encoding: str
    data: str
    sample_rate: int
    channels: int
    frames: int
    duration_seconds: float
    shape: list[int]
    source_shape: list[int]
    dtype: str
    preview_frames: int
    preview_duration_seconds: float
    truncated: bool


def _preview_fields(
    value: object,
    *,
    excluded: Set[str] | None = None,
) -> list[PreviewField]:
    result: list[PreviewField] = []
    _flatten_preview(value, path="", excluded=frozenset(excluded or ()), result=result)
    return result


def _flatten_preview(
    value: object,
    *,
    path: str,
    excluded: frozenset[str],
    result: list[PreviewField],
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
    leaf: PreviewField = {"path": path, "type": _preview_type(value)}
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
    owned: object | None = None
    audio_format: str | None = None
    if isinstance(payload, FileBytes):
        owned = payload.open()
        source = owned
        audio_format = payload.suffix.removeprefix(".")
    elif isinstance(payload, (bytes, bytearray, memoryview)):
        owned = BytesIO(bytes(payload))
        source = owned
    elif isinstance(payload, (str, PathLike)):
        path = Path(cast(str | PathLike[str], payload)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"audio file does not exist: {path}")
        source = str(path)
    else:
        raise TypeError("AudioView.FILE must contain FileBytes, bytes, or a file path.")

    options: dict[str, object] = {"channels_first": True}
    if audio_format is not None:
        options["format"] = audio_format

    def load() -> tuple[object, int]:
        try:
            waveform, sample_rate = _torchaudio().load(source, **options)
        except Exception as error:
            raise ValueError("failed to decode AudioView.FILE for preview.") from error
        return waveform, int(sample_rate)

    if owned is None:
        return load()
    with opened(owned):
        return load()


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


def _audio_media(waveform: object, sample_rate: int) -> AudioMedia:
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
            {"value": str(_enum_value(value)), "label": str(_enum_value(value))} for value in values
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
