"""Load the model backends used by the synthetic S2ST producers.

This module is deliberately dependency-light at import time.  Translation,
Qwen TTS, and MOSS TTS run in independently provisioned producer processes, so
their optional runtimes are imported only by the corresponding loader.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from anytrain.translation import UniversalTranslator
    from anytrain.tts import TTSBackend

QWEN_TRANSLATOR_RUNTIME = "qwen3-transformers"
QWEN_TTS_RUNTIME = "qwen3-tts"
MOSS_TTS_RUNTIME = "moss-tts-transformers5"

SPEAKER_VOICE_MODE = "speaker"
REFERENCE_VOICE_MODE = "reference"

_TRANSLATOR_RUNTIMES = frozenset((QWEN_TRANSLATOR_RUNTIME,))
_TTS_RUNTIMES = frozenset((QWEN_TTS_RUNTIME, MOSS_TTS_RUNTIME))
_QWEN_TRANSLATOR_RESERVED = frozenset(
    (
        "attn_implementation",
        "device",
        "device_map",
        "dtype",
        "generate_kwargs",
        "max_new_tokens",
        "model",
        "revision",
        "torch_dtype",
    )
)
_QWEN_TTS_RESERVED = frozenset(
    (
        "attn_implementation",
        "device",
        "device_map",
        "dtype",
        "instruct",
        "language",
        "model",
        "revision",
        "runtime_kwargs",
        "sample_rate",
        "speaker",
        "torch_dtype",
    )
)
_MOSS_TTS_RESERVED = frozenset(
    (
        "attn_implementation",
        "cache_dir",
        "codec_model",
        "codec_revision",
        "device",
        "device_map",
        "dtype",
        "language",
        "local_files_only",
        "max_new_tokens",
        "model",
        "revision",
        "runtime_kwargs",
        "sample_rate",
        "torch_dtype",
        "trust_remote_code",
    )
)


def load_translator(
    profile: Mapping[str, object],
    device: str,
) -> UniversalTranslator:
    """Load one universal translator on one producer-local device."""

    values = _profile(profile, "translator")
    runtime = _required_string(values, "runtime", "translator")
    if runtime != QWEN_TRANSLATOR_RUNTIME:
        raise _unsupported_runtime("translator", runtime, _TRANSLATOR_RUNTIMES)

    from anytrain.translation.qwen import QwenTranslator

    load_kwargs = _kwargs(values, "load_kwargs", "translator")
    _reject_reserved(load_kwargs, _QWEN_TRANSLATOR_RESERVED, "translator load_kwargs")
    load_kwargs["dtype"] = _bfloat16(values, "translator")
    attention = _optional_string(values, "attn_implementation", "translator")
    if attention is not None:
        load_kwargs["attn_implementation"] = attention

    generate_kwargs = _kwargs(values, "generate_kwargs", "translator")
    if "max_new_tokens" in generate_kwargs:
        raise ValueError(
            "translator generate_kwargs must not contain max_new_tokens; "
            "use the profile field instead."
        )
    loader = cast(Any, QwenTranslator.from_pretrained)
    return loader(
        _required_string(values, "model", "translator"),
        revision=_required_string(values, "revision", "translator"),
        device=_device(device),
        max_new_tokens=_positive_int(values, "max_new_tokens", "translator", 256),
        generate_kwargs=generate_kwargs,
        **load_kwargs,
    )


def load_tts(
    profile: Mapping[str, object],
    device: str,
    *,
    speaker_ids: Sequence[str] | None = None,
) -> TTSBackend:
    """Load one TTS backend and preflight its configured voice condition."""

    values = _profile(profile, "TTS")
    runtime = _required_string(values, "runtime", "TTS")
    if runtime == QWEN_TTS_RUNTIME:
        backend = _load_qwen_tts(values, _device(device))
    elif runtime == MOSS_TTS_RUNTIME:
        backend = _load_moss_tts(values, _device(device))
    else:
        raise _unsupported_runtime("TTS", runtime, _TTS_RUNTIMES)
    _validate_voice_mode(values, backend, speaker_ids=speaker_ids)
    return backend


def _load_qwen_tts(profile: Mapping[str, object], device: str) -> Any:
    from anytrain.tts.qwen import QwenCustomVoiceTTS

    load_kwargs = _kwargs(profile, "load_kwargs", "Qwen TTS")
    _reject_reserved(load_kwargs, _QWEN_TTS_RESERVED, "Qwen TTS load_kwargs")
    load_kwargs.update(
        {
            "device_map": device,
            "dtype": _bfloat16(profile, "Qwen TTS"),
            "revision": _required_string(profile, "revision", "Qwen TTS"),
        }
    )
    attention = _optional_string(profile, "attn_implementation", "Qwen TTS")
    if attention is not None:
        load_kwargs["attn_implementation"] = attention

    options: dict[str, object] = {
        "runtime_kwargs": _kwargs(profile, "runtime_kwargs", "Qwen TTS"),
    }
    _copy_optional_positive_int(profile, options, "sample_rate", "Qwen TTS")
    _copy_optional_string(profile, options, "language", "Qwen TTS")
    _copy_optional_string(profile, options, "instruct", "Qwen TTS")
    loader = cast(Any, QwenCustomVoiceTTS.from_pretrained)
    return loader(
        _required_string(profile, "model", "Qwen TTS"),
        **options,
        **load_kwargs,
    )


def _load_moss_tts(profile: Mapping[str, object], device: str) -> Any:
    from anytrain.tts.moss import MossTTS

    load_kwargs = _kwargs(profile, "load_kwargs", "MOSS TTS")
    _reject_reserved(load_kwargs, _MOSS_TTS_RESERVED, "MOSS TTS load_kwargs")
    load_kwargs["dtype"] = _bfloat16(profile, "MOSS TTS")
    attention = _optional_string(profile, "attn_implementation", "MOSS TTS")
    if attention is not None:
        load_kwargs["attn_implementation"] = attention

    runtime_kwargs = _kwargs(profile, "runtime_kwargs", "MOSS TTS")
    if "max_new_tokens" in runtime_kwargs:
        raise ValueError(
            "MOSS TTS runtime_kwargs must not contain max_new_tokens; "
            "use the profile field instead."
        )
    runtime_kwargs["max_new_tokens"] = _positive_int(
        profile,
        "max_new_tokens",
        "MOSS TTS",
        128,
    )
    local_files_only = _boolean(
        profile.get("local_files_only", True),
        "MOSS TTS local_files_only",
    )
    options: dict[str, object] = {
        "codec_model": _snapshot_source(
            _required_string(profile, "codec_model", "MOSS TTS"),
            _required_string(profile, "codec_revision", "MOSS TTS"),
            local_files_only=local_files_only,
        ),
        "device": device,
        "local_files_only": local_files_only,
        "revision": None,
        "runtime_kwargs": runtime_kwargs,
        "trust_remote_code": _boolean(
            profile.get("trust_remote_code", True),
            "MOSS TTS trust_remote_code",
        ),
    }
    _copy_optional_positive_int(profile, options, "sample_rate", "MOSS TTS")
    _copy_optional_string(profile, options, "language", "MOSS TTS")
    loader = cast(Any, MossTTS.from_pretrained)
    return loader(
        _snapshot_source(
            _required_string(profile, "model", "MOSS TTS"),
            _required_string(profile, "revision", "MOSS TTS"),
            local_files_only=local_files_only,
        ),
        **options,
        **load_kwargs,
    )


def _validate_voice_mode(
    profile: Mapping[str, object],
    backend: Any,
    *,
    speaker_ids: Sequence[str] | None,
) -> None:
    from anytrain.tts import TTSVoiceMode

    declared = _required_string(profile, "voice_mode", "TTS")
    expected_modes = {
        SPEAKER_VOICE_MODE: TTSVoiceMode.SPEAKER_ID,
        REFERENCE_VOICE_MODE: TTSVoiceMode.REFERENCE_AUDIO,
    }
    try:
        expected = expected_modes[declared]
    except KeyError as error:
        available = ", ".join(sorted(expected_modes))
        raise ValueError(
            f"unsupported TTS voice_mode {declared!r}; available: {available}."
        ) from error
    capabilities = backend.capabilities
    if not capabilities.supports(expected):
        names = ", ".join(sorted(mode.value for mode in capabilities.voice_modes)) or "none"
        raise ValueError(
            f"TTS profile voice_mode {declared!r} is not supported by "
            f"backend capabilities: {names}."
        )
    if expected is not TTSVoiceMode.SPEAKER_ID or speaker_ids is None:
        return
    unsupported = capabilities.unsupported_speaker_ids(speaker_ids)
    if unsupported is None:
        raise RuntimeError(
            "S2ST speaker_list requires the TTS backend to enumerate supported "
            "speaker ids before generation."
        )
    if unsupported:
        supported = capabilities.speaker_ids
        if supported is None:
            raise AssertionError("enumerated TTS speaker ids cannot be None here.")
        raise ValueError(
            "S2ST speaker_list contains unsupported TTS speaker ids: "
            f"{', '.join(unsupported)}; supported speaker ids: "
            f"{', '.join(supported)}."
        )


def _snapshot_source(
    model: str,
    revision: str,
    *,
    local_files_only: bool,
) -> str:
    path = Path(model).expanduser()
    if path.exists():
        return str(path.resolve())
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=model,
        revision=revision,
        local_files_only=local_files_only,
    )


def _profile(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} profile must be a mapping.")
    for key in value:
        if not isinstance(key, str) or not key:
            raise ValueError(f"{name} profile keys must be non-empty strings.")
    return value


def _kwargs(profile: Mapping[str, object], key: str, name: str) -> dict[str, object]:
    value = profile.get(key, {})
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} {key} must be a mapping.")
    result: dict[str, object] = {}
    for option, item in value.items():
        if not isinstance(option, str) or not option:
            raise ValueError(f"{name} {key} keys must be non-empty strings.")
        result[option] = item
    return result


def _reject_reserved(options: Mapping[str, object], reserved: frozenset[str], name: str) -> None:
    overlap = sorted(options.keys() & reserved)
    if overlap:
        fields = ", ".join(overlap)
        raise ValueError(f"{name} contains reserved fields: {fields}.")


def _required_string(profile: Mapping[str, object], key: str, name: str) -> str:
    try:
        value = profile[key]
    except KeyError as error:
        raise ValueError(f"{name} profile requires {key}.") from error
    return _string(value, f"{name} {key}")


def _optional_string(
    profile: Mapping[str, object],
    key: str,
    name: str,
) -> str | None:
    value = profile.get(key)
    if value is None:
        return None
    return _string(value, f"{name} {key}")


def _positive_int(
    profile: Mapping[str, object],
    key: str,
    name: str,
    default: int,
) -> int:
    return _integer(profile.get(key, default), f"{name} {key}")


def _bfloat16(profile: Mapping[str, object], name: str) -> object:
    dtype = profile.get("dtype", "bfloat16")
    if dtype != "bfloat16":
        raise ValueError(f"{name} dtype must be 'bfloat16'.")
    import torch

    return torch.bfloat16


def _device(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("device must be a string.")
    if not value.strip():
        raise ValueError("device must not be empty.")
    return value


def _copy_optional_string(
    source: Mapping[str, object],
    target: dict[str, object],
    key: str,
    name: str,
) -> None:
    if key in source:
        value = source[key]
        target[key] = None if value is None else _string(value, f"{name} {key}")


def _copy_optional_positive_int(
    source: Mapping[str, object],
    target: dict[str, object],
    key: str,
    name: str,
) -> None:
    if key in source:
        target[key] = _integer(source[key], f"{name} {key}")


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must not be empty.")
    return value


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _boolean(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a boolean.")
    return value


def _unsupported_runtime(name: str, value: str, supported: frozenset[str]) -> ValueError:
    available = ", ".join(sorted(supported))
    return ValueError(f"unsupported {name} runtime {value!r}; available: {available}.")


__all__ = [
    "MOSS_TTS_RUNTIME",
    "QWEN_TRANSLATOR_RUNTIME",
    "QWEN_TTS_RUNTIME",
    "REFERENCE_VOICE_MODE",
    "SPEAKER_VOICE_MODE",
    "load_translator",
    "load_tts",
]
