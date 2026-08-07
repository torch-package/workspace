from __future__ import annotations

import builtins
import importlib.util
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from scripts.s2st import models


class _VoiceMode(str, Enum):
    SPEAKER_ID = "speaker_id"
    REFERENCE_AUDIO = "reference_audio"


@dataclass(frozen=True)
class _Capabilities:
    voice_modes: frozenset[_VoiceMode]
    speaker_ids: tuple[str, ...] | None = None

    def supports(self, mode: _VoiceMode) -> bool:
        return mode in self.voice_modes

    def unsupported_speaker_ids(
        self,
        speaker_ids: tuple[str, ...],
    ) -> tuple[str, ...] | None:
        if _VoiceMode.SPEAKER_ID not in self.voice_modes:
            return speaker_ids
        if self.speaker_ids is None:
            return None
        supported = set(self.speaker_ids)
        return tuple(speaker for speaker in speaker_ids if speaker not in supported)


def test_module_import_does_not_load_model_runtimes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_import = builtins.__import__

    def guarded_import(name: str, *args: object, **kwargs: object) -> Any:
        if name == "torch" or name.startswith("anytrain"):
            raise AssertionError(f"unexpected eager model-runtime import: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    path = Path(models.__file__)
    spec = importlib.util.spec_from_file_location("_isolated_s2st_models", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def test_load_translator_builds_qwen_backend_from_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _install_fake_runtime(monkeypatch)
    monkeypatch.setattr(models, "_bfloat16", lambda *_args: "bf16")
    profile = {
        "runtime": models.QWEN_TRANSLATOR_RUNTIME,
        "model": "Qwen/Qwen3-0.6B",
        "revision": "translator-revision",
        "max_new_tokens": 64,
        "attn_implementation": "sdpa",
        "generate_kwargs": {"repetition_penalty": 1.1},
        "load_kwargs": {"low_cpu_mem_usage": True},
    }

    backend = models.load_translator(profile, "cuda:2")

    assert backend is runtime.translator
    assert runtime.calls["translator"] == (
        ("Qwen/Qwen3-0.6B",),
        {
            "revision": "translator-revision",
            "device": "cuda:2",
            "max_new_tokens": 64,
            "generate_kwargs": {"repetition_penalty": 1.1},
            "dtype": "bf16",
            "attn_implementation": "sdpa",
            "low_cpu_mem_usage": True,
        },
    )


def test_load_qwen_tts_requires_exact_speaker_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _install_fake_runtime(monkeypatch)
    monkeypatch.setattr(models, "_bfloat16", lambda *_args: "bf16")
    profile = {
        "runtime": models.QWEN_TTS_RUNTIME,
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "revision": "tts-revision",
        "voice_mode": models.SPEAKER_VOICE_MODE,
        "sample_rate": 24_000,
        "language": "Auto",
        "runtime_kwargs": {"temperature": 0.9},
    }

    backend = models.load_tts(
        profile,
        "cuda:0",
        speaker_ids=("Vivian", "Ryan"),
    )

    assert backend is runtime.qwen_tts
    assert runtime.calls["qwen_tts"] == (
        ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",),
        {
            "sample_rate": 24_000,
            "language": "Auto",
            "runtime_kwargs": {"temperature": 0.9},
            "device_map": "cuda:0",
            "dtype": "bf16",
            "revision": "tts-revision",
        },
    )


def test_load_qwen_tts_rejects_unsupported_configured_speakers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_runtime(monkeypatch)
    monkeypatch.setattr(models, "_bfloat16", lambda *_args: "bf16")

    with pytest.raises(
        ValueError,
        match=(
            "unsupported TTS speaker ids: Unknown; "
            "supported speaker ids: Vivian, Ryan"
        ),
    ):
        models.load_tts(
            {
                "runtime": models.QWEN_TTS_RUNTIME,
                "model": "qwen-tts",
                "revision": "revision",
                "voice_mode": models.SPEAKER_VOICE_MODE,
            },
            "cuda:0",
            speaker_ids=("Vivian", "Unknown"),
        )


def test_load_qwen_tts_requires_enumerable_speakers_for_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_runtime(monkeypatch, qwen_speakers=None)
    monkeypatch.setattr(models, "_bfloat16", lambda *_args: "bf16")

    with pytest.raises(RuntimeError, match="enumerate supported speaker ids"):
        models.load_tts(
            {
                "runtime": models.QWEN_TTS_RUNTIME,
                "model": "qwen-tts",
                "revision": "revision",
                "voice_mode": models.SPEAKER_VOICE_MODE,
            },
            "cuda:0",
            speaker_ids=("Vivian",),
        )


def test_load_moss_tts_pins_model_and_codec_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _install_fake_runtime(monkeypatch)
    monkeypatch.setattr(models, "_bfloat16", lambda *_args: "bf16")
    model = tmp_path / "moss"
    codec = tmp_path / "codec"
    model.mkdir()
    codec.mkdir()
    profile = {
        "runtime": models.MOSS_TTS_RUNTIME,
        "model": str(model),
        "revision": "moss-revision",
        "codec_model": str(codec),
        "codec_revision": "codec-revision",
        "voice_mode": models.REFERENCE_VOICE_MODE,
        "max_new_tokens": 96,
        "attn_implementation": "sdpa",
    }

    backend = models.load_tts(profile, "cuda:3")

    assert backend is runtime.moss_tts
    assert runtime.calls["moss_tts"] == (
        (str(model.resolve()),),
        {
            "codec_model": str(codec.resolve()),
            "device": "cuda:3",
            "local_files_only": True,
            "revision": None,
            "runtime_kwargs": {"max_new_tokens": 96},
            "trust_remote_code": True,
            "dtype": "bf16",
            "attn_implementation": "sdpa",
        },
    )


@pytest.mark.parametrize("local_files_only", (True, False))
def test_load_moss_tts_snapshot_download_respects_profile(
    local_files_only: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _install_fake_runtime(monkeypatch)
    monkeypatch.setattr(models, "_bfloat16", lambda *_args: "bf16")
    calls: list[dict[str, object]] = []
    hub = ModuleType("huggingface_hub")

    def snapshot_download(**kwargs: object) -> str:
        calls.append(dict(kwargs))
        return f"/resolved/{kwargs['repo_id']}"

    hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    profile = {
        "runtime": models.MOSS_TTS_RUNTIME,
        "model": "test/moss-tts",
        "revision": "moss-revision",
        "codec_model": "test/moss-codec",
        "codec_revision": "codec-revision",
        "voice_mode": models.REFERENCE_VOICE_MODE,
        "local_files_only": local_files_only,
    }

    backend = models.load_tts(profile, "cuda:0")

    assert backend is runtime.moss_tts
    assert calls == [
        {
            "repo_id": "test/moss-codec",
            "revision": "codec-revision",
            "local_files_only": local_files_only,
        },
        {
            "repo_id": "test/moss-tts",
            "revision": "moss-revision",
            "local_files_only": local_files_only,
        },
    ]
    assert runtime.calls["moss_tts"][1]["local_files_only"] is local_files_only


def test_load_tts_accepts_backend_with_both_voice_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _install_fake_runtime(
        monkeypatch,
        qwen_modes=frozenset((_VoiceMode.SPEAKER_ID, _VoiceMode.REFERENCE_AUDIO)),
    )
    monkeypatch.setattr(models, "_bfloat16", lambda *_args: "bf16")

    backend = models.load_tts(
        {
            "runtime": models.QWEN_TTS_RUNTIME,
            "model": "qwen-tts",
            "revision": "revision",
            "voice_mode": models.SPEAKER_VOICE_MODE,
        },
        "cuda:0",
    )

    assert backend is runtime.qwen_tts


def test_reference_voice_mode_skips_speaker_id_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _install_fake_runtime(
        monkeypatch,
        qwen_modes=frozenset((_VoiceMode.SPEAKER_ID, _VoiceMode.REFERENCE_AUDIO)),
    )
    monkeypatch.setattr(models, "_bfloat16", lambda *_args: "bf16")

    backend = models.load_tts(
        {
            "runtime": models.QWEN_TTS_RUNTIME,
            "model": "qwen-tts",
            "revision": "revision",
            "voice_mode": models.REFERENCE_VOICE_MODE,
        },
        "cuda:0",
        speaker_ids=("Unknown",),
    )

    assert backend is runtime.qwen_tts


def test_load_tts_rejects_missing_selected_voice_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_runtime(monkeypatch)
    monkeypatch.setattr(models, "_bfloat16", lambda *_args: "bf16")

    with pytest.raises(ValueError, match="is not supported"):
        models.load_tts(
            {
                "runtime": models.QWEN_TTS_RUNTIME,
                "model": "qwen-tts",
                "revision": "revision",
                "voice_mode": models.REFERENCE_VOICE_MODE,
            },
            "cuda:0",
        )


def test_unknown_runtime_fails_before_optional_imports() -> None:
    with pytest.raises(ValueError, match="unsupported translator runtime"):
        models.load_translator({"runtime": "unknown"}, "cuda:0")
    with pytest.raises(ValueError, match="unsupported TTS runtime"):
        models.load_tts({"runtime": "unknown"}, "cuda:0")


def test_reserved_device_cannot_override_factory_assignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_runtime(monkeypatch)

    with pytest.raises(ValueError, match="reserved fields: device_map"):
        models.load_translator(
            {
                "runtime": models.QWEN_TRANSLATOR_RUNTIME,
                "model": "translator",
                "revision": "revision",
                "load_kwargs": {"device_map": "cuda:7"},
            },
            "cuda:0",
        )


def _install_fake_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    qwen_modes: frozenset[_VoiceMode] = frozenset((_VoiceMode.SPEAKER_ID,)),
    qwen_speakers: tuple[str, ...] | None = ("Vivian", "Ryan"),
) -> SimpleNamespace:
    calls: dict[str, tuple[tuple[object, ...], dict[str, object]]] = {}
    translator = object()
    qwen_tts = SimpleNamespace(
        capabilities=_Capabilities(qwen_modes, speaker_ids=qwen_speakers)
    )
    moss_tts = SimpleNamespace(
        capabilities=_Capabilities(frozenset((_VoiceMode.REFERENCE_AUDIO,)))
    )

    class QwenTranslator:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> object:
            calls["translator"] = (args, kwargs)
            return translator

    class QwenCustomVoiceTTS:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> object:
            calls["qwen_tts"] = (args, kwargs)
            return qwen_tts

    class MossTTS:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> object:
            calls["moss_tts"] = (args, kwargs)
            return moss_tts

    anytrain = _package("anytrain")
    translation = _package("anytrain.translation")
    translation_qwen = ModuleType("anytrain.translation.qwen")
    translation_qwen.QwenTranslator = QwenTranslator
    tts = _package("anytrain.tts")
    tts.TTSVoiceMode = _VoiceMode
    tts_qwen = ModuleType("anytrain.tts.qwen")
    tts_qwen.QwenCustomVoiceTTS = QwenCustomVoiceTTS
    tts_moss = ModuleType("anytrain.tts.moss")
    tts_moss.MossTTS = MossTTS
    for name, module in {
        "anytrain": anytrain,
        "anytrain.translation": translation,
        "anytrain.translation.qwen": translation_qwen,
        "anytrain.tts": tts,
        "anytrain.tts.qwen": tts_qwen,
        "anytrain.tts.moss": tts_moss,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(
        calls=calls,
        translator=translator,
        qwen_tts=qwen_tts,
        moss_tts=moss_tts,
    )


def _package(name: str) -> ModuleType:
    module = ModuleType(name)
    module.__path__ = []  # type: ignore[attr-defined]
    return module
