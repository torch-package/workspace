"""Bind WMT19 translation-speech providers to stable store contracts.

The public translation resource owns derivation and materialization lifecycle.
This module keeps each backend's accepted options, lazy factory, schema and
published identity in one provider-specific binding.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar, Protocol

from anydataset.types import (
    AudioMeta,
    AudioReq,
    AudioView,
    Modality,
    Role,
    Schema,
    TextMeta,
    TextReq,
    TextView,
)

from ._cosyvoice import (
    DEFAULT_PROMPT_ID,
    DEFAULT_PROMPT_TEXT,
    CosyVoiceProviderFactory,
    validate_cosyvoice_batching,
)
from ._moss import MossProviderFactory
from ._moss import text_schema as moss_text_schema
from ._moss import waveform_schema as moss_waveform_schema
from ._qwen_translation_speech import (
    DEFAULT_PROVIDER_ID,
    DEFAULT_SAMPLE_RATE,
    VLLM_OMNI_PROVIDER_ID,
    QwenOmniSpeechProviderFactory,
    QwenSpeechProviderFactory,
)
from ._qwen_tts_resource import TranslationSpeechResource, translation_speech_resource
from ._spark import SparkProviderFactory

DEFAULT_SPEAKERS = ("vivian", "ryan")
DEFAULT_SPEAKER_SEED = 0
QWEN_PROVIDER = "qwen"
MOSS_PROVIDER = "moss"
SPARK_PROVIDER = "spark"
COSYVOICE_PROVIDERS = ("cosyvoice2", "cosyvoice3")
PROVIDERS = (QWEN_PROVIDER, MOSS_PROVIDER, SPARK_PROVIDER, *COSYVOICE_PROVIDERS)

MOSS_RESOURCE_DIR = (
    Path("wmt19") / "moss_tts" / "machine_translation" / "qwen3-0.6b-source-reference-v2"
)
SPARK_RESOURCE_DIR = (
    Path("wmt19") / "spark_tts" / "machine_translation" / "qwen3-0.6b-reference-v3"
)
COSYVOICE_RESOURCE_ROOT = Path("wmt19") / "speech"
MOSS_INPUT_SCHEMA = "workspace-wmt19-translation-moss-speech-input-v2"
SPARK_INPUT_SCHEMA = "workspace-wmt19-translation-spark-speech-input-v3"
COSYVOICE_INPUT_SCHEMA = "workspace-wmt19-translation-cosyvoice-speech-input-v2"
MOSS_DATASET_ID = "wmt19-moss-translation-speech-v2"
SPARK_DATASET_ID = "wmt19-spark-translation-speech-v3"
PROMPT_COST_NAME = "qwen_pair_max_prompt_tokens"


class SpeechProviderFactory(Protocol):
    def __call__(self, device: str, /) -> Any: ...


class TranslationSpeechProviderBinding(Protocol):
    @property
    def roles(self) -> tuple[Role, Role]: ...

    @property
    def is_qwen(self) -> bool: ...

    @property
    def selected_input(self) -> bool: ...

    @property
    def qwen_resource(self) -> TranslationSpeechResource: ...

    @property
    def resolved_speaker_ids(self) -> tuple[str, ...]: ...

    @property
    def resolved_speaker_seed(self) -> int | None: ...

    @property
    def resource_dir(self) -> Path: ...

    @property
    def dataset_id(self) -> str: ...

    @property
    def input_schema(self) -> str: ...

    @property
    def input_prefix(self) -> str: ...

    @property
    def default_batch_size(self) -> int: ...

    @property
    def cost_name(self) -> str: ...

    @property
    def waveform_sample_rate(self) -> int | None: ...

    def factory(
        self,
        *,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
    ) -> SpeechProviderFactory: ...

    def keep_schema(self) -> Schema: ...

    def schema(self, output: AudioView) -> Schema: ...

    def input_identity(self) -> dict[str, object]: ...


class _ReferenceBinding:
    roles: tuple[Role, Role]

    @property
    def is_qwen(self) -> bool:
        return False

    @property
    def selected_input(self) -> bool:
        return True

    @property
    def qwen_resource(self) -> TranslationSpeechResource:
        raise RuntimeError("Reference-conditioned translation speech has no Qwen lineage.")

    @property
    def resolved_speaker_ids(self) -> tuple[str, ...]:
        raise RuntimeError("Reference-conditioned translation speech has no speaker ids.")

    @property
    def resolved_speaker_seed(self) -> int | None:
        raise RuntimeError("Reference-conditioned translation speech has no speaker seed.")

    @property
    def default_batch_size(self) -> int:
        return 1

    @property
    def cost_name(self) -> str:
        raise NotImplementedError

    @property
    def waveform_sample_rate(self) -> int | None:
        return None

    def keep_schema(self) -> Schema:
        return _text_schema(self.roles)

    def schema(self, output: AudioView) -> Schema:
        if output is not AudioView.WAVEFORM:
            raise ValueError(
                "Reference-conditioned translation speech providers must output waveform audio."
            )
        return _speech_schema(self.roles, output, speaker=False)


@dataclass(frozen=True)
class QwenBinding:
    roles: tuple[Role, Role]
    lineage: str
    speaker_ids: tuple[str, ...] | None = None
    speaker_seed: int | None = None
    load_vllm: bool = False
    max_concurrency: int = 1

    name: ClassVar[str] = QWEN_PROVIDER

    @property
    def is_qwen(self) -> bool:
        return True

    @property
    def selected_input(self) -> bool:
        return self.qwen_resource.selected_input

    def __post_init__(self) -> None:
        _speaker_options(self.speaker_ids, self.speaker_seed)
        _qwen_batching(self.load_vllm, self.max_concurrency)
        resource = self.qwen_resource
        if not resource.speaker_seeded and self.speaker_seed is not None:
            raise ValueError(
                f"Qwen translation speech lineage {resource.lineage!r} "
                "does not accept speaker_seed."
            )

    @property
    def qwen_resource(self) -> TranslationSpeechResource:
        return translation_speech_resource(self.lineage)

    @property
    def resolved_speaker_ids(self) -> tuple[str, ...]:
        return DEFAULT_SPEAKERS if self.speaker_ids is None else self.speaker_ids

    @property
    def resolved_speaker_seed(self) -> int | None:
        if not self.qwen_resource.speaker_seeded:
            return None
        return DEFAULT_SPEAKER_SEED if self.speaker_seed is None else self.speaker_seed

    @property
    def resource_dir(self) -> Path:
        return self.qwen_resource.translation_dir

    @property
    def dataset_id(self) -> str:
        return self.qwen_resource.dataset_id

    @property
    def input_schema(self) -> str:
        return self.qwen_resource.input_schema

    @property
    def input_prefix(self) -> str:
        return self.qwen_resource.input_prefix

    @property
    def default_batch_size(self) -> int:
        return (
            self.max_concurrency
            if self.load_vllm
            else self.qwen_resource.batch_size
        )

    @property
    def cost_name(self) -> str:
        return PROMPT_COST_NAME

    @property
    def waveform_sample_rate(self) -> int | None:
        return DEFAULT_SAMPLE_RATE

    def factory(
        self,
        *,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
    ) -> SpeechProviderFactory:
        if self.qwen_resource.engine == "vllm_omni":
            return QwenOmniSpeechProviderFactory(
                self.resolved_speaker_ids,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        return QwenSpeechProviderFactory(
            self.resolved_speaker_ids,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            provider_id=VLLM_OMNI_PROVIDER_ID if self.load_vllm else DEFAULT_PROVIDER_ID,
            load_vllm=self.load_vllm,
            max_concurrency=self.max_concurrency,
        )

    def keep_schema(self) -> Schema:
        return _text_schema(self.roles)

    def schema(self, output: AudioView) -> Schema:
        return _speech_schema(self.roles, output, speaker=True)

    def input_identity(self) -> dict[str, object]:
        resource = self.qwen_resource
        assignment: dict[str, object] = {
            "mode": resource.speaker_identity_mode,
            "speaker_ids": self.resolved_speaker_ids,
        }
        if resource.speaker_seeded:
            assignment["seed"] = self.resolved_speaker_seed
        return {"speaker_assignment": assignment}


@dataclass(frozen=True)
class MossBinding(_ReferenceBinding):
    roles: tuple[Role, Role]
    reference_seconds: float | None = None

    name: ClassVar[str] = MOSS_PROVIDER

    def __post_init__(self) -> None:
        _positive_float("reference_seconds", self.reference_seconds)

    @property
    def resource_dir(self) -> Path:
        return MOSS_RESOURCE_DIR

    @property
    def dataset_id(self) -> str:
        return MOSS_DATASET_ID

    @property
    def cost_name(self) -> str:
        return f"{self.name}_pair_cost"

    @property
    def input_schema(self) -> str:
        return MOSS_INPUT_SCHEMA

    @property
    def input_prefix(self) -> str:
        return "wmt19-translation-moss-speech-v2"

    def factory(
        self,
        *,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
    ) -> SpeechProviderFactory:
        source_role, target_role = self.roles
        return MossProviderFactory(
            reference_seconds=self.reference_seconds,
            source_role=source_role,
            target_role=target_role,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    def keep_schema(self) -> Schema:
        return moss_text_schema(*self.roles)

    def schema(self, output: AudioView) -> Schema:
        if output is not AudioView.WAVEFORM:
            raise ValueError(
                "Reference-conditioned translation speech providers must output waveform audio."
            )
        return moss_waveform_schema(*self.roles)

    def input_identity(self) -> dict[str, object]:
        source_role, target_role = self.roles
        return {
            "paired_reference": {
                "source_role": source_role.value,
                "target_role": target_role.value,
                "target_reference": "generated-source-waveform",
            }
        }


@dataclass(frozen=True)
class SparkBinding(_ReferenceBinding):
    roles: tuple[Role, Role]
    reference_audio: str | PathLike[str]
    reference_text: str
    reference_id: str

    name: ClassVar[str] = SPARK_PROVIDER

    def __post_init__(self) -> None:
        _spark_reference(self.reference_audio, self.reference_text)
        _reference_id(self.name, self.reference_id)

    @property
    def resource_dir(self) -> Path:
        return SPARK_RESOURCE_DIR

    @property
    def dataset_id(self) -> str:
        return SPARK_DATASET_ID

    @property
    def cost_name(self) -> str:
        return f"{self.name}_pair_cost"

    @property
    def input_schema(self) -> str:
        return SPARK_INPUT_SCHEMA

    @property
    def input_prefix(self) -> str:
        return "wmt19-translation-spark-speech-v3"

    def factory(
        self,
        *,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
    ) -> SpeechProviderFactory:
        source_role, target_role = self.roles
        return SparkProviderFactory(
            reference_audio=self.reference_audio,
            reference_text=self.reference_text,
            reference_id=self.reference_id,
            source_role=source_role,
            target_role=target_role,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    def input_identity(self) -> dict[str, object]:
        source_role, target_role = self.roles
        return {
            "paired_reference": {
                "source_role": source_role.value,
                "target_role": target_role.value,
                "reference_id": self.reference_id,
                "source_reference": "explicit-bootstrap-audio",
                "target_reference": "generated-source-waveform",
            }
        }


@dataclass(frozen=True)
class CosyVoiceBinding(_ReferenceBinding):
    name: str
    roles: tuple[Role, Role]
    reference_seconds: float | None = None
    reference_audio: str | PathLike[str] | None = None
    reference_text: str | None = None
    reference_id: str = DEFAULT_PROMPT_ID
    load_vllm: bool = False
    max_concurrency: int = 1

    def __post_init__(self) -> None:
        if self.name not in COSYVOICE_PROVIDERS:
            raise ValueError(f"unsupported CosyVoice translation speech provider {self.name!r}.")
        validate_cosyvoice_batching(self.load_vllm, self.max_concurrency)
        _positive_float("reference_seconds", self.reference_seconds)
        if self.reference_audio is not None and not isinstance(self.reference_audio, (str, PathLike)):
            raise TypeError("CosyVoice translation speech reference_audio must be path-like.")
        if self.reference_text is not None and (
            not isinstance(self.reference_text, str) or not self.reference_text.strip()
        ):
            raise ValueError(
                "CosyVoice translation speech reference_text must be non-empty when set."
            )
        _reference_id("CosyVoice", self.reference_id)

    @property
    def resource_dir(self) -> Path:
        return (
            COSYVOICE_RESOURCE_ROOT
            / self.name
            / "machine_translation"
            / "qwen3-0.6b-source-reference-v2"
        )

    @property
    def dataset_id(self) -> str:
        return f"wmt19-{self.name}-translation-speech-v2"

    @property
    def cost_name(self) -> str:
        return f"{self.name}_pair_cost"

    @property
    def input_schema(self) -> str:
        return COSYVOICE_INPUT_SCHEMA

    @property
    def input_prefix(self) -> str:
        return f"wmt19-translation-{self.name}-speech-v2"

    @property
    def default_batch_size(self) -> int:
        return self.max_concurrency

    def factory(
        self,
        *,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
    ) -> SpeechProviderFactory:
        source_role, target_role = self.roles
        return CosyVoiceProviderFactory(
            provider=self.name,
            reference_seconds=self.reference_seconds,
            prompt_audio_path=self.reference_audio,
            prompt_text=(
                DEFAULT_PROMPT_TEXT if self.reference_text is None else self.reference_text
            ),
            prompt_id=self.reference_id,
            load_vllm=self.load_vllm,
            max_concurrency=self.max_concurrency,
            source_role=source_role,
            target_role=target_role,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    def input_identity(self) -> dict[str, object]:
        source_role, target_role = self.roles
        return {
            "paired_reference": {
                "source_role": source_role.value,
                "target_role": target_role.value,
                "reference_id": self.reference_id,
                "source_reference": "seed-prompt-audio-and-text",
                "target_reference": "generated-source-waveform-and-text",
            }
        }


def translation_speech_provider_binding(
    *,
    name: str,
    roles: tuple[Role, Role],
    qwen_lineage: str | None = None,
    speaker_ids: tuple[str, ...] | None = None,
    speaker_seed: int | None = None,
    reference_seconds: float | None = None,
    reference_audio: str | PathLike[str] | None = None,
    reference_text: str | None = None,
    reference_id: str = DEFAULT_PROMPT_ID,
    load_vllm: bool = False,
    max_concurrency: int = 1,
) -> TranslationSpeechProviderBinding:
    if not isinstance(name, str):
        raise TypeError("translation speech provider must be a string.")
    if name not in PROVIDERS:
        available = ", ".join(PROVIDERS)
        raise ValueError(
            f"Unsupported WMT19 translation speech provider {name!r}; "
            f"available providers: {available}."
        )
    if name == QWEN_PROVIDER:
        _qwen_batching(load_vllm, max_concurrency)
        if qwen_lineage is None:
            raise ValueError("Qwen translation speech lineage must be resolved before construction.")
        if reference_seconds is not None:
            raise ValueError("Qwen translation speech does not accept reference_seconds.")
        if reference_audio is not None or reference_text is not None:
            raise ValueError("Qwen translation speech does not accept reference audio.")
        _legacy_reference_id(name, reference_id)
        return QwenBinding(
            roles,
            qwen_lineage,
            speaker_ids,
            speaker_seed,
            load_vllm,
            max_concurrency,
        )

    _batching_options(name, load_vllm, max_concurrency)

    _reject_qwen_options(name, qwen_lineage, speaker_ids, speaker_seed)
    if name == MOSS_PROVIDER:
        if reference_audio is not None or reference_text is not None:
            raise ValueError("MOSS translation speech does not accept bootstrap reference.")
        _legacy_reference_id(name, reference_id)
        return MossBinding(roles, reference_seconds)
    if name == SPARK_PROVIDER:
        if reference_seconds is not None:
            raise ValueError("Spark translation speech does not accept reference_seconds.")
        return SparkBinding(
            roles,
            _required_reference_audio(reference_audio),
            _required_reference_text(reference_text),
            reference_id,
        )
    return CosyVoiceBinding(
        name=name,
        roles=roles,
        reference_seconds=reference_seconds,
        reference_audio=reference_audio,
        reference_text=reference_text,
        reference_id=reference_id,
        load_vllm=load_vllm,
        max_concurrency=max_concurrency,
    )


def provider_contract(provider: SpeechProviderFactory) -> tuple[AudioView, str]:
    output = getattr(provider, "output", None)
    if not isinstance(output, AudioView):
        raise TypeError("speech provider output must be an AudioView.")
    provider_id = getattr(provider, "provider_id", None)
    if not isinstance(provider_id, str) or not provider_id:
        raise ValueError("speech provider_id must be a non-empty string.")
    if not callable(provider):
        raise TypeError("speech provider factory must be callable.")
    return output, provider_id


def _text_schema(roles: tuple[Role, Role]) -> Schema:
    requirement = TextReq(
        views=frozenset({TextView.TEXT}),
        meta=frozenset({TextMeta.LANG}),
    )
    return {(role, Modality.TEXT): requirement for role in roles}


def _speech_schema(
    roles: tuple[Role, Role],
    output: AudioView,
    *,
    speaker: bool,
) -> Schema:
    meta = {AudioMeta.DURATION}
    if speaker:
        meta.add(AudioMeta.SPEAKER_ID)
    requirement = AudioReq(
        views=frozenset({output}),
        meta=frozenset(meta),
    )
    return {
        **_text_schema(roles),
        **{(role, Modality.AUDIO): requirement for role in roles},
    }


def _speaker_options(speaker_ids: tuple[str, ...] | None, speaker_seed: int | None) -> None:
    if speaker_ids is not None:
        if not isinstance(speaker_ids, tuple) or not speaker_ids:
            raise ValueError("translation speech speaker_ids must be a non-empty tuple.")
        if any(not isinstance(speaker, str) or not speaker for speaker in speaker_ids):
            raise ValueError("translation speech speaker ids must be non-empty strings.")
        if len(set(speaker_ids)) != len(speaker_ids):
            raise ValueError("translation speech speaker ids must be unique.")
    if speaker_seed is not None:
        if isinstance(speaker_seed, bool) or not isinstance(speaker_seed, int):
            raise TypeError("translation speech speaker_seed must be an integer.")
        if speaker_seed < 0:
            raise ValueError("translation speech speaker_seed must be non-negative.")


def _reject_qwen_options(
    provider: str,
    qwen_lineage: str | None,
    speaker_ids: tuple[str, ...] | None,
    speaker_seed: int | None,
) -> None:
    if qwen_lineage is not None:
        raise ValueError(f"{provider} translation speech does not accept qwen_lineage.")
    if speaker_ids is not None or speaker_seed is not None:
        label = "MOSS" if provider == MOSS_PROVIDER else provider.capitalize()
        raise ValueError(f"{label} translation speech does not accept speaker options.")


def _legacy_reference_id(provider: str, reference_id: str) -> None:
    if reference_id != DEFAULT_PROMPT_ID:
        raise ValueError(f"{provider} translation speech does not accept reference_id.")


def _reference_id(provider: str, reference_id: str) -> None:
    if not isinstance(reference_id, str) or not reference_id.strip():
        raise ValueError(f"{provider} translation speech reference_id must be non-empty.")


def _batching_options(provider: str, load_vllm: bool, max_concurrency: int) -> None:
    if provider in COSYVOICE_PROVIDERS:
        return
    if not isinstance(load_vllm, bool):
        raise TypeError("translation speech load_vllm must be a bool.")
    if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
        raise TypeError("translation speech max_concurrency must be an integer.")
    if max_concurrency <= 0:
        raise ValueError("translation speech max_concurrency must be positive.")
    if load_vllm or max_concurrency != 1:
        raise ValueError(
            f"{provider} translation speech does not accept CosyVoice batching options."
        )


def _qwen_batching(load_vllm: bool, max_concurrency: int) -> None:
    if type(load_vllm) is not bool:
        raise TypeError("translation speech load_vllm must be a bool.")
    if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
        raise TypeError("translation speech max_concurrency must be an integer.")
    if max_concurrency <= 0:
        raise ValueError("translation speech max_concurrency must be positive.")
    if not load_vllm and max_concurrency != 1:
        raise ValueError("Qwen Torch translation speech requires max_concurrency=1.")


def _spark_reference(reference_audio: str | PathLike[str], reference_text: str) -> None:
    if not isinstance(reference_audio, (str, PathLike)):
        raise TypeError("Spark translation speech reference_audio must be path-like.")
    if not str(Path(reference_audio).expanduser()):
        raise ValueError("Spark translation speech reference_audio must be non-empty.")
    if not isinstance(reference_text, str):
        raise TypeError("Spark translation speech requires string reference_text.")
    if not reference_text.strip():
        raise ValueError("Spark translation speech reference_text must be non-empty.")


def _required_reference_audio(
    value: str | PathLike[str] | None,
) -> str | PathLike[str]:
    if value is None:
        raise ValueError("Spark translation speech requires reference_audio.")
    return value


def _required_reference_text(value: str | None) -> str:
    if value is None:
        raise TypeError("Spark translation speech requires string reference_text.")
    return value


def _positive_float(name: str, value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"translation speech {name} must be numeric when set.")
    if not isfinite(value) or value <= 0:
        raise ValueError(
            f"translation speech {name} must be finite and positive when set."
        )


__all__: list[str] = []
