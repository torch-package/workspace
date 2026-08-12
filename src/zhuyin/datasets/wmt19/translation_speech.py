"""Derive independently growing speech from generated WMT19 translations.

Qwen materializes both translation roles independently from deterministic
speaker assignments. MOSS materializes each complete pair atomically: it first
generates the branch source without a reference, then uses that generated
waveform as the reference for the branch target. The public resource is shared,
while each backend keeps its own provider, schema and physical store identity.
Spark bootstraps the source from one explicit real reference, then conditions
the target on the generated source waveform and source transcript.
CosyVoice2/3 use the same paired recipe as Spark, with the shared AnyTrain
backend and AnyDataset provider stack.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Protocol, cast

from anydataset import Lang
from anydataset.dataset import (
    CostBatching,
    DatasetUniverse,
    IndexIdentity,
    MapStyleABC,
    SampleIdentity,
)
from anydataset.dataset.speaker import SpeakerAssignment, SpeakerIdDataset
from anydataset.store import (
    MaterializationStatus,
    MaterializedModalityBinding,
    MaterializedSampleBinding,
    MaterializedViewAccess,
    MaterializedViewBinding,
    ViewMaterializationOptions,
)
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioReq,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Sample,
    Schema,
    TextMeta,
    TextReq,
    TextView,
)

from zhuyin import _runtime, _runtime_bindings
from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.assets import MaterializedAssetDeclaration
from zhuyin.datasets._tokenization import TokenizedView
from zhuyin.datasets._tokenization import staging_dir as tokenization_staging_dir
from zhuyin.env import datasets_home, dynamic_home

from . import _qwen_translation_speech
from ._cosyvoice import (
    DEFAULT_PROMPT_ID,
    DEFAULT_PROMPT_TEXT,
    CosyVoiceProviderFactory,
)
from ._moss import MossProviderFactory
from ._moss import text_schema as moss_text_schema
from ._moss import waveform_schema as moss_waveform_schema
from ._qwen_translation_speech import DEFAULT_SAMPLE_RATE, QwenSpeechProviderFactory
from ._qwen_tts_resource import (
    QWEN_TRANSLATION_SPEECH_LINEAGES,
    TranslationSpeechResource,
    qwen_tts_datasets_home,
    translation_speech_resource,
)
from ._spark import SparkProviderFactory
from .translation import (
    DEFAULT_DATASET_ID as TRANSLATION_DATASET_ID,
)
from .translation import (
    DEFAULT_PROVIDER_ID as TRANSLATION_PROVIDER_ID,
)
from .translation import (
    WMT19TranslationLanguage,
    WMT19Translations,
    translation,
    translations,
)

DEFAULT_SPEAKERS = ("vivian", "ryan")
DEFAULT_SPEAKER_SEED = 0
DEFAULT_BATCH_SIZE = 32
DEFAULT_FRAGMENT_SAMPLES = 64
DEFAULT_WRITE_WORKERS = 1
DEFAULT_QWEN_COST_BATCHING = CostBatching(oldest_pending_policy="include")
DEFAULT_PROVIDER = "cosyvoice3"
QWEN_LINEAGES = QWEN_TRANSLATION_SPEECH_LINEAGES
_QWEN_PROVIDER = "qwen"
_MOSS_PROVIDER = "moss"
_SPARK_PROVIDER = "spark"
_COSYVOICE_PROVIDERS = ("cosyvoice2", "cosyvoice3")
_MOSS_RESOURCE_DIR = (
    Path("wmt19") / "moss_tts" / "machine_translation" / "qwen3-0.6b-source-reference-v1"
)
_SPARK_RESOURCE_DIR = (
    Path("wmt19") / "spark_tts" / "machine_translation" / "qwen3-0.6b-reference-v2"
)
_COSYVOICE_RESOURCE_ROOT = Path("wmt19") / "speech"
_MOSS_INPUT_SCHEMA = "workspace-wmt19-translation-moss-speech-input-v1"
_SPARK_INPUT_SCHEMA = "workspace-wmt19-translation-spark-speech-input-v2"
_COSYVOICE_INPUT_SCHEMA = "workspace-wmt19-translation-cosyvoice-speech-input-v1"
_TOKEN_INPUT_SCHEMA = "workspace-wmt19-translation-speech-token-input-v1"
_MOSS_DATASET_ID = "wmt19-moss-translation-speech-v1"
_SPARK_DATASET_ID = "wmt19-spark-translation-speech-v2"
_PROMPT_COST_NAME = "qwen_pair_max_prompt_tokens"
QWEN_PROMPT_MODEL = _qwen_translation_speech.DEFAULT_MODEL
QWEN_PROMPT_MODEL_REVISION = _qwen_translation_speech.DEFAULT_MODEL_REVISION

CostSource = Sequence[int] | Callable[[Any], int]


class SpeechProviderFactory(Protocol):
    def __call__(self, device: str, /) -> Any: ...


type SpeechProviderFactoryBuilder = Callable[..., SpeechProviderFactory]


@dataclass(frozen=True)
class WMT19TranslationSpeech:
    """One backend-specific speech store aligned with one translation branch."""

    source: WMT19TranslationLanguage
    root: str | PathLike[str] | None = None
    staging_dir: str | PathLike[str] | None = None
    speaker_ids: tuple[str, ...] | None = None
    speaker_seed: int | None = None
    qwen_lineage: str | None = None
    provider: str = DEFAULT_PROVIDER
    reference_seconds: float | None = None
    reference_audio: str | PathLike[str] | None = None
    reference_text: str | None = None
    reference_id: str = DEFAULT_PROMPT_ID
    load_vllm: bool = False
    max_concurrency: int = 1
    _bound_provider: SpeechProviderFactory | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.source, WMT19TranslationLanguage):
            raise TypeError("translation speech source must be a language branch.")
        if not isinstance(self.provider, str):
            raise TypeError("translation speech provider must be a string.")
        if self.provider not in {
            _QWEN_PROVIDER,
            _MOSS_PROVIDER,
            _SPARK_PROVIDER,
            *_COSYVOICE_PROVIDERS,
        }:
            available = ", ".join(
                (_QWEN_PROVIDER, _MOSS_PROVIDER, _SPARK_PROVIDER, *_COSYVOICE_PROVIDERS)
            )
            raise ValueError(
                f"Unsupported WMT19 translation speech provider {self.provider!r}; "
                f"available providers: {available}."
            )
        _cosyvoice_batching(self.provider, self.load_vllm, self.max_concurrency)
        if self.provider == _QWEN_PROVIDER:
            if self.qwen_lineage is None:
                raise ValueError(
                    "Qwen translation speech lineage must be resolved before construction."
                )
            _speaker_options(self.speaker_ids, self.speaker_seed)
            resource = self._qwen_resource()
            if not resource.speaker_seeded and self.speaker_seed is not None:
                raise ValueError(
                    f"Qwen translation speech lineage {resource.lineage!r} "
                    "does not accept speaker_seed."
                )
            if self.reference_seconds is not None:
                raise ValueError("Qwen translation speech does not accept reference_seconds.")
            if self.reference_audio is not None or self.reference_text is not None:
                raise ValueError("Qwen translation speech does not accept reference audio.")
            _legacy_reference_id(self.provider, self.reference_id)
        elif self.provider == _MOSS_PROVIDER:
            _reject_qwen_lineage(self.provider, self.qwen_lineage)
            if self.speaker_ids is not None or self.speaker_seed is not None:
                raise ValueError("MOSS translation speech does not accept speaker options.")
            _positive_float("reference_seconds", self.reference_seconds)
            if self.reference_audio is not None or self.reference_text is not None:
                raise ValueError("MOSS translation speech does not accept bootstrap reference.")
            _legacy_reference_id(self.provider, self.reference_id)
        elif self.provider == _SPARK_PROVIDER:
            _reject_qwen_lineage(self.provider, self.qwen_lineage)
            if self.speaker_ids is not None or self.speaker_seed is not None:
                raise ValueError("Spark translation speech does not accept speaker options.")
            if self.reference_seconds is not None:
                raise ValueError("Spark translation speech does not accept reference_seconds.")
            _spark_reference(self.reference_audio, self.reference_text)
            _reference_id(self.provider, self.reference_id)
        else:
            _reject_qwen_lineage(self.provider, self.qwen_lineage)
            if self.speaker_ids is not None or self.speaker_seed is not None:
                raise ValueError("CosyVoice translation speech does not accept speaker options.")
            _positive_float("reference_seconds", self.reference_seconds)
            if self.reference_audio is not None and not isinstance(
                self.reference_audio,
                (str, PathLike),
            ):
                raise TypeError("CosyVoice translation speech reference_audio must be path-like.")
            if self.reference_text is not None and (
                not isinstance(self.reference_text, str) or not self.reference_text.strip()
            ):
                raise ValueError(
                    "CosyVoice translation speech reference_text must be non-empty when set."
                )
            if not isinstance(self.reference_id, str) or not self.reference_id.strip():
                raise ValueError("CosyVoice translation speech reference_id must be non-empty.")
        if self._bound_provider is not None:
            _provider_contract(self._bound_provider)

    @property
    def output_dir(self) -> Path:
        """Return this branch's independent canonical speech root."""

        if self.root is None:
            base = self._default_root()
        else:
            base = Path(self.root).expanduser()
            if self.provider != _QWEN_PROVIDER:
                base /= self.provider
        return base / "branches" / self.source.branch_id

    @property
    def resolved_qwen_lineage(self) -> str | None:
        """Return the selected logical Qwen lineage, if this is a Qwen view."""

        if self.provider != _QWEN_PROVIDER:
            return None
        return self._qwen_resource().lineage

    def bind(self, provider_factory: SpeechProviderFactory) -> WMT19TranslationSpeech:
        """Return the same logical branch with an explicit provider factory."""

        _provider_contract(provider_factory)
        return replace(self, _bound_provider=provider_factory)

    def tokenize(
        self,
        tokenizer: str = "bicodec",
        *,
        root: str | PathLike[str] | None = None,
    ) -> TokenizedView[WMT19TranslationSpeech]:
        """Derive one aligned source/target tokenizer view from this speech branch."""

        canonical = None if root is None else Path(root).expanduser()
        return TokenizedView(self, tokenizer, canonical)

    def prompt_costs(
        self,
        *,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
    ) -> CostSource:
        """Return the pinned Qwen prompt-cost estimator for this resource."""

        if self.provider != _QWEN_PROVIDER:
            raise ValueError("prompt costs are only available for Qwen translation speech.")
        return _qwen_translation_speech.QwenSpeechPromptCost(
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    @property
    def input_id(self) -> str:
        """Return the stable materializer input identity without opening data."""

        return self._input_id()

    @property
    def dataset_id(self) -> str:
        """Return this branch's stable materialized dataset identity."""

        return f"{self._dataset_id()}:{self.source.branch_id}"

    def load(self) -> MapStyleABC:
        """Open the fixed, read-filtered waveform prefix visible now."""

        provider = self._provider()
        dataset = self._binding(
            MaterializedViewAccess.READ,
            provider=provider,
            selection=True,
        ).open()
        return _WaveformDataset(dataset, self._roles())

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> MapStyleABC:
        """Open the unfiltered growing waveform prefix for this branch."""

        provider = self._provider()
        dataset = self._binding(
            MaterializedViewAccess.READ,
            provider=provider,
        ).open_live(
            timeout=timeout,
            poll_interval=poll_interval,
        )
        return _WaveformDataset(dataset, self._roles())

    def status(self) -> MaterializationStatus:
        """Inspect committed speech coverage without loading a TTS backend."""

        translation_root = self.source.resource.output_dir
        translation_catalog = translation_root / "sources.json"
        if self.output_dir.exists() and not translation_catalog.is_file():
            raise FileNotFoundError(
                f"translation source catalog does not exist: {translation_catalog}"
            )
        if not self.output_dir.exists():
            return MaterializationStatus(
                output_dir=self.output_dir,
                expected_samples=None,
                completed_samples=0,
                sealed=False,
            )
        return self._binding(
            MaterializedViewAccess.READ,
            provider=self._provider(),
        ).status()

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> MaterializedViewBinding:
        descriptor = audio_tokenizer_binding(tokenizer)
        output_dir = self._token_output_dir(descriptor.preset, root=root)
        staging_base = (
            dynamic_home()
            / "anydataset"
            / "materialize"
            / self._resource_dir()
            / _path_component(self.source.resource.split)
            / "tokenizer"
            / descriptor.preset
            / "branches"
            / self.source.branch_id
        )
        complete = self._without_filter()
        roles = self._roles()
        return MaterializedViewBinding(
            output_dir=output_dir,
            access=MaterializedViewAccess.READ,
            staging_dir=tokenization_staging_dir(
                staging_base,
                custom_root=(output_dir if root is not None or self.root is not None else None),
            ),
            split=self.source.resource.split,
            dataset_id=f"{self._dataset_id()}:{self.source.branch_id}",
            dataset_factory=_TranslationSpeechFactory(complete),
            selection_factory=(
                None
                if self.source.resource.filter_revision is None
                else _TranslationSpeechFactory(self)
            ),
            input_id=_token_input_id(complete),
            provider_id=descriptor.provider_id,
            output=descriptor.output,
            keep_schema=_text_schema(roles),
            schema=_speech_schema(roles, descriptor.output, speaker=False),
        )

    def produce(
        self,
        *,
        device: str | Sequence[str] = "auto",
        max_new_samples: int | None = None,
        batch_size: int | None = None,
        fragment_samples: int = DEFAULT_FRAGMENT_SAMPLES,
        costs: CostSource | None = None,
        max_batch_memory: int | None = None,
        cost_batching: CostBatching | None = None,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        write_workers: int = DEFAULT_WRITE_WORKERS,
        write_prefetch: int | None = None,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
    ) -> MaterializationStatus:
        """Run one bounded backend-specific speech producer step."""

        descriptor = self._provider(
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        entry = _runtime_bindings.speech_entry(self.provider)
        explicit = (
            None
            if self._bound_provider is None
            else _runtime.Entry(
                key=entry.key,
                capability=entry.capability,
                base=self._bound_provider,
            )
        )
        resolved = _runtime.resolve(
            entry,
            device,
            explicit=explicit,
            overrides=_runtime_bindings.SPEECH_OVERRIDES,
        )
        provider = (
            cast(SpeechProviderFactory, resolved.implementations[0])
            if explicit is not None
            else self._provider(
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                builder=cast(SpeechProviderFactoryBuilder, resolved.implementations[0]),
            )
        )
        if _provider_contract(provider) != _provider_contract(descriptor):
            raise ValueError(
                f"runtime implementation for {entry.key!r} changed the published "
                "speech provider contract."
            )
        options = ViewMaterializationOptions(
            batch_size=self._batch_size(batch_size),
            fragment_samples=fragment_samples,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
            work_metrics={
                "audio_seconds": _speech_audio_seconds,
                "codec_token_equivalent": _speech_codec_token_equivalent,
            },
        )
        if costs is not None:
            options = replace(
                options,
                costs=costs,
                cost_name=self._cost_name(),
            )
        if max_batch_memory is not None:
            options = replace(options, max_batch_memory=max_batch_memory)
        if (
            cost_batching is None
            and max_batch_memory is not None
            and self.provider == _QWEN_PROVIDER
        ):
            options = replace(options, cost_batching=DEFAULT_QWEN_COST_BATCHING)
        elif cost_batching is not None:
            options = replace(options, cost_batching=cost_batching)
        return self._binding(
            MaterializedViewAccess.WRITE,
            provider=provider,
            provider_factory=provider,
        ).produce(
            options,
            device=resolved.devices,
            max_new_samples=max_new_samples,
        )

    def _provider(
        self,
        *,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
        builder: SpeechProviderFactoryBuilder | None = None,
    ) -> SpeechProviderFactory:
        if self._bound_provider is not None:
            if cache_dir is not None or local_files_only is not True:
                raise ValueError(
                    "cache options cannot override an explicitly bound speech provider."
                )
            return self._bound_provider
        if self.provider == _QWEN_PROVIDER:
            factory = QwenSpeechProviderFactory if builder is None else builder
            return factory(
                self._speaker_ids(),
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        source_role, target_role = self._roles()
        if self.provider == _MOSS_PROVIDER:
            factory = MossProviderFactory if builder is None else builder
            return factory(
                reference_seconds=self.reference_seconds,
                source_role=source_role,
                target_role=target_role,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        if self.provider in _COSYVOICE_PROVIDERS:
            factory = CosyVoiceProviderFactory if builder is None else builder
            return factory(
                provider=self.provider,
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
        if self.reference_audio is None or self.reference_text is None:
            raise RuntimeError("Spark reference options were not initialized.")
        factory = SparkProviderFactory if builder is None else builder
        return factory(
            reference_audio=self.reference_audio,
            reference_text=self.reference_text,
            reference_id=self.reference_id,
            source_role=source_role,
            target_role=target_role,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    def _binding(
        self,
        access: MaterializedViewAccess,
        *,
        provider: SpeechProviderFactory,
        provider_factory: SpeechProviderFactory | None = None,
        selection: bool = False,
    ) -> MaterializedModalityBinding | MaterializedSampleBinding:
        output, provider_id = _provider_contract(provider)
        source_role, target_role = self._roles()
        if self.provider != _QWEN_PROVIDER and output is not AudioView.WAVEFORM:
            raise ValueError(
                "Reference-conditioned translation speech providers must output waveform audio."
            )
        common = {
            "output_dir": self.output_dir,
            "access": access,
            "dataset_factory": self._input_factory(),
            "selection_factory": self._selection_factory() if selection else None,
            "staging_dir": self._staging_dir(),
            "split": self.source.resource.split,
            "dataset_id": f"{self._dataset_id()}:{self.source.branch_id}",
            "input_id": self._input_id(),
            "provider_id": provider_id,
            "output": output,
            "provider_factory": provider_factory,
        }
        if self.provider != _QWEN_PROVIDER:
            return MaterializedSampleBinding(
                keep_schema=(
                    moss_text_schema(source_role, target_role)
                    if self.provider == _MOSS_PROVIDER
                    else _text_schema((source_role, target_role))
                ),
                schema=(
                    moss_waveform_schema(source_role, target_role)
                    if self.provider == _MOSS_PROVIDER
                    else _speech_schema(
                        (source_role, target_role),
                        AudioView.WAVEFORM,
                        speaker=False,
                    )
                ),
                **common,
            )
        roles = frozenset((source_role, target_role))
        return MaterializedModalityBinding(
            keep_schema=_text_schema(roles),
            schema=_speech_schema(roles, output, speaker=True),
            roles=roles,
            **common,
        )

    def _input_factory(self) -> Callable[[], MapStyleABC]:
        if self.provider != _QWEN_PROVIDER:
            return _TranslationInputFactory(self.source)
        return _SpeechInputFactory(
            source=self.source,
            roles=self._roles(),
            speaker_ids=self._speaker_ids(),
            speaker_seed=self._speaker_seed(),
            speaker_mode=self._qwen_resource().speaker_mode,
        )

    def _selection_factory(self) -> Callable[[], Any] | None:
        if self.source.resource.filter_revision is None:
            return None
        return _TranslationSelectionFactory(self.source)

    def _roles(self) -> tuple[Role, Role]:
        branch = self.source._branch()
        return branch.source_role, branch.target_role

    def _input_id(self) -> str:
        branch = self.source._branch()
        payload = {
            "schema": self._input_schema(),
            "translation": {
                "dataset_id": TRANSLATION_DATASET_ID,
                "provider_id": TRANSLATION_PROVIDER_ID,
                "qualified_branch": branch.qualified_id,
                "request_id": branch.request_factory.input_id,
            },
        }
        if self.provider == _QWEN_PROVIDER:
            resource = self._qwen_resource()
            assignment: dict[str, object] = {
                "mode": resource.speaker_identity_mode,
                "speaker_ids": self._speaker_ids(),
            }
            if resource.speaker_seeded:
                assignment["seed"] = self._speaker_seed()
            payload["speaker_assignment"] = assignment
        elif self.provider == _MOSS_PROVIDER:
            source_role, target_role = self._roles()
            payload["paired_reference"] = {
                "source_role": source_role.value,
                "target_role": target_role.value,
                "target_reference": "generated-source-waveform",
            }
        elif self.provider in _COSYVOICE_PROVIDERS:
            source_role, target_role = self._roles()
            payload["paired_reference"] = {
                "source_role": source_role.value,
                "target_role": target_role.value,
                "reference_id": self.reference_id,
                "source_reference": "seed-prompt-audio-and-text",
                "target_reference": "generated-source-waveform-and-text",
            }
        else:
            source_role, target_role = self._roles()
            payload["paired_reference"] = {
                "source_role": source_role.value,
                "target_role": target_role.value,
                "reference_id": self.reference_id,
                "source_reference": "explicit-bootstrap-audio",
                "target_reference": "generated-source-waveform",
            }
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        prefix = self._input_prefix()
        return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"

    def _staging_dir(self) -> Path:
        if self.staging_dir is None:
            base = (
                dynamic_home()
                / "anydataset"
                / "materialize"
                / self._resource_dir()
                / _path_component(self.source.resource.split)
            )
        else:
            base = Path(self.staging_dir).expanduser()
            if self.provider != _QWEN_PROVIDER:
                base /= self.provider
        return base / "branches" / self.source.branch_id

    def _default_root(self) -> Path:
        home = qwen_tts_datasets_home() if self.provider == _QWEN_PROVIDER else datasets_home()
        return home / self._resource_dir() / _path_component(self.source.resource.split)

    def _token_output_dir(
        self,
        tokenizer: str,
        *,
        root: str | Path | None,
    ) -> Path:
        if root is not None:
            return Path(root).expanduser()
        base = self._default_root() if self.root is None else Path(self.root).expanduser()
        if self.provider != _QWEN_PROVIDER and self.root is not None:
            base /= self.provider
        return base / "tokenizer" / tokenizer / "branches" / self.source.branch_id

    def _without_filter(self) -> WMT19TranslationSpeech:
        if self.source.resource.filter_revision is None:
            return self
        source = replace(
            self.source,
            resource=self.source.resource.filter(None),
        )
        return replace(self, source=source)

    def _resource_dir(self) -> Path:
        if self.provider == _QWEN_PROVIDER:
            return self._qwen_resource().relative_dir
        if self.provider == _MOSS_PROVIDER:
            return _MOSS_RESOURCE_DIR
        if self.provider in _COSYVOICE_PROVIDERS:
            return (
                _COSYVOICE_RESOURCE_ROOT
                / self.provider
                / "machine_translation"
                / "qwen3-0.6b-source-reference-v1"
            )
        return _SPARK_RESOURCE_DIR

    def _dataset_id(self) -> str:
        if self.provider == _QWEN_PROVIDER:
            return self._qwen_resource().dataset_id
        if self.provider == _MOSS_PROVIDER:
            return _MOSS_DATASET_ID
        if self.provider in _COSYVOICE_PROVIDERS:
            return f"wmt19-{self.provider}-translation-speech-v1"
        return _SPARK_DATASET_ID

    def _input_schema(self) -> str:
        if self.provider == _QWEN_PROVIDER:
            return self._qwen_resource().input_schema
        if self.provider == _MOSS_PROVIDER:
            return _MOSS_INPUT_SCHEMA
        if self.provider in _COSYVOICE_PROVIDERS:
            return _COSYVOICE_INPUT_SCHEMA
        return _SPARK_INPUT_SCHEMA

    def _input_prefix(self) -> str:
        if self.provider == _QWEN_PROVIDER:
            return self._qwen_resource().input_prefix
        if self.provider == _MOSS_PROVIDER:
            return "wmt19-translation-moss-speech-v1"
        if self.provider in _COSYVOICE_PROVIDERS:
            return f"wmt19-translation-{self.provider}-speech-v1"
        return "wmt19-translation-spark-speech-v2"

    def _speaker_ids(self) -> tuple[str, ...]:
        if self.provider != _QWEN_PROVIDER:
            raise RuntimeError("Reference-conditioned translation speech has no speaker ids.")
        return DEFAULT_SPEAKERS if self.speaker_ids is None else self.speaker_ids

    def _speaker_seed(self) -> int | None:
        if self.provider != _QWEN_PROVIDER:
            raise RuntimeError("Reference-conditioned translation speech has no speaker seed.")
        resource = self._qwen_resource()
        if not resource.speaker_seeded:
            return None
        return DEFAULT_SPEAKER_SEED if self.speaker_seed is None else self.speaker_seed

    def _qwen_resource(self) -> TranslationSpeechResource:
        if self.provider != _QWEN_PROVIDER:
            raise RuntimeError("Reference-conditioned translation speech has no Qwen lineage.")
        lineage = self.qwen_lineage
        if lineage is None:
            raise RuntimeError("Qwen translation speech lineage was not frozen at construction.")
        return translation_speech_resource(lineage)

    def _batch_size(self, value: int | None) -> int:
        if value is not None:
            return value
        if self.provider == _QWEN_PROVIDER:
            return DEFAULT_BATCH_SIZE
        if self.provider in _COSYVOICE_PROVIDERS:
            return self.max_concurrency
        return 1

    def _cost_name(self) -> str:
        if self.provider == _QWEN_PROVIDER:
            return _PROMPT_COST_NAME
        return f"{self.provider}_pair_cost"


@dataclass(frozen=True)
class WMT19TranslationSpeechCollection:
    """Fixed waveform view over selected generated-translation directions."""

    source: WMT19Translations
    target_languages: tuple[Lang, ...] = (Lang.EN, Lang.ZH)
    root: str | PathLike[str] | None = None
    staging_dir: str | PathLike[str] | None = None
    provider: str = DEFAULT_PROVIDER
    speaker_ids: tuple[str, ...] | None = None
    speaker_seed: int | None = None
    qwen_lineage: str | None = None
    reference_seconds: float | None = None
    reference_audio: str | PathLike[str] | None = None
    reference_text: str | None = None
    reference_id: str = DEFAULT_PROMPT_ID
    load_vllm: bool = False
    max_concurrency: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.source, WMT19Translations):
            raise TypeError("translation speech collection source must be WMT19Translations.")
        if not isinstance(self.target_languages, tuple) or not self.target_languages:
            raise ValueError("translation speech target_languages must be a non-empty tuple.")
        if any(not isinstance(language, Lang) for language in self.target_languages):
            raise TypeError("translation speech target_languages must contain Lang values.")
        if len(set(self.target_languages)) != len(self.target_languages):
            raise ValueError("translation speech target_languages must be unique.")
        if self.provider == _QWEN_PROVIDER:
            if self.qwen_lineage is None:
                raise ValueError(
                    "Qwen translation speech lineage must be resolved before construction."
                )
            translation_speech_resource(self.qwen_lineage)

    def load(self) -> MapStyleABC:
        """Open one fixed committed prefix across the requested directions."""

        datasets: list[tuple[str, MapStyleABC]] = []
        try:
            for language in self.target_languages:
                speech = self.source.language(language).synthesize(
                    self.provider,
                    root=self.root,
                    staging_dir=self.staging_dir,
                    speaker_ids=self.speaker_ids,
                    speaker_seed=self.speaker_seed,
                    qwen_lineage=self.qwen_lineage,
                    reference_seconds=self.reference_seconds,
                    reference_audio=self.reference_audio,
                    reference_text=self.reference_text,
                    reference_id=self.reference_id,
                    load_vllm=self.load_vllm,
                    max_concurrency=self.max_concurrency,
                )
                datasets.append((speech.source.branch_id, speech.load()))
            return _DirectionalDataset(tuple(datasets))
        except BaseException:
            for _branch_id, dataset in datasets:
                _close(dataset)
            raise


def translation_speech_dataset(
    *,
    provider: str = DEFAULT_PROVIDER,
    root: str | PathLike[str] | None = None,
    translation_root: str | PathLike[str] | None = None,
    staging_dir: str | PathLike[str] | None = None,
    translation_staging_dir: str | PathLike[str] | None = None,
    split: str = "train",
    filter: str | None = "default",
    target_languages: Sequence[Lang | str] = (Lang.EN, Lang.ZH),
    speaker_ids: Sequence[str] | None = None,
    speaker_seed: int | None = None,
    qwen_lineage: str | None = None,
    reference_seconds: float | None = None,
    reference_audio: str | PathLike[str] | None = None,
    reference_text: str | None = None,
    reference_id: str = DEFAULT_PROMPT_ID,
    load_vllm: bool = False,
    max_concurrency: int = 1,
) -> WMT19TranslationSpeechCollection:
    """Build one training-facing bidirectional translation-speech resource."""

    resolved_lineage = (
        translation_speech_resource(qwen_lineage).lineage
        if provider == _QWEN_PROVIDER
        else qwen_lineage
    )
    return WMT19TranslationSpeechCollection(
        source=translations(
            root=translation_root,
            staging_dir=translation_staging_dir,
            split=split,
            filter=filter,
        ),
        target_languages=tuple(Lang(language) for language in target_languages),
        root=root,
        staging_dir=staging_dir,
        provider=provider,
        speaker_ids=None if speaker_ids is None else tuple(speaker_ids),
        speaker_seed=speaker_seed,
        qwen_lineage=resolved_lineage,
        reference_seconds=reference_seconds,
        reference_audio=reference_audio,
        reference_text=reference_text,
        reference_id=reference_id,
        load_vllm=load_vllm,
        max_concurrency=max_concurrency,
    )


def translation_speech(
    *,
    split: str,
    source: Lang | str,
    target: Lang | str,
) -> WMT19TranslationSpeech:
    """Select one independently materialized WMT19 translation-speech branch."""

    return translation(split=split, source=source, target=target).synthesize("qwen")


MATERIALIZED_ASSETS = (
    MaterializedAssetDeclaration.create(
        "datasets/wmt19/translation/speech",
        variants=(
            {"split": "train", "source": "zh", "target": "en"},
            {"split": "train", "source": "en", "target": "zh"},
        ),
        factory=translation_speech,
    ),
)


class _DirectionalDataset(MapStyleABC):
    """Concatenate fixed direction prefixes without hiding their identities."""

    def __init__(self, datasets: tuple[tuple[str, MapStyleABC], ...]) -> None:
        if not datasets:
            raise ValueError("directional speech dataset requires at least one branch.")
        self._datasets = datasets
        self._lengths = tuple(len(dataset) for _branch_id, dataset in datasets)
        self._closed = False

    def __len__(self) -> int:
        self._ensure_open()
        return sum(self._lengths)

    def __getitem__(self, index: int) -> Sample:
        _branch_id, dataset, local_index = self._locate(index)
        return dataset[local_index]

    def cost_row(self, index: int) -> Any:
        _branch_id, dataset, local_index = self._locate(index)
        method = getattr(dataset, "cost_row", None)
        return method(local_index) if callable(method) else dataset[local_index]

    def sample_id(self, index: int) -> str:
        branch_id, dataset, local_index = self._locate(index)
        identity = cast(SampleIdentity, dataset)
        value = identity.sample_id(local_index)
        if not isinstance(value, str) or not value:
            raise ValueError("translation speech sample_id() must be a non-empty string.")
        return f"{branch_id}:{value}"

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        return all(bool(getattr(dataset, "sealed", True)) for _, dataset in self._datasets)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _branch_id, dataset in self._datasets:
            _close(dataset)

    def _locate(self, index: int) -> tuple[str, MapStyleABC, int]:
        self._ensure_open()
        count = sum(self._lengths)
        if index < 0:
            index += count
        if index < 0 or index >= count:
            raise IndexError(index)
        for (branch_id, dataset), length in zip(
            self._datasets,
            self._lengths,
            strict=True,
        ):
            if index < length:
                return branch_id, dataset, index
            index -= length
        raise AssertionError("directional speech index resolution failed.")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("translation speech dataset is closed.")


@dataclass(frozen=True)
class _SpeechInputFactory:
    source: WMT19TranslationLanguage
    roles: tuple[Role, Role]
    speaker_ids: tuple[str, ...]
    speaker_seed: int | None
    speaker_mode: Literal["cycle", "random"]

    def __call__(self) -> DatasetUniverse:
        dataset = self.source.open_live()
        try:
            if not isinstance(dataset, SampleIdentity):
                raise TypeError("translation speech input must provide stable sample_id().")
            assignment = SpeakerAssignment(
                self.speaker_ids,
                mode=self.speaker_mode,
                seed=(DEFAULT_SPEAKER_SEED if self.speaker_seed is None else self.speaker_seed),
            )
            wrapped = SpeakerIdDataset(
                dataset,
                {
                    (self.roles[0], Modality.TEXT): assignment,
                    (self.roles[1], Modality.TEXT): assignment,
                },
            )
            index_identity = (
                cast(IndexIdentity, dataset) if isinstance(dataset, IndexIdentity) else None
            )
            result = DatasetUniverse(
                wrapped,
                sample_identity=dataset,
                index_identity=index_identity,
            )
            dataset = None
            return result
        finally:
            _close(dataset)


@dataclass(frozen=True)
class _TranslationInputFactory:
    source: WMT19TranslationLanguage

    def __call__(self) -> MapStyleABC:
        return self.source.open_live()


@dataclass(frozen=True)
class _TranslationSpeechFactory:
    source: WMT19TranslationSpeech

    def __call__(self) -> MapStyleABC:
        return self.source.load()


@dataclass(frozen=True)
class _TranslationSelectionFactory:
    source: WMT19TranslationLanguage

    def __call__(self) -> Any:
        return self.source._branch().selection_factory()


class _WaveformDataset(MapStyleABC):
    """Decode physical audio files while preserving store lineage and growth."""

    def __init__(self, dataset: MapStyleABC, roles: Sequence[Role]) -> None:
        self._dataset = dataset
        self._roles = tuple(roles)
        self._closed = False

    def __len__(self) -> int:
        self._ensure_open()
        return len(self._dataset)

    def __getitem__(self, index: int) -> Sample:
        self._ensure_open()
        return _decode_sample(self._dataset[index], self._roles)

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._ensure_open()
        getitems = getattr(self._dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(indexes)
            if not isinstance(values, Sequence):
                raise TypeError("speech input batch must return a sequence.")
            samples = list(cast(Sequence[Sample], values))
        else:
            samples = [self._dataset[index] for index in indexes]
        if len(samples) != len(indexes):
            raise ValueError("speech input batch returned the wrong sample count.")
        return [_decode_sample(sample, self._roles) for sample in samples]

    def sample_id(self, index: int) -> str:
        self._ensure_open()
        identity = cast(SampleIdentity, self._dataset)
        value = identity.sample_id(index)
        if not isinstance(value, str) or not value:
            raise ValueError("speech sample_id() must return a non-empty string.")
        return value

    def global_index(self, index: int) -> int:
        self._ensure_open()
        method = getattr(self._dataset, "global_index", None)
        if not callable(method):
            return index
        value = method(index)
        if type(value) is not int:
            raise TypeError("speech global_index() must return an integer.")
        return value

    def cost_row(self, index: int) -> Any:
        self._ensure_open()
        method = getattr(self._dataset, "cost_row", None)
        return method(index) if callable(method) else self._dataset[index]

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        value = getattr(self._dataset, "sealed", True)
        if type(value) is not bool:
            raise TypeError("speech dataset sealed must be a boolean.")
        return value

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _close(self._dataset)

    def __enter__(self) -> _WaveformDataset:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("translation speech dataset is closed.")


def _provider_contract(
    provider: SpeechProviderFactory,
) -> tuple[AudioView, str]:
    output = getattr(provider, "output", None)
    if not isinstance(output, AudioView):
        raise TypeError("speech provider output must be an AudioView.")
    provider_id = getattr(provider, "provider_id", None)
    if not isinstance(provider_id, str) or not provider_id:
        raise ValueError("speech provider_id must be a non-empty string.")
    if not callable(provider):
        raise TypeError("speech provider factory must be callable.")
    return output, provider_id


def _token_input_id(source: WMT19TranslationSpeech) -> str:
    output, provider_id = _provider_contract(source._provider())
    payload = {
        "schema": _TOKEN_INPUT_SCHEMA,
        "speech": {
            "dataset_id": f"{source._dataset_id()}:{source.source.branch_id}",
            "input_id": source._input_id(),
            "provider_id": provider_id,
            "output": output.value,
        },
        "reader": "decoded-waveform-v1",
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"wmt19-translation-speech-token-input-v1:{hashlib.sha256(encoded).hexdigest()}"


def _text_schema(roles: Iterable[Role]) -> Schema:
    requirement = TextReq(
        views=frozenset({TextView.TEXT}),
        meta=frozenset({TextMeta.LANG}),
    )
    return {(role, Modality.TEXT): requirement for role in roles}


def _speech_schema(
    roles: Iterable[Role],
    output: AudioView,
    *,
    speaker: bool,
) -> Schema:
    values = tuple(roles)
    meta = {AudioMeta.DURATION}
    if speaker:
        meta.add(AudioMeta.SPEAKER_ID)
    requirement = AudioReq(
        views=frozenset({output}),
        meta=frozenset(meta),
    )
    return {
        **_text_schema(values),
        **{(role, Modality.AUDIO): requirement for role in values},
    }


def _speech_audio_seconds(sample: Any) -> float:
    return sum(_speech_audio_durations(sample))


def _speech_codec_token_equivalent(sample: Any) -> int:
    return sum(round(duration * 12) for duration in _speech_audio_durations(sample))


def _speech_audio_durations(sample: Any) -> tuple[float, ...]:
    if not isinstance(sample, Mapping):
        raise TypeError("translation speech work metric expects a sample mapping.")
    durations: list[float] = []
    for ref, item in sample.items():
        if not isinstance(ref, tuple) or len(ref) != 2 or ref[1] is not Modality.AUDIO:
            continue
        if not isinstance(item, AudioItem):
            raise TypeError(f"translation speech sample has invalid audio at {ref!r}.")
        duration = item.meta.get(AudioMeta.DURATION)
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration < 0:
            raise ValueError(f"translation speech audio at {ref!r} has invalid duration metadata.")
        durations.append(float(duration))
    if not durations:
        raise ValueError("translation speech sample contains no audio duration metadata.")
    return tuple(durations)


def _decode_sample(sample: Sample, roles: Sequence[Role]) -> Sample:
    result = dict(sample)
    for role in roles:
        ref = (role, Modality.AUDIO)
        item = result.get(ref)
        if not isinstance(item, AudioItem):
            raise TypeError(f"translation speech sample is missing audio at {ref!r}.")
        if AudioView.WAVEFORM in item.views:
            continue
        payload = item.views.get(AudioView.FILE)
        if payload is None:
            raise ValueError(f"translation speech audio at {ref!r} has no file view.")
        torchaudio = _torchaudio()
        waveform, sample_rate = torchaudio.load(
            _audio_source(payload),
            channels_first=True,
        )
        sample_rate = int(sample_rate)
        if sample_rate != DEFAULT_SAMPLE_RATE:
            waveform = torchaudio.functional.resample(
                waveform,
                sample_rate,
                DEFAULT_SAMPLE_RATE,
            )
            sample_rate = DEFAULT_SAMPLE_RATE
        duration = item.meta.get(AudioMeta.DURATION)
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration < 0:
            raise ValueError(f"translation speech audio at {ref!r} has invalid duration metadata.")
        expected_samples = round(float(duration) * sample_rate)
        if waveform.shape[-1] < expected_samples:
            raise ValueError(
                f"translation speech audio at {ref!r} is shorter than its duration metadata."
            )
        waveform = waveform[..., :expected_samples]
        result[ref] = AudioItem(
            views={AudioView.WAVEFORM: (waveform, sample_rate)},
            meta=item.meta,
        )
    return result


def _audio_source(value: object) -> BytesIO | str:
    if isinstance(value, FileBytes):
        return BytesIO(value.data)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return BytesIO(bytes(value))
    if isinstance(value, (str, PathLike)):
        return str(Path(value).expanduser())
    raise TypeError("translation speech file view must be bytes or a path.")


def _torchaudio() -> Any:
    try:
        import torchaudio
    except ImportError as exc:
        raise ImportError(
            "Reading Qwen translation speech requires torchaudio with Opus support."
        ) from exc
    return torchaudio


def _speaker_options(
    speaker_ids: tuple[str, ...] | None,
    speaker_seed: int | None,
) -> None:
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


def _legacy_reference_id(provider: str, reference_id: str) -> None:
    if reference_id != DEFAULT_PROMPT_ID:
        raise ValueError(f"{provider} translation speech does not accept reference_id.")


def _reference_id(provider: str, reference_id: str) -> None:
    if not isinstance(reference_id, str) or not reference_id.strip():
        raise ValueError(f"{provider} translation speech reference_id must be non-empty.")


def _reject_qwen_lineage(provider: str, qwen_lineage: str | None) -> None:
    if qwen_lineage is not None:
        raise ValueError(f"{provider} translation speech does not accept qwen_lineage.")


def _cosyvoice_batching(
    provider: str,
    load_vllm: bool,
    max_concurrency: int,
) -> None:
    if not isinstance(load_vllm, bool):
        raise TypeError("translation speech load_vllm must be a bool.")
    if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
        raise TypeError("translation speech max_concurrency must be an integer.")
    if max_concurrency <= 0:
        raise ValueError("translation speech max_concurrency must be positive.")
    if provider not in _COSYVOICE_PROVIDERS:
        if load_vllm or max_concurrency != 1:
            raise ValueError(
                f"{provider} translation speech does not accept CosyVoice batching options."
            )
        return
    if max_concurrency > 1 and not load_vllm:
        raise ValueError("CosyVoice max_concurrency greater than 1 requires load_vllm=True.")


def _spark_reference(
    reference_audio: str | PathLike[str] | None,
    reference_text: str | None,
) -> None:
    if reference_audio is None:
        raise ValueError("Spark translation speech requires reference_audio.")
    if not isinstance(reference_audio, (str, PathLike)):
        raise TypeError("Spark translation speech reference_audio must be path-like.")
    if not str(Path(reference_audio).expanduser()):
        raise ValueError("Spark translation speech reference_audio must be non-empty.")
    if not isinstance(reference_text, str):
        raise TypeError("Spark translation speech requires string reference_text.")
    if not reference_text.strip():
        raise ValueError("Spark translation speech reference_text must be non-empty.")


def _positive_float(name: str, value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"translation speech {name} must be numeric when set.")
    if value <= 0:
        raise ValueError(f"translation speech {name} must be positive when set.")


def _path_component(value: str) -> str:
    component = "".join(character if character.isalnum() else "-" for character in value)
    result = component.strip("-")
    if not result:
        raise ValueError("translation speech split must contain a path-safe character.")
    return result


def _close(value: object | None) -> None:
    if value is None:
        return
    close = getattr(value, "close", None)
    if callable(close):
        close()


__all__ = [
    "CostSource",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_FRAGMENT_SAMPLES",
    "DEFAULT_PROVIDER",
    "DEFAULT_SPEAKERS",
    "DEFAULT_SPEAKER_SEED",
    "QWEN_PROMPT_MODEL",
    "QWEN_PROMPT_MODEL_REVISION",
    "QWEN_LINEAGES",
    "WMT19TranslationSpeechCollection",
    "WMT19TranslationSpeech",
    "translation_speech_dataset",
    "translation_speech",
]
