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
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

from anydataset import Lang
from anydataset.dataset import (
    AudioWaveformView,
    CostBatching,
    DatasetUniverse,
    IndexIdentity,
    MapStyleABC,
    NamespacedConcatDataset,
    SampleIdentity,
    SelectionView,
)
from anydataset.dataset.speaker import SpeakerAssignment, SpeakerIdDataset
from anydataset.filter import (
    BoundFilterPipeline,
    DecisionSource,
    DecisionStatus,
    DecisionView,
)
from anydataset.runtime import resolve_devices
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
    Modality,
    Role,
    Schema,
    TextMeta,
    TextReq,
    TextView,
)

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.assets import MaterializedAssetDeclaration
from zhuyin.datasets._tokenization import TokenizedView
from zhuyin.datasets._tokenization import staging_dir as tokenization_staging_dir
from zhuyin.datasets.speech_quality import (
    SPEECH_DECISION_SAMPLES,
    SpeechQualityProfile,
    speech_quality_pipeline,
)
from zhuyin.env import datasets_home, dynamic_home

from . import _qwen_translation_speech
from ._cosyvoice import DEFAULT_PROMPT_ID
from ._filter_policy import Stage, policy
from ._qwen_tts_resource import (
    QWEN_TRANSLATION_SPEECH_LINEAGES,
    TranslationSpeechResource,
    translation_speech_resource,
)
from ._translation_speech_decision import (
    decision_input_id as speech_quality_input_id,
)
from ._translation_speech_provider import (
    DEFAULT_SPEAKER_SEED,
    DEFAULT_SPEAKERS,
    SpeechProviderFactory,
    TranslationSpeechProviderBinding,
    translation_speech_provider_binding,
)
from ._translation_speech_provider import QWEN_PROVIDER as _QWEN_PROVIDER
from ._translation_speech_provider import provider_contract as _provider_contract
from .translation import (
    DEFAULT_DATASET_ID as TRANSLATION_DATASET_ID,
)
from .translation import (
    DEFAULT_FRAGMENT_SAMPLES as TRANSLATION_DECISION_SAMPLES,
)
from .translation import (
    DEFAULT_PROVIDER_ID as TRANSLATION_PROVIDER_ID,
)
from .translation import (
    WMT19TranslationDirection,
    WMT19Translations,
    translation,
    translation_pair,
    translations,
)
from .wmt19 import Filter

DEFAULT_BATCH_SIZE = 32
DEFAULT_FRAGMENT_SAMPLES = 64
DEFAULT_WRITE_WORKERS = 1
DEFAULT_QWEN_COST_BATCHING = CostBatching(oldest_pending_policy="include")
DEFAULT_PROVIDER = "cosyvoice3"
QWEN_LINEAGES = QWEN_TRANSLATION_SPEECH_LINEAGES
_TOKEN_INPUT_SCHEMA = "workspace-wmt19-translation-speech-token-input-v1"
_WAVEFORM_VIEW = "waveform"
_QWEN_READER_IDENTITY_IGNORE_KEYS = frozenset({"dataset_id"})
QWEN_PROMPT_MODEL = _qwen_translation_speech.DEFAULT_MODEL
QWEN_PROMPT_MODEL_REVISION = _qwen_translation_speech.DEFAULT_MODEL_REVISION

CostSource = Sequence[int] | Callable[[Any], int]


@dataclass(frozen=True)
class SpeechQualityDecisions:
    """Published stage decisions and their fixed ordered intersection."""

    pipeline: BoundFilterPipeline
    stages: tuple[DecisionView, ...]

    def status(self) -> DecisionStatus:
        statuses = tuple(stage.status() for stage in self.stages)
        if not statuses:
            raise RuntimeError("speech-quality decision pipeline has no stages.")
        totals = {status.total_samples for status in statuses}
        if len(totals) != 1:
            raise RuntimeError("speech-quality stages disagree on their sample universe.")
        completed = min(status.completed_samples for status in statuses)
        selected = self.open()
        try:
            accepted = len(selected)
        finally:
            _close(selected)
        if accepted > completed:
            raise RuntimeError("speech-quality selection exceeds common decision coverage.")
        return DecisionStatus(
            total_samples=next(iter(totals)),
            completed_samples=completed,
            counts=MappingProxyType({"accept": accepted, "reject": completed - accepted}),
        )

    def produce(self, **options: Any) -> DecisionStatus:
        for stage in self.stages:
            status = stage.status()
            if status.completed_samples < status.total_samples:
                stage.produce(**options)
        return self.status()

    def open(self) -> MapStyleABC:
        return self.pipeline.open()

    def iter_metrics(self) -> Iterable[Any]:
        return self.stages[0].iter_metrics()


@dataclass(frozen=True)
class WMT19TranslationSpeech:
    """One backend-specific speech store aligned with one translation branch."""

    source: WMT19TranslationDirection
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
    quality_profile: str | None = None
    _bound_provider: SpeechProviderFactory | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.source, WMT19TranslationDirection):
            raise TypeError("translation speech source must be a translation direction.")
        if self.quality_profile is not None:
            _ = _quality_profile(self.quality_profile)
        self._provider_binding()
        if self._bound_provider is not None:
            self._validate_bound_provider(self._bound_provider)

    @property
    def output_dir(self) -> Path:
        """Return this branch's independent canonical speech root."""

        if self.root is None:
            return datasets_home() / self._default_view_dir(_WAVEFORM_VIEW)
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
        """Bind an independently constructed canonical provider descriptor."""

        self._validate_bound_provider(provider_factory)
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

    def quality(
        self,
        profile: SpeechQualityProfile | str,
    ) -> WMT19TranslationSpeech:
        """Return one published speech-quality selection over this speech store."""

        return replace(self, quality_profile=_quality_profile(profile).value)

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
        return AudioWaveformView(
            dataset,
            self._roles(),
            sample_rate=self._waveform_sample_rate(),
            trim_to_duration=True,
        )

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
        return AudioWaveformView(
            dataset,
            self._roles(),
            sample_rate=self._waveform_sample_rate(),
            trim_to_duration=True,
        )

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

    def production_input_status(self) -> MaterializationStatus:
        """Inspect the exact translation selection available to this producer."""

        source = self.source.status()
        if not self._provider_binding().selected_input:
            return source
        if source.completed_samples == 0:
            return _empty_selection_status(source)
        decisions = _translation_filter_decisions(self.source)
        return _selected_materialization_status(
            source,
            decisions.status(),
            ("accept",),
        )

    def selection_status(self) -> MaterializationStatus:
        """Inspect the fixed selection exposed to a downstream tokenizer."""

        source = self.status()
        if self.quality_profile is None:
            return source
        if source.completed_samples == 0:
            return _empty_selection_status(source)
        decisions = self.quality_decisions(self.quality_profile)
        return _selected_materialization_status(
            source,
            decisions.status(),
            ("accept",),
        )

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
            / self._default_view_dir("tokenizer", descriptor.preset)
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
            dataset_id=self._token_dataset_id(),
            dataset_factory=_TranslationSpeechFactory(complete),
            selection_factory=self._token_selection_factory(),
            input_id=_token_input_id(self),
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

        provider = self._provider(
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        devices = resolve_devices(device)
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
            device=devices,
            max_new_samples=max_new_samples,
        )

    def _provider(
        self,
        *,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
    ) -> SpeechProviderFactory:
        if self._bound_provider is not None:
            if cache_dir is not None or local_files_only is not True:
                raise ValueError(
                    "cache options cannot override an explicitly bound speech provider."
                )
            self._validate_bound_provider(self._bound_provider)
            return self._bound_provider
        return self._canonical_provider(
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    def _canonical_provider(
        self,
        *,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
    ) -> SpeechProviderFactory:
        return self._provider_binding().factory(
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    def _validate_bound_provider(self, provider_factory: SpeechProviderFactory) -> None:
        expected = self._canonical_provider()
        actual_contract = _provider_contract(provider_factory)
        expected_contract = _provider_contract(expected)
        if (
            type(provider_factory) is not type(expected)
            or actual_contract != expected_contract
            or getattr(provider_factory, "speaker_ids", None)
            != getattr(expected, "speaker_ids", None)
        ):
            raise ValueError(
                f"provider {self.provider!r} factory does not match canonical "
                f"provider contract {expected_contract!r} and descriptor "
                f"{type(expected).__name__}."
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
        binding = self._provider_binding()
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
            "identity_ignore_keys": (
                _QWEN_READER_IDENTITY_IGNORE_KEYS
                if access is MaterializedViewAccess.READ and binding.is_qwen
                else frozenset()
            ),
        }
        if not binding.is_qwen:
            return MaterializedSampleBinding(
                keep_schema=binding.keep_schema(),
                schema=binding.schema(output),
                **common,
            )
        roles = frozenset(binding.roles)
        return MaterializedModalityBinding(
            keep_schema=binding.keep_schema(),
            schema=binding.schema(output),
            roles=roles,
            **common,
        )

    def _input_factory(self) -> Callable[[], MapStyleABC]:
        binding = self._provider_binding()
        if not binding.is_qwen:
            if binding.selected_input:
                return _SelectedTranslationFactory(self.source)
            return _TranslationInputFactory(self.source)
        return _SpeechInputFactory(
            source=self.source,
            roles=binding.roles,
            speaker_ids=binding.resolved_speaker_ids,
            speaker_seed=binding.resolved_speaker_seed,
            speaker_mode=binding.qwen_resource.speaker_mode,
            selected_input=binding.selected_input,
        )

    def _selection_factory(self) -> Callable[[], MapStyleABC] | None:
        if self.quality_profile is not None:
            return _TranslationSpeechQualitySelectionFactory(self)
        if self._provider_binding().selected_input:
            return None
        if self.source.resource.filter_revision is None:
            return None
        return _TranslationSpeechSelectionFactory(self)

    def _token_selection_factory(self) -> Callable[[], MapStyleABC] | None:
        return self._selection_factory()

    def quality_decisions(
        self,
        profile: SpeechQualityProfile | str,
    ) -> SpeechQualityDecisions:
        """Bind one published speech-quality profile to this waveform branch."""

        return _speech_quality_decisions(self, profile=profile)

    @property
    def quality_input_id(self) -> str:
        """Return the published speech-quality decision universe identity."""

        return _speech_quality_input_id(self)

    def _roles(self) -> tuple[Role, Role]:
        return self.source.direction.source_role, self.source.direction.target_role

    def _input_id(self) -> str:
        binding = self._provider_binding()
        payload = {
            "schema": binding.input_schema,
            "translation": _translation_identity(self.source),
            **binding.input_identity(),
        }
        if binding.selected_input:
            payload["translation"]["selection_id"] = _translation_selection_id(self.source)
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"{binding.input_prefix}:{hashlib.sha256(encoded).hexdigest()}"

    def _staging_dir(self) -> Path:
        if self.staging_dir is None:
            base = (
                dynamic_home()
                / "anydataset"
                / "materialize"
                / self._default_view_dir(_WAVEFORM_VIEW)
            )
            return base
        else:
            base = Path(self.staging_dir).expanduser()
            if self.provider != _QWEN_PROVIDER:
                base /= self.provider
        return base / "branches" / self.source.branch_id

    def _default_view_dir(self, *view: str) -> Path:
        split = _path_component(self.source.resource.split)
        if self.provider == _QWEN_PROVIDER:
            resource = self._qwen_resource()
            return (
                resource.translation_dir
                / "branches"
                / self.source.branch_id
                / resource.speech_dir
                / Path(*view)
                / split
            )
        return self._resource_dir() / Path(*view) / split / "branches" / self.source.branch_id

    def _token_output_dir(
        self,
        tokenizer: str,
        *,
        root: str | Path | None,
    ) -> Path:
        if root is not None:
            return Path(root).expanduser()
        if self.root is None:
            return datasets_home() / self._default_view_dir("tokenizer", tokenizer)
        base = Path(self.root).expanduser()
        if self.provider != _QWEN_PROVIDER:
            base /= self.provider
        return base / "tokenizer" / tokenizer / "branches" / self.source.branch_id

    def _token_dataset_id(self) -> str:
        return f"{self._dataset_id()}:{self.source.branch_id}"

    def _without_filter(self) -> WMT19TranslationSpeech:
        if self.source.resource.filter_revision is None and self.quality_profile is None:
            return self
        source = replace(
            self.source,
            resource=self.source.resource.filter(None),
        )
        return replace(self, source=source, quality_profile=None)

    def _resource_dir(self) -> Path:
        return self._provider_binding().resource_dir

    def _dataset_id(self) -> str:
        return self._provider_binding().dataset_id

    def _input_schema(self) -> str:
        return self._provider_binding().input_schema

    def _input_prefix(self) -> str:
        return self._provider_binding().input_prefix

    def _speaker_ids(self) -> tuple[str, ...]:
        return self._provider_binding().resolved_speaker_ids

    def _speaker_seed(self) -> int | None:
        return self._provider_binding().resolved_speaker_seed

    def _qwen_resource(self) -> TranslationSpeechResource:
        return self._provider_binding().qwen_resource

    def _batch_size(self, value: int | None) -> int:
        return self._provider_binding().default_batch_size if value is None else value

    def _cost_name(self) -> str:
        return self._provider_binding().cost_name

    def _waveform_sample_rate(self) -> int | None:
        return self._provider_binding().waveform_sample_rate

    def _provider_binding(self) -> TranslationSpeechProviderBinding:
        return translation_speech_provider_binding(
            name=self.provider,
            roles=self._roles(),
            qwen_lineage=self.qwen_lineage,
            speaker_ids=self.speaker_ids,
            speaker_seed=self.speaker_seed,
            reference_seconds=self.reference_seconds,
            reference_audio=self.reference_audio,
            reference_text=self.reference_text,
            reference_id=self.reference_id,
            load_vllm=self.load_vllm,
            max_concurrency=self.max_concurrency,
        )


@dataclass(frozen=True)
class WMT19TranslationSpeechCollection:
    """Fixed waveform view over selected generated-translation directions."""

    source: WMT19Translations
    directions: tuple[tuple[Lang, Lang], ...] = (
        (Lang.ZH, Lang.EN),
        (Lang.EN, Lang.ZH),
    )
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
        if not isinstance(self.directions, tuple) or not self.directions:
            raise ValueError("translation speech directions must be a non-empty tuple.")
        if any(
            not isinstance(value, tuple)
            or len(value) != 2
            or any(not isinstance(language, Lang) for language in value)
            for value in self.directions
        ):
            raise TypeError(
                "translation speech directions must contain (source Lang, target Lang) tuples."
            )
        if len(set(self.directions)) != len(self.directions):
            raise ValueError("translation speech directions must be unique.")
        for source, target in self.directions:
            translation_pair(source, target)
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
            for source, target in self.directions:
                speech = self.source.direction(source=source, target=target).synthesize(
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
            return NamespacedConcatDataset(tuple(datasets))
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
    directions: Sequence[tuple[Lang | str, Lang | str]] = (
        (Lang.ZH, Lang.EN),
        (Lang.EN, Lang.ZH),
    ),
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
        directions=_directions(directions),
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


@dataclass(frozen=True)
class _SpeechInputFactory:
    source: WMT19TranslationDirection
    roles: tuple[Role, Role]
    speaker_ids: tuple[str, ...]
    speaker_seed: int | None
    speaker_mode: Literal["cycle", "random"]
    selected_input: bool

    def __call__(self) -> DatasetUniverse:
        factory: Callable[[], MapStyleABC]
        if self.selected_input:
            factory = _SelectedTranslationFactory(self.source)
        else:
            factory = _TranslationInputFactory(self.source)
        dataset = factory()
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
    source: WMT19TranslationDirection

    def __call__(self) -> MapStyleABC:
        return self.source.open_live()


@dataclass(frozen=True)
class _SelectedTranslationFactory:
    source: WMT19TranslationDirection

    def __call__(self) -> MapStyleABC:
        return _translation_filter_decisions(self.source, live=True).open_live()


@dataclass(frozen=True)
class _TranslationSpeechFactory:
    source: WMT19TranslationSpeech

    def __call__(self) -> MapStyleABC:
        return self.source.load()


@dataclass(frozen=True)
class _TranslationSpeechSelectionFactory:
    source: WMT19TranslationSpeech

    def __call__(self) -> MapStyleABC:
        complete = self.source._without_filter()
        speech: MapStyleABC | None = None
        translation: SelectionView | None = None
        universe: DatasetUniverse | None = None
        try:
            speech = _TranslationSpeechFactory(complete)()
            universe = DatasetUniverse(speech)
            speech = None
            translation = _translation_selection(self.source.source)
            selected = translation.project_prefix(universe)
            translation = None
            universe = None
            return selected
        finally:
            _close(translation)
            _close(universe)
            _close(speech)


@dataclass(frozen=True)
class _TranslationSpeechQualityInputFactory:
    source: WMT19TranslationSpeech

    def __call__(self) -> MapStyleABC:
        if (
            self.source._provider_binding().selected_input
            or self.source.source.resource.filter_revision is None
        ):
            return _TranslationSpeechFactory(self.source._without_filter())()
        return _TranslationSpeechSelectionFactory(self.source)()


@dataclass(frozen=True)
class _LiveTranslationSpeechQualityInputFactory:
    source: WMT19TranslationSpeech

    def __call__(self) -> MapStyleABC:
        return self.source._without_filter().open_live()


@dataclass(frozen=True)
class _TranslationSpeechQualitySelectionFactory:
    source: WMT19TranslationSpeech

    def __call__(self) -> MapStyleABC:
        return _speech_quality_decisions(self.source).open()


@dataclass(frozen=True)
class _TranslationBranchFactory:
    source: WMT19TranslationDirection

    def __call__(self) -> MapStyleABC:
        return self.source.load()


@dataclass(frozen=True)
class _LiveTranslationBranchFactory:
    source: WMT19TranslationDirection

    def __call__(self) -> MapStyleABC:
        return self.source.open_live()


def _translation_filter_stage() -> Stage:
    resolved = policy(Filter.MODEL_V2)
    if len(resolved.stages) != 1:
        raise RuntimeError("translation speech requires one model-v2 translation stage.")
    return resolved.stages[0]


def _translation_filter_decisions(
    source: WMT19TranslationDirection,
    *,
    live: bool = False,
) -> DecisionView:
    complete = _unfiltered_translation(source)
    try:
        catalog_id = complete._branch().segment_catalog_id()
    except FileNotFoundError:
        catalog_id = None
    decision_source = None if catalog_id is None else DecisionSource.segment_catalog(catalog_id)
    factory = (
        _LiveTranslationBranchFactory(complete) if live else _TranslationBranchFactory(complete)
    )
    return _translation_filter_stage().bind(
        dataset_factory=factory,
        input_id=None,
        max_new_samples=TRANSLATION_DECISION_SAMPLES,
        source=decision_source,
    )


def _translation_selection(source: WMT19TranslationDirection) -> SelectionView:
    if source.resource.filter_revision is Filter.MODEL_V2:
        return _translation_filter_decisions(source).open()
    selected = source.load()
    if not isinstance(selected, SelectionView):
        _close(selected)
        raise TypeError("filtered translation branch must open a SelectionView.")
    return selected


def _unfiltered_translation(
    source: WMT19TranslationDirection,
) -> WMT19TranslationDirection:
    if source.resource.filter_revision is None:
        return source
    return replace(source, resource=source.resource.filter(None))


def _translation_identity(source: WMT19TranslationDirection) -> dict[str, object]:
    branch = _unfiltered_translation(source)
    return {
        "dataset_id": TRANSLATION_DATASET_ID,
        "provider_id": TRANSLATION_PROVIDER_ID,
        "qualified_branch": branch.qualified_id,
        "request_id": branch.input_id,
    }


def _translation_input_id(source: WMT19TranslationDirection) -> str:
    payload = {
        "schema": "workspace-wmt19-generated-translation-branch-v1",
        **_translation_identity(source),
    }
    return "wmt19-generated-translation-branch-v1:" + _digest(payload)


def _translation_selection_id(source: WMT19TranslationDirection) -> str:
    stage = _translation_filter_stage()
    return stage.rule.selection_id(
        input_id=_translation_input_id(source),
        labels=stage.labels,
    )


def _speech_quality_decisions(
    source: WMT19TranslationSpeech,
    *,
    profile: SpeechQualityProfile | str | None = None,
    live: bool = False,
) -> SpeechQualityDecisions:
    selected = _selected_quality_profile(source, profile)
    complete = source._without_filter()
    factory = (
        _LiveTranslationSpeechQualityInputFactory(source)
        if live
        else _TranslationSpeechQualityInputFactory(source)
    )
    input_id = _speech_quality_input_id(complete)
    decision_source = DecisionSource.dataset(
        AudioWaveformView,
        catalog_id=input_id,
    )
    pipeline = speech_quality_pipeline(selected)
    return SpeechQualityDecisions(
        pipeline=pipeline.bind(
            factory,
            input_id=input_id,
            max_new_samples=SPEECH_DECISION_SAMPLES,
            source=decision_source,
        ),
        stages=tuple(
            stage.rule.bind(
                dataset_factory=factory,
                labels=stage.labels,
                input_id=input_id,
                metrics=stage.metrics,
                max_new_samples=SPEECH_DECISION_SAMPLES,
                source=decision_source,
            )
            for stage in pipeline.stages
        ),
    )


def _selected_quality_profile(
    source: WMT19TranslationSpeech,
    profile: SpeechQualityProfile | str | None,
) -> SpeechQualityProfile:
    selected = (
        _quality_profile(source.quality_profile)
        if profile is None and source.quality_profile is not None
        else _quality_profile(profile)
    )
    if source.quality_profile is not None:
        bound = _quality_profile(source.quality_profile)
        if selected is not bound:
            raise ValueError(
                "speech-quality decision profile disagrees with the selected resource: "
                f"{selected.value!r} != {bound.value!r}."
            )
    return selected


def _quality_profile(profile: SpeechQualityProfile | str | None) -> SpeechQualityProfile:
    if profile is None:
        raise ValueError("speech-quality profile must be selected explicitly.")
    try:
        return SpeechQualityProfile(profile)
    except ValueError as error:
        expected = ", ".join(item.value for item in SpeechQualityProfile)
        raise ValueError(
            f"unsupported speech-quality profile {profile!r}; expected one of: {expected}."
        ) from error


def _speech_quality_input_id(source: WMT19TranslationSpeech) -> str:
    complete = source._without_filter()
    output, provider_id = _provider_contract(complete._canonical_provider())
    return speech_quality_input_id(
        branch=complete.source.branch_id,
        speech_input_id=complete.input_id,
        speech_provider_id=provider_id,
        speech_output=output,
    )


def _token_input_id(source: WMT19TranslationSpeech) -> str:
    complete = source._without_filter()
    output, provider_id = _provider_contract(complete._canonical_provider())
    payload = {
        "schema": _TOKEN_INPUT_SCHEMA,
        "speech": {
            "dataset_id": f"{complete._dataset_id()}:{complete.source.branch_id}",
            "input_id": complete._input_id(),
            "provider_id": provider_id,
            "output": output.value,
        },
        "reader": "decoded-waveform-v1",
    }
    return f"wmt19-translation-speech-token-input-v1:{_digest(payload)}"


def _digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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


def _empty_selection_status(source: MaterializationStatus) -> MaterializationStatus:
    return MaterializationStatus(
        output_dir=source.output_dir,
        expected_samples=0 if source.sealed else None,
        completed_samples=0,
        sealed=source.sealed,
    )


def _selected_materialization_status(
    source: MaterializationStatus,
    decisions: DecisionStatus,
    labels: Sequence[str],
) -> MaterializationStatus:
    selected = sum(decisions.counts.get(label, 0) for label in labels)
    if selected > decisions.completed_samples:
        raise RuntimeError("selected decision count exceeds published decision coverage.")
    if source.sealed and decisions.total_samples != source.completed_samples:
        raise RuntimeError("sealed selection decision universe does not match source coverage.")
    sealed = source.sealed and decisions.completed_samples == decisions.total_samples
    return MaterializationStatus(
        output_dir=source.output_dir,
        expected_samples=selected if sealed else None,
        completed_samples=selected,
        sealed=sealed,
    )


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


def _directions(
    values: object,
) -> tuple[tuple[Lang, Lang], ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("translation speech directions must be a sequence of pairs.")
    output: list[tuple[Lang, Lang]] = []
    for index, value in enumerate(values):
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError(
                "translation speech directions must contain "
                f"(source, target) pairs; item {index} is invalid."
            )
        source, target = value
        output.append((Lang(source), Lang(target)))
    return tuple(output)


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
    "SpeechQualityDecisions",
    "WMT19TranslationSpeechCollection",
    "WMT19TranslationSpeech",
    "translation_speech_dataset",
    "translation_speech",
]
