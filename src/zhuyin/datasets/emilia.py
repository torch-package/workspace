"""Provide the original Emilia speech resource without the YODAS edition.

``Emilia`` delegates physical loading, Hugging Face caching, and canonical
audio/text row parsing to the AnyDataset preset.  The workspace entrance keeps
split, language, edition, and revision independent, defaults to the original
``Emilia`` edition, and always uses the supported map-style loading mode.

``filter()`` / ``asr_agree()`` append committed decision stages. ``tokenize()``
always materializes the complete source universe; filtered token views project
the shared store by stable ``sample_id`` at open time.

On US, loading a single-language ``emilia`` subset aliases the retained
Amphion Arrow tree under the location ``HF_DATASETS_CACHE`` into the active
AnyDataset source cache. English preserves its historical physical ``en``
split; Chinese uses the retained full ``train`` Arrow tree. It does **not** mutate ``HF_*`` / ``ANYDATASET_HOME``;
those stay on the location defaults from ``jobs/env.sh``. Offline mode, when
needed, belongs in the job wrapper (``HF_HUB_OFFLINE=1``), not in this load
path. Tokenized-view output and staging resolve through the
``emilia/tokenized`` asset declarations; a location whose dynamic mount is
quota-constrained dynamic mount overrides the staging entry to the
static home instead of changing this module.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

from anydataset.filter import (
    DecisionSource,
    DecisionView,
    FilterLabel,
    FilterPipeline,
    FilterRule,
)
from anydataset.permissions import WritePermissions
from anydataset.store import MaterializedViewAccess, MaterializedViewBinding
from anydataset.types import AudioView, Lang, Modality, Role

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets._tokenization import TokenizedView
from zhuyin.datasets._tokenization import staging_dir as tokenization_staging_dir
from zhuyin.datasets.emilia_asr_agree import (
    ASR_AGREE_DECISION_SAMPLES,
    ASR_AGREE_LABELS,
    ASR_AGREE_METRICS,
    asr_agree_rule,
)
from zhuyin.env import asset_root

if TYPE_CHECKING:
    from anydataset import AnyDataset
    from anydataset.dataset import MapStyleABC
    from anydataset.types import AudioItem, Schema, Spec, Transforms

    from zhuyin.datasets.emilia_glm4_fe import EmiliaGLM4InputFeatures
    from zhuyin.datasets.emilia_pre_vq import EmiliaPreVQTargets
else:
    MapStyleABC = Any


class _EmiliaPresetOptions(TypedDict, total=False):
    """Load options forwarded to the Emilia AnyDataset preset.

    ``split`` and ``transforms`` stay explicit parameters, so they never travel
    through this mapping.
    """

    language: Lang | str | None
    subset: str
    repository: str
    revision: str | None
    streaming: bool
    data_files: dict[str, str]


DEFAULT_SPLIT = "train"
DEFAULT_SUBSET = "all"
_DISTRIBUTION_REPOSITORY = "amphion/Emilia-Dataset"
_MATERIALIZATION_PERMISSIONS = WritePermissions(file=0o664, directory=0o775)
_ASR_AGREE_LANGUAGES = frozenset({"en"})


@dataclass(frozen=True)
class Emilia:
    """Immutable original Emilia resource."""

    split: str = DEFAULT_SPLIT
    language: Lang | str | None = None
    subset: str = DEFAULT_SUBSET
    revision: str | None = None
    filters: FilterPipeline = field(default_factory=FilterPipeline, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.filters, FilterPipeline):
            raise TypeError("Emilia filters must be a FilterPipeline.")

    def load(self) -> MapStyleABC:
        """Load the raw or filtered Emilia logical source."""

        factory = _EmiliaFactory(self)
        if not self.filters:
            return factory()
        resolved = factory.resolve()
        selection = self.filters.selection_factory(
            resolved.factory,
            input_id=resolved.input_id,
            max_new_samples=ASR_AGREE_DECISION_SAMPLES,
            source=resolved.decision_source(),
        )
        if selection is None:
            return resolved.factory()
        return selection()

    def _load_dataset(
        self,
        *,
        transforms: Transforms | None = None,
    ) -> AnyDataset:
        from anydataset import AnyDataset, Preset

        split = self.split
        # ``preset`` declares only ``split`` and ``transforms`` explicitly; the
        # rest travel through its typed load options.
        preset_kwargs: _EmiliaPresetOptions = {
            "language": self.language,
            "subset": self.subset,
            "repository": _DISTRIBUTION_REPOSITORY,
            "revision": self.revision,
            "streaming": False,
        }
        dataset = AnyDataset.preset(
            Preset.EMILIA,
            split=split,
            transforms=transforms,
            **preset_kwargs,
        )
        return dataset

    def filter(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        metrics: bool = False,
    ) -> Emilia:
        """Append one committed decision stage in declaration order."""

        return replace(
            self,
            filters=self.filters.append(rule, labels, metrics=metrics),
        )

    def asr_agree(self) -> Emilia:
        """Append the Qwen3-ASR dual-vote selection for the current language."""

        language = self.language_name
        if language not in _ASR_AGREE_LANGUAGES:
            supported = ", ".join(sorted(_ASR_AGREE_LANGUAGES))
            raise ValueError(
                f"Emilia asr_agree currently supports languages {supported}; got {language!r}."
            )
        return self.filter(
            asr_agree_rule(language=language),
            labels=ASR_AGREE_LABELS,
            metrics=ASR_AGREE_METRICS,
        )

    def asr_agree_decisions(
        self,
        *,
        max_new_samples: int = ASR_AGREE_DECISION_SAMPLES,
    ) -> DecisionView:
        """Bind Qwen3-ASR dual-vote decisions to this Emilia source identity."""

        language = self.language_name
        if language not in _ASR_AGREE_LANGUAGES:
            supported = ", ".join(sorted(_ASR_AGREE_LANGUAGES))
            raise ValueError(
                f"Emilia asr_agree currently supports languages {supported}; got {language!r}."
            )
        source = _EmiliaFactory(self).resolve()
        return asr_agree_rule(language=language).bind(
            dataset_factory=source.factory,
            labels=ASR_AGREE_LABELS,
            input_id=source.input_id,
            metrics=ASR_AGREE_METRICS,
            max_new_samples=max_new_samples,
            source=source.decision_source(),
        )

    def tokenize(
        self,
        tokenizer: str,
        *,
        root: str | PathLike[str] | None = None,
    ) -> TokenizedView[Emilia]:
        """Derive one resumable audio-token view from this source."""

        return TokenizedView(self, tokenizer, None if root is None else Path(root))

    def pre_vq(
        self,
        *,
        root: str | PathLike[str] | None = None,
        bicodec_root: str | PathLike[str] | None = None,
        feature_dtype: str = "float32",
    ) -> EmiliaPreVQTargets:
        """Derive GLM encoder pre-VQ targets from original waveforms."""

        from .emilia_pre_vq import EmiliaPreVQTargets

        return EmiliaPreVQTargets(
            self,
            bicodec_root=None if bicodec_root is None else Path(bicodec_root),
            root=None if root is None else Path(root),
            feature_dtype=feature_dtype,
        )

    def glm4_input_features(
        self,
        *,
        root: str | PathLike[str] | None = None,
        bicodec_root: str | PathLike[str] | None = None,
        feature_dtype: str = "float32",
    ) -> EmiliaGLM4InputFeatures:
        """Derive Whisper input_features from original waveforms."""

        from .emilia_glm4_fe import EmiliaGLM4InputFeatures

        return EmiliaGLM4InputFeatures(
            self,
            bicodec_root=None if bicodec_root is None else Path(bicodec_root),
            root=None if root is None else Path(root),
            feature_dtype=feature_dtype,
        )

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> MaterializedViewBinding:
        descriptor = audio_tokenizer_binding(tokenizer)
        output = descriptor.output
        if not isinstance(output, AudioView):
            raise TypeError("Emilia tokenizer output must be an AudioView.")
        _validate_stable_filters(self.filters)
        relative = Path(tokenizer) / self.language_name / self.split
        output_dir = (
            Path(root).expanduser()
            if root is not None
            else asset_root("emilia/tokenized") / relative
        )
        source = _EmiliaFactory(
            self,
            sample_rate=descriptor.spec.sample_rate,
        ).resolve()
        selection_factory = self.filters.selection_factory(
            source.factory,
            input_id=source.input_id,
            max_new_samples=ASR_AGREE_DECISION_SAMPLES,
            source=source.decision_source(),
        )
        return MaterializedViewBinding(
            output_dir=output_dir,
            access=MaterializedViewAccess.READ,
            # US DYNAMIC_HOME (/share5) is quota-constrained; durable outputs and
            # staging both live under the static home; a roomy dynamic home overrides the
            # staging declaration instead.
            staging_dir=tokenization_staging_dir(
                asset_root("emilia/tokenized/staging") / relative,
                custom_root=root,
            ),
            split=self.split,
            dataset_id=f"{self.subset}-{self.language_name}-{self.split}",
            dataset_factory=source.factory,
            selection_factory=selection_factory,
            input_id=source.input_id,
            provider_id=descriptor.provider_id,
            output=output,
            keep_schema=_keep_schema(),
            schema=_schema(output),
            permissions=_MATERIALIZATION_PERMISSIONS,
        )

    @property
    def language_name(self) -> str:
        """Return the stable language path component used by the view."""

        language = self.language
        if language is None:
            return "all"
        return language.value if isinstance(language, Lang) else language


def _language_value(language: Lang | str | None) -> str | None:
    return language.value if isinstance(language, Lang) else language


@dataclass(frozen=True)
class _ResolvedEmilia:
    factory: _EmiliaFactory
    input_id: str
    spec: Spec

    def decision_source(self) -> DecisionSource:
        from anydataset.presets.emilia import Emilia as AnyEmilia

        return DecisionSource.dataset(
            AnyEmilia,
            catalog_id=self.input_id,
            spec=self.spec,
        )


@dataclass(frozen=True)
class _EmiliaFactory:
    resource: Emilia
    sample_rate: int | None = None

    def resolve(self) -> _ResolvedEmilia:
        dataset = self()
        return _ResolvedEmilia(self, dataset.spec.id, dataset.spec)

    def __call__(self) -> AnyDataset:
        transforms: Transforms | None = None
        if self.sample_rate is not None:
            transforms = cast(
                "Transforms",
                {
                    (Role.DEFAULT, Modality.AUDIO): _audio_resample_transform(self.sample_rate),
                },
            )
        # Decision catalogs and token stores bind the unfiltered source universe.
        return replace(self.resource, filters=FilterPipeline())._load_dataset(transforms=transforms)


def _audio_resample_transform(target_rate: int):
    from anydataset.dataset.morphology import prepare_audio
    from anydataset.types import AudioItem, AudioView

    def transform(item: AudioItem) -> AudioItem:
        if not isinstance(item, AudioItem):
            raise TypeError("Emilia audio resample transform expects an AudioItem.")
        waveform, source_rate = item.views[AudioView.WAVEFORM]
        source_rate = int(source_rate)
        if source_rate == target_rate:
            return item
        channels = int(waveform.shape[0]) if waveform.ndim > 1 else 1
        resampled, rate = prepare_audio(
            (waveform, source_rate),
            sample_rate=target_rate,
            channels=channels,
        )
        return AudioItem(
            views={AudioView.WAVEFORM: (resampled, rate)},
            meta=item.meta,
        )

    return transform


def _validate_stable_filters(filters: FilterPipeline) -> None:
    for stage in filters.stages:
        if stage.rule.version is None or stage.rule.content_id is None:
            raise ValueError(
                "Emilia tokenization requires every filter rule to have "
                "explicit version and content_id."
            )


def _keep_schema() -> Schema:
    from anydataset.types import TextMeta, TextReq, TextView

    return {
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        )
    }


def _schema(output: AudioView) -> Schema:
    from anydataset.types import AudioMeta, AudioReq, TextMeta, TextReq, TextView

    return {
        (Role.DEFAULT, Modality.AUDIO): AudioReq(
            views=frozenset({output}),
            meta=frozenset({AudioMeta.DURATION, AudioMeta.SPEAKER_ID}),
        ),
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        ),
    }


__all__ = [
    "DEFAULT_SPLIT",
    "DEFAULT_SUBSET",
    "Emilia",
]
