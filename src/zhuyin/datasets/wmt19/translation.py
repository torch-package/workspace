"""Load and bind the pinned bidirectional WMT19 machine-translation resource.

Production always covers the native WMT19 universe.  The selected WMT19 filter
is applied only when a fixed branch or flat collection is opened, so changing a
quality policy does not invalidate generated translations.  Live branch reads
expose the complete committed universe because online selection is a separate
workspace stage.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from anydataset import Lang, machine_translation
from anydataset.dataset import CostBatching, MapStyleABC
from anydataset.provider import TranslationProviderFactory
from anydataset.store import MaterializationStatus
from anydataset.translation import TranslationBranch, TranslationSource
from anydataset.types import Role

from zhuyin.assets import asset
from zhuyin.datasets._tokenization import staging_dir as materialization_staging_dir
from zhuyin.env import dynamic_home

from . import wmt19
from ._cosyvoice import DEFAULT_PROMPT_ID
from ._qwen_tts_resource import qwen_tts_datasets_home

if TYPE_CHECKING:
    from .translation_speech import WMT19TranslationSpeech

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_BATCH_SIZE = 1024
DEFAULT_MAX_BATCH_MEMORY = 55_000
DEFAULT_FRAGMENT_SAMPLES = 1024
DEFAULT_COST_BATCHING = CostBatching(oldest_pending_policy="include")
DEFAULT_DATASET_ID = "wmt19-qwen-machine-translation-v1"
DEFAULT_PROVIDER_ID = (
    f"qwen-translation-v1:{DEFAULT_MODEL}:{DEFAULT_MODEL_REVISION}:"
    f"max-new-tokens={DEFAULT_MAX_NEW_TOKENS}"
)
RESOURCE_DIR = Path("wmt19") / "machine_translation" / "qwen3-0.6b"

Cost = Sequence[int] | Callable[[Any], int] | None
WorkMetric = Callable[[Any], int | float]


@dataclass(frozen=True)
class WMT19Translations:
    """Deferred fixed or live view of the generated WMT19 translations."""

    root: str | PathLike[str] | None = None
    staging_dir: str | PathLike[str] | None = None
    split: str = wmt19.DEFAULT_SPLIT
    filter_revision: wmt19.Filter | None = wmt19.Filter.DEFAULT

    @property
    def output_dir(self) -> Path:
        """Return the physical store root for this split."""

        if self.root is not None:
            return Path(self.root).expanduser()
        return qwen_tts_datasets_home() / RESOURCE_DIR / self.split

    @property
    def materialization_staging_dir(self) -> Path:
        """Return the canonical staging root without exposing it to wrappers."""

        if self.staging_dir is not None:
            return Path(self.staging_dir).expanduser()
        base = dynamic_home() / "anydataset" / "materialize" / RESOURCE_DIR / self.split
        custom_root = None if self.root is None else self.output_dir
        return materialization_staging_dir(base, custom_root=custom_root)

    def filter(self, revision: wmt19.Filter | str | None) -> WMT19Translations:
        """Return a view using one read-time WMT19 selection or the raw universe."""

        resolved = None if revision is None else wmt19.Filter(revision)
        return replace(self, filter_revision=resolved)

    def language(self, language: Lang | str) -> WMT19TranslationLanguage:
        """Select one generated target language branch."""

        resolved = Lang(language)
        if resolved is Lang.EN:
            branch_id = "zh-en"
        elif resolved is Lang.ZH:
            branch_id = "en-zh"
        else:
            raise ValueError("WMT19 machine translation only contains generated en and zh.")
        return WMT19TranslationLanguage(self, branch_id, resolved)

    def load(self) -> MapStyleABC:
        """Open a fixed, read-filtered flat collection of both directions."""

        return self.bind(_read_provider_factory()).open()

    def status(self) -> Mapping[str, MaterializationStatus]:
        """Return durable production status for both language branches."""

        return self.bind(_read_provider_factory()).status()

    def bind(
        self,
        provider_factory: TranslationProviderFactory,
        *,
        costs: Mapping[str, Cost] | None = None,
        cost_name: str = "cost",
        work_metrics: Mapping[str, Mapping[str, WorkMetric]] | None = None,
        max_batch_memory: int = DEFAULT_MAX_BATCH_MEMORY,
        batch_size: int = DEFAULT_BATCH_SIZE,
        cost_batching: CostBatching = DEFAULT_COST_BATCHING,
        fragment_samples: int = DEFAULT_FRAGMENT_SAMPLES,
        num_workers: int = 0,
        write_workers: int = 1,
    ) -> TranslationSource:
        """Bind provider and execution options for a production workflow."""

        values = {} if costs is None else dict(costs)
        metrics = {} if work_metrics is None else dict(work_metrics)
        unexpected = sorted((set(values) | set(metrics)) - {"zh-en", "en-zh"})
        if unexpected:
            raise ValueError(
                "unexpected WMT19 translation execution branches: " + ", ".join(unexpected)
            )
        collection = machine_translation(
            output_dir=self.output_dir,
            staging_dir=self.materialization_staging_dir,
            provider_factory=provider_factory,
            provider_id=DEFAULT_PROVIDER_ID,
            dataset_id=DEFAULT_DATASET_ID,
            batch_size=batch_size,
            cost_batching=cost_batching,
            fragment_samples=fragment_samples,
            num_workers=num_workers,
            write_workers=write_workers,
        )
        source = collection.add_source(
            _source_id(self.split),
            _WMT19Factory(self.split),
        )
        source.lang(
            Lang.EN,
            from_role=Role.SOURCE,
            into=Role.TARGET,
            branch_id="zh-en",
            selection_factory=_selection_factory(self.split, self.filter_revision),
            costs=values.get("zh-en"),
            cost_name=cost_name,
            max_batch_memory=(max_batch_memory if values.get("zh-en") is not None else None),
            work_metrics=metrics.get("zh-en"),
        )
        source.lang(
            Lang.ZH,
            from_role=Role.TARGET,
            into=Role.SOURCE,
            branch_id="en-zh",
            selection_factory=_selection_factory(self.split, self.filter_revision),
            costs=values.get("en-zh"),
            cost_name=cost_name,
            max_batch_memory=(max_batch_memory if values.get("en-zh") is not None else None),
            work_metrics=metrics.get("en-zh"),
        )
        return source


@dataclass(frozen=True)
class WMT19TranslationLanguage:
    """One generated target language within the WMT19 translation resource."""

    resource: WMT19Translations
    branch_id: str
    target_language: Lang

    def load(self) -> MapStyleABC:
        """Open the fixed branch with the resource's read-time filter."""

        return self._branch().open()

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> MapStyleABC:
        """Open the complete growing branch without applying read-time filtering."""

        return self._branch().open_live(
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def status(self) -> MaterializationStatus:
        """Return durable production status for this branch."""

        return self._branch().status()

    def synthesize(
        self,
        provider: str = "cosyvoice3",
        *,
        root: str | PathLike[str] | None = None,
        staging_dir: str | PathLike[str] | None = None,
        speaker_ids: Sequence[str] | None = None,
        speaker_seed: int | None = None,
        qwen_lineage: str | None = None,
        reference_seconds: float | None = None,
        reference_audio: str | PathLike[str] | None = None,
        reference_text: str | None = None,
        reference_id: str = DEFAULT_PROMPT_ID,
        load_vllm: bool = False,
        max_concurrency: int = 1,
    ) -> WMT19TranslationSpeech:
        """Derive paired CosyVoice or explicit legacy-provider waveforms."""

        from .translation_speech import WMT19TranslationSpeech

        return WMT19TranslationSpeech(
            source=self,
            provider=provider,
            root=root,
            staging_dir=staging_dir,
            speaker_ids=(None if speaker_ids is None else tuple(speaker_ids)),
            speaker_seed=speaker_seed,
            qwen_lineage=qwen_lineage,
            reference_seconds=reference_seconds,
            reference_audio=reference_audio,
            reference_text=reference_text,
            reference_id=reference_id,
            load_vllm=load_vllm,
            max_concurrency=max_concurrency,
        )

    def _branch(self) -> TranslationBranch:
        return self.resource.bind(_read_provider_factory()).branch(self.branch_id)


@dataclass(frozen=True)
class _WMT19Factory:
    split: str

    def __call__(self) -> MapStyleABC:
        return wmt19.raw(split=self.split)


@dataclass(frozen=True)
class _WMT19SelectionFactory:
    split: str
    revision: wmt19.Filter

    def __call__(self) -> MapStyleABC:
        return wmt19.load(split=self.split, filter=self.revision)


@dataclass(frozen=True)
class _UnavailableBackendFactory:
    def __call__(self, _device: str) -> NoReturn:
        raise RuntimeError("WMT19 translation reader has no provider; use the workspace producer.")


def translations(
    *,
    root: str | PathLike[str] | None = None,
    staging_dir: str | PathLike[str] | None = None,
    split: str = wmt19.DEFAULT_SPLIT,
    filter: wmt19.Filter | str | None = wmt19.Filter.DEFAULT,
) -> WMT19Translations:
    """Select the pinned bidirectional WMT19 machine-translation resource."""

    revision = None if filter is None else wmt19.Filter(filter)
    return WMT19Translations(
        root=root,
        staging_dir=staging_dir,
        split=split,
        filter_revision=revision,
    )


@asset(
    "datasets/wmt19/translation",
    variants=(
        {"split": wmt19.DEFAULT_SPLIT, "source": "zh", "target": "en"},
        {"split": wmt19.DEFAULT_SPLIT, "source": "en", "target": "zh"},
    ),
)
def translation(
    *,
    split: str,
    source: Lang | str,
    target: Lang | str,
) -> WMT19TranslationLanguage:
    """Select one independently materialized WMT19 translation direction."""

    source_language = Lang(source)
    target_language = Lang(target)
    expected_source = Lang.ZH if target_language is Lang.EN else Lang.EN
    if source_language is not expected_source:
        raise ValueError("WMT19 machine translation directions must be zh->en or en->zh.")
    return translations(split=split).language(target_language)


def _selection_factory(
    split: str,
    revision: wmt19.Filter | None,
) -> _WMT19SelectionFactory | None:
    if revision is None:
        return None
    return _WMT19SelectionFactory(split, revision)


def _source_id(split: str) -> str:
    normalized = "".join(character if character.isalnum() else "-" for character in split)
    component = normalized.strip("-")
    if not component:
        raise ValueError("WMT19 translation split must contain a path-safe character.")
    return f"wmt19-zh-en-{component}-{wmt19.DEFAULT_DATASET_REVISION[:12]}"


def _read_provider_factory() -> TranslationProviderFactory:
    return TranslationProviderFactory(_UnavailableBackendFactory())


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_FRAGMENT_SAMPLES",
    "DEFAULT_MAX_BATCH_MEMORY",
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_REVISION",
    "WMT19TranslationLanguage",
    "WMT19Translations",
    "translation",
    "translations",
]
