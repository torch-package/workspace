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
from typing import TYPE_CHECKING, Any

from anydataset import Lang, machine_translation
from anydataset.dataset import CostBatching, MapStyleABC
from anydataset.filter import BoundFilterPipeline
from anydataset.provider import TranslationProviderFactory
from anydataset.store import MaterializationStatus
from anydataset.translation import TranslationBranch, TranslationSource
from anydataset.types import Role

from zhuyin.assets import MaterializedAssetDeclaration
from zhuyin.datasets._tokenization import staging_dir as materialization_staging_dir
from zhuyin.env import datasets_home, dynamic_home
from zhuyin.models import QWEN_TRANSLATION

from . import wmt19
from ._cosyvoice import DEFAULT_PROMPT_ID
from ._qwen_tts_resource import translation_speech_resource

if TYPE_CHECKING:
    from anytrain.translation.qwen import QwenTranslationSpec

    from .translation_speech import WMT19TranslationSpeech

DEFAULT_MODEL = QWEN_TRANSLATION.repo
DEFAULT_MODEL_REVISION = QWEN_TRANSLATION.revision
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
class Direction:
    """One persisted translation branch and its canonical role mapping."""

    branch_id: str
    source_language: Lang
    target_language: Lang
    source_role: Role
    target_role: Role


DIRECTIONS = (
    Direction("zh-en", Lang.ZH, Lang.EN, Role.SOURCE, Role.TARGET),
    Direction("en-zh", Lang.EN, Lang.ZH, Role.TARGET, Role.SOURCE),
)


def direction_for_branch(value: str) -> Direction:
    """Return the direction persisted under ``value``."""

    for direction in DIRECTIONS:
        if direction.branch_id == value:
            return direction
    raise ValueError(f"unsupported WMT19 translation branch: {value!r}.")


def translation_pair(source: Lang | str, target: Lang | str) -> Direction:
    """Return the direction for one declared source/target language pair."""

    source_language = Lang(source)
    target_language = Lang(target)
    for direction in DIRECTIONS:
        if (
            direction.source_language is source_language
            and direction.target_language is target_language
        ):
            return direction
    raise ValueError("WMT19 machine translation directions must be zh->en or en->zh.")


def qwen_spec() -> QwenTranslationSpec:
    """Return the exact backend semantics used by the legacy v1 store."""

    from anytrain.translation.qwen import QwenTranslationSpec

    return QwenTranslationSpec(
        model=DEFAULT_MODEL,
        revision=DEFAULT_MODEL_REVISION,
        dtype="bfloat16",
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
    )


@dataclass(frozen=True)
class WMT19Translations:
    """Deferred fixed or live view of the generated WMT19 translations."""

    root: str | PathLike[str] | None = None
    staging_dir: str | PathLike[str] | None = None
    split: str = wmt19.DEFAULT_SPLIT
    filter_revision: wmt19.Filter | None = wmt19.Filter.DEFAULT

    def __post_init__(self) -> None:
        # Construction validates the split before it can become a path or catalog id.
        wmt19.WMT19(split=self.split)
        if self.filter_revision is not None and not isinstance(self.filter_revision, wmt19.Filter):
            raise TypeError("translation filter_revision must be a WMT19 Filter or None.")

    @property
    def output_dir(self) -> Path:
        """Return the physical store root for this split."""

        if self.root is not None:
            return Path(self.root).expanduser()
        return datasets_home() / RESOURCE_DIR / self.split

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

    def direction(
        self,
        *,
        source: Lang | str,
        target: Lang | str,
    ) -> WMT19TranslationDirection:
        """Select one generated source-to-target translation direction."""

        return WMT19TranslationDirection(self, translation_pair(source, target))

    def load(self) -> MapStyleABC:
        """Open a fixed, read-filtered flat collection of both directions."""

        self._require_source_catalog()
        return self.bind().open()

    def status(self) -> Mapping[str, MaterializationStatus]:
        """Return committed consumer status for both translation directions."""

        return {
            direction.branch_id: WMT19TranslationDirection(self, direction).status()
            for direction in DIRECTIONS
        }

    def bind(
        self,
        provider_factory: TranslationProviderFactory | None = None,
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
            shuffle=True,
            seed=0,
            fragment_samples=fragment_samples,
            num_workers=num_workers,
            write_workers=write_workers,
        )
        source = collection.add_source(_source_id(self.split), _WMT19Factory(self.split))
        selection = self._selection_factory()
        for direction in DIRECTIONS:
            costs_for_branch = values.get(direction.branch_id)
            source.lang(
                direction.target_language,
                from_role=direction.source_role,
                into=direction.target_role,
                branch_id=direction.branch_id,
                selection_factory=selection,
                costs=costs_for_branch,
                cost_name=cost_name,
                max_batch_memory=(max_batch_memory if costs_for_branch is not None else None),
                work_metrics=metrics.get(direction.branch_id),
            )
        return source

    def _selection_factory(self) -> BoundFilterPipeline | None:
        return _selection_factory(self.split, self.filter_revision)

    def _require_source_catalog(self) -> Path:
        catalog = self.output_dir / "sources.json"
        if not catalog.is_file():
            raise FileNotFoundError(
                f"translation source catalog does not exist: {catalog}"
            )
        return catalog


@dataclass(frozen=True)
class WMT19TranslationDirection:
    """One generated source-to-target direction within the WMT19 resource."""

    resource: WMT19Translations
    direction: Direction

    def __post_init__(self) -> None:
        if not isinstance(self.resource, WMT19Translations):
            raise TypeError("translation direction requires a WMT19Translations resource.")
        if not isinstance(self.direction, Direction):
            raise TypeError("translation direction requires a Direction.")
        if self.direction != translation_pair(
            self.direction.source_language,
            self.direction.target_language,
        ):
            raise ValueError("translation direction must use the canonical WMT19 binding.")

    @property
    def branch_id(self) -> str:
        return self.direction.branch_id

    @property
    def source_language(self) -> Lang:
        return self.direction.source_language

    @property
    def target_language(self) -> Lang:
        return self.direction.target_language

    @property
    def input_id(self) -> str:
        """Return the stable translation request identity for this branch."""

        source_id = _source_id(self.resource.split)
        return (
            "translation-request-v3:"
            f"{source_id}:"
            f"{self.direction.source_role.value}>"
            f"{self.direction.target_role.value}:"
            f"{self.direction.target_language.value}"
        )

    @property
    def qualified_id(self) -> str:
        """Return the stable source-qualified branch identity."""

        return f"{_source_id(self.resource.split)}:{self.branch_id}"

    def load(self) -> MapStyleABC:
        """Open the fixed branch with the resource's read-time filter."""

        self.resource._require_source_catalog()
        return self._branch().open()

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> MapStyleABC:
        """Open the growing branch with the resource's read-time filter."""

        return self._branch().open_live(
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def status(self) -> MaterializationStatus:
        """Return durable production status for this branch."""

        output_dir = (
            self.resource.output_dir
            / "sources"
            / _source_id(self.resource.split)
            / "branches"
            / self.branch_id
        )
        if not output_dir.exists():
            return MaterializationStatus(
                output_dir=output_dir,
                expected_samples=None,
                completed_samples=0,
                sealed=False,
            )
        self.resource._require_source_catalog()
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

        resolved_lineage = (
            translation_speech_resource(qwen_lineage).lineage
            if provider == "qwen"
            else qwen_lineage
        )
        return WMT19TranslationSpeech(
            source=self,
            provider=provider,
            root=root,
            staging_dir=staging_dir,
            speaker_ids=(None if speaker_ids is None else tuple(speaker_ids)),
            speaker_seed=speaker_seed,
            qwen_lineage=resolved_lineage,
            reference_seconds=reference_seconds,
            reference_audio=reference_audio,
            reference_text=reference_text,
            reference_id=reference_id,
            load_vllm=load_vllm,
            max_concurrency=max_concurrency,
        )

    def _branch(self) -> TranslationBranch:
        return self.resource.bind().branch(self.branch_id)


@dataclass(frozen=True)
class _WMT19Factory:
    split: str

    def __call__(self) -> MapStyleABC:
        return wmt19.raw(split=self.split)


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


def translation(
    *,
    split: str,
    source: Lang | str,
    target: Lang | str,
) -> WMT19TranslationDirection:
    """Select one independently materialized WMT19 translation direction."""

    direction = translation_pair(source, target)
    return WMT19TranslationDirection(translations(split=split), direction)


MATERIALIZED_ASSETS = (
    MaterializedAssetDeclaration.create(
        "datasets/wmt19/translation",
        variants=(
            {"split": wmt19.DEFAULT_SPLIT, "source": "zh", "target": "en"},
            {"split": wmt19.DEFAULT_SPLIT, "source": "en", "target": "zh"},
        ),
        factory=translation,
    ),
)


def _selection_factory(
    split: str,
    revision: wmt19.Filter | None,
) -> BoundFilterPipeline | None:
    if revision is None:
        return None
    return wmt19.WMT19(split=split).with_policy(revision).selection()


def _source_id(split: str) -> str:
    normalized = "".join(character if character.isalnum() else "-" for character in split)
    component = normalized.strip("-")
    if not component:
        raise ValueError("WMT19 translation split must contain a path-safe character.")
    return f"wmt19-zh-en-{component}-{wmt19.DEFAULT_DATASET_REVISION[:12]}"


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_FRAGMENT_SAMPLES",
    "DEFAULT_MAX_BATCH_MEMORY",
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_REVISION",
    "DIRECTIONS",
    "Direction",
    "WMT19TranslationDirection",
    "WMT19Translations",
    "direction_for_branch",
    "translation",
    "translation_pair",
    "translations",
    "qwen_spec",
]
