"""Filesystem-coordinated synthetic S2ST snapshot generation.

The control plane owns the fixed physical stage order
``source@r -> translation@r -> tts@r`` plus independent committed quality
decisions after translation and TTS. Source planning and source-row freezing
run in the source factory; generation and quality jobs remain independently
placeable.

Every stage publishes an immutable standalone anydataset store.  Translation
and TTS snapshots point at an exact upstream snapshot through
``SnapshotManifest``; source, translation, and TTS stores are appended to
separate stage catalogs as soon as each stage commits. Consumers therefore
reload every published delta for one selected stage from the start and never
need to inspect this module or the generation dependency chain.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from enum import auto
from pathlib import Path
from typing import Any, Protocol, TypeVar, cast

import torch
from anydataset._runtime.oom import iter_resilient_batch_outputs
from anydataset.dataset import AnyDataset, MapStyleABC
from anydataset.provider import TranslationProvider, translation_request
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Item,
    Lang,
    Modality,
    Reference,
    Role,
    Sample,
    TextItem,
    TextView,
)
from torch.utils.data import DataLoader, Dataset, Sampler

from zhuyin._compat import StrEnum
from zhuyin.datasets._s2st import (
    Growth,
    S2STConfig,
    S2STStage,
    S2STState,
    SourceKey,
    SpeakerList,
    plan_growth,
)
from zhuyin.datasets._s2st.catalog import (
    PAIR_INDEX_SCHEMA,
    CatalogPublisher,
    FinalCatalogEntry,
    PairIndexRecord,
    SnapshotManifest,
    catalog_source_locations,
    read_snapshot_manifest,
    store_digest,
    validate_catalog_entry,
    validate_upstream,
    write_snapshot_manifest,
)
from zhuyin.datasets._s2st.io import FileLock
from zhuyin.datasets._s2st.quality import decisions as quality_decisions
from zhuyin.datasets.s2st import GENERATION_SCHEMA, Source, source

_LOGGER = logging.getLogger(__name__)

_STATE_SCHEMA = "workspace-s2st-state-v1"
_STATE_FILE = "s2st-state.json"
_PAIRS_FILE = "s2st-pairs.jsonl"
_SNAPSHOT_FILE = "manifest.json"
_SNAPSHOT_ROOT = "snapshots"
_LOCK_ROOT = ".generation-locks"
_STAGING_ROOT = ".generation-staging"
_ASSEMBLY_ROOT = ".generation-assembly"
_WORK_SCHEMA = "workspace-s2st-stage-work-v2"
_ROW_DIGEST_FILE = "store.sha256"
_SOURCE_AUDIO_SCHEMA = "workspace-s2st-source-audio-v1"
_FROZEN_SOURCE_SCHEMA = "workspace-s2st-frozen-source-v1"


class TranslatorBackend(Protocol):
    """The anytrain universal-translator surface used by this workflow."""

    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[str],
        target_languages: Sequence[str],
    ) -> list[str]: ...


class TTSBackend(Protocol):
    """The anytrain TTS surface used by this workflow."""

    def synthesize(
        self,
        text: Any,
        options: object | None = None,
        **kwargs: object,
    ) -> object: ...


class DecisionStatus(Protocol):
    expected_samples: int
    completed_samples: int
    pending_samples: int


class StepAction(StrEnum):
    COMMITTED = auto()
    RECOVERED = auto()
    WAITING = auto()
    IDLE = auto()


@dataclass(frozen=True)
class GenerationConfig:
    """Resolved workspace resource plus model profiles used by the factories."""

    root: Path
    dataset: S2STConfig
    translator: Mapping[str, object]
    tts: Mapping[str, object]
    tts_options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path) or not self.root.is_absolute():
            raise ValueError("S2ST generation root must be an absolute Path.")
        if not isinstance(self.dataset, S2STConfig):
            raise TypeError("dataset must be an S2STConfig.")
        _profile("translator", self.translator)
        _profile("tts", self.tts)
        _language_names("translator", self.translator, allow_none=False)
        _language_names("TTS", self.tts, allow_none=True)
        _tts_options(self.tts_options)

    @classmethod
    def from_resource(
        cls,
        resource: Source,
        *,
        translator: Mapping[str, object],
        tts: Mapping[str, object],
        tts_options: Mapping[str, object] | None = None,
    ) -> GenerationConfig:
        if not isinstance(resource, Source):
            raise TypeError("resource must be a zhuyin.datasets.s2st.Source.")
        return cls(
            root=resource.root.resolve(),
            dataset=resource.config,
            translator=dict(translator),
            tts=dict(tts),
            tts_options={} if tts_options is None else dict(tts_options),
        )

    @property
    def lineage_id(self) -> str:
        return self.dataset.lineage_id

    @property
    def config_revision(self) -> str:
        return self.dataset.declaration.revision

    def translator_language(self, value: str) -> str:
        """Return the model-facing name for one canonical language code."""

        names = _language_names("translator", self.translator, allow_none=False)
        if names is None:
            raise AssertionError("translator language_names cannot be None.")
        return _language_name("translator", names, value)

    def tts_language(self, value: str) -> str | None:
        """Return a model-facing name, or None when TTS infers from conditioning."""

        names = _language_names("TTS", self.tts, allow_none=True)
        return None if names is None else _language_name("TTS", names, value)

    @property
    def tts_speaker_ids(self) -> tuple[str, ...] | None:
        """Return the configured speaker pool, or None for reference-audio voice."""

        voice = self.dataset.voice
        return voice.speakers if isinstance(voice, SpeakerList) else None

    def provider_id(self, stage: S2STStage) -> str:
        if stage is S2STStage.SOURCE:
            value: object = {
                "provider": "workspace-source-v1",
                "declaration": self.dataset.declaration.to_dict(),
            }
        elif stage is S2STStage.TRANSLATION:
            value = self.translator
        elif stage is S2STStage.TTS:
            value = {"profile": self.tts, "options": self.tts_options}
        else:
            raise ValueError(f"unsupported S2ST stage: {stage}.")
        return _digest_json(value)


@dataclass(frozen=True)
class _CanonicalTranslator:
    """Adapt workspace model language names to AnyDataset's Lang contract."""

    backend: TranslatorBackend
    config: GenerationConfig

    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[Lang],
        target_languages: Sequence[Lang],
    ) -> Sequence[str]:
        return self.backend.translate(
            texts,
            [self.config.translator_language(language.value) for language in source_languages],
            [self.config.translator_language(language.value) for language in target_languages],
        )


@dataclass(frozen=True)
class FactoryStep:
    factory: str
    action: StepAction
    manifest: SnapshotManifest | None = None
    waiting_for: str | None = None
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        allowed = {
            "decisions",
            "source",
            "translation",
            "translation_filter",
            "speech",
            "speech_filter",
        }
        if self.factory not in allowed:
            raise ValueError(
                "factory must be source, translation, translation_filter, "
                "speech or speech_filter."
            )
        if not isinstance(self.action, StepAction):
            raise TypeError("action must be a StepAction.")
        if not isinstance(self.details, Mapping):
            raise TypeError("details must be a mapping.")
        if self.action in {StepAction.COMMITTED, StepAction.RECOVERED}:
            if self.waiting_for is not None:
                raise ValueError("completed steps must not declare waiting_for.")
            decision_factories = {
                "decisions",
                "translation_filter",
                "speech_filter",
            }
            if self.factory not in decision_factories and self.manifest is None:
                raise ValueError("completed stage steps require a manifest.")
        elif self.manifest is not None or self.waiting_for is None:
            raise ValueError("waiting steps require only waiting_for.")


@dataclass(frozen=True)
class _Snapshot:
    manifest: SnapshotManifest
    records: tuple[PairIndexRecord, ...]
    store: Path
    state: S2STState | None

    @property
    def samples(self) -> tuple[Sample, ...]:
        dataset = AnyDataset.from_store(self.store)
        try:
            return tuple(dataset[index] for index in range(len(dataset)))
        finally:
            _close_dataset(dataset)


class _Rows(MapStyleABC):
    def __init__(self, samples: Sequence[Sample]) -> None:
        self.samples = tuple(dict(sample) for sample in samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Sample:
        return dict(self.samples[index])


class _WorkRows(MapStyleABC):
    def __init__(self, work: _StageWork, count: int) -> None:
        self.work = work
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Sample:
        sample = self.work.load(index)
        if sample is None:
            raise ValueError(f"S2ST staged row {index} is incomplete.")
        return sample


@dataclass
class _PhysicalRows(Dataset[tuple[int, Sample]]):
    store: Path
    count: int
    _dataset: AnyDataset | None = field(default=None, init=False, repr=False)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> tuple[int, Sample]:
        if index < 0 or index >= self.count:
            raise IndexError(index)
        return index, self.dataset[index]

    @property
    def dataset(self) -> AnyDataset:
        if self._dataset is None:
            self._dataset = AnyDataset.from_store(self.store)
        return self._dataset

    def close(self) -> None:
        if self._dataset is not None:
            _close_dataset(self._dataset)
            self._dataset = None

    def __getstate__(self) -> dict[str, object]:
        return {"store": self.store, "count": self.count, "_dataset": None}


@dataclass(frozen=True)
class _IndexSampler(Sampler[int]):
    indexes: tuple[int, ...]

    def __iter__(self) -> Iterator[int]:
        return iter(self.indexes)

    def __len__(self) -> int:
        return len(self.indexes)


class _StageWork:
    """Incremental per-row journal for one exact stage invocation."""

    def __init__(
        self,
        root: Path,
        stage: S2STStage,
        revision: int,
        identity: Mapping[str, object],
    ) -> None:
        self.directory = root / _STAGING_ROOT / stage.value / f"{revision:08d}"
        self.identity = {"schema": _WORK_SCHEMA, **dict(identity)}
        identity_path = self.directory / "identity.json"
        if self.directory.exists():
            existing = _mapping(_read_json(identity_path), "stage work identity")
            if existing != self.identity:
                raise ValueError("S2ST staged work identity changed; refusing to reuse rows.")
            return
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(
                prefix=f".{stage.value}-{revision:08d}-",
                dir=self.directory.parent,
            )
        )
        try:
            _write_json(temporary / "identity.json", self.identity)
            os.replace(temporary, self.directory)
        except BaseException:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise

    def pending(self, count: int) -> tuple[int, ...]:
        return tuple(index for index in range(count) if self.load(index) is None)

    def load(self, index: int) -> Sample | None:
        row = self.directory / "rows" / f"{index:08d}"
        if not row.exists():
            self._recover_row(index)
        if not row.exists():
            return None
        store = row / "store"
        expected = (row / _ROW_DIGEST_FILE).read_text(encoding="utf-8").strip()
        actual = store_digest(store)
        if actual != expected:
            raise ValueError(f"staged S2ST row digest changed: {row}.")
        dataset = AnyDataset.from_store(store)
        try:
            if len(dataset) != 1:
                raise ValueError("staged S2ST row store must contain exactly one sample.")
            return dataset[0]
        finally:
            _close_dataset(dataset)

    def save(self, index: int, sample: Sample) -> None:
        rows = self.directory / "rows"
        rows.mkdir(parents=True, exist_ok=True)
        final = rows / f"{index:08d}"
        if final.exists():
            return
        temporary = Path(tempfile.mkdtemp(prefix=f".{index:08d}-", dir=rows))
        try:
            store = temporary / "store"
            _Rows((sample,)).write(
                store,
                dataset_id=f"s2st-stage-row-{index:08d}",
                split="generation",
                num_workers=0,
            )
            (temporary / _ROW_DIGEST_FILE).write_text(
                store_digest(store) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, final)
        except BaseException:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise

    def samples(self, count: int) -> tuple[Sample, ...]:
        values: list[Sample] = []
        for index in range(count):
            sample = self.load(index)
            if sample is None:
                raise ValueError(f"S2ST staged row {index} is incomplete.")
            values.append(sample)
        return tuple(values)

    def dataset(self, count: int) -> MapStyleABC:
        for index in range(count):
            if self.load(index) is None:
                raise ValueError(f"S2ST staged row {index} is incomplete.")
        return _WorkRows(self, count)

    def cleanup(self) -> None:
        if self.directory.exists():
            shutil.rmtree(self.directory)

    def _recover_row(self, index: int) -> None:
        rows = self.directory / "rows"
        if not rows.exists():
            return
        final = rows / f"{index:08d}"
        candidates = sorted(rows.glob(f".{index:08d}-*"))
        valid: list[Path] = []
        for candidate in candidates:
            store = candidate / "store"
            digest_path = candidate / _ROW_DIGEST_FILE
            if not store.is_dir() or not digest_path.is_file():
                shutil.rmtree(candidate)
                continue
            expected = digest_path.read_text(encoding="utf-8").strip()
            if store_digest(store) != expected:
                shutil.rmtree(candidate)
                continue
            valid.append(candidate)
        if not valid:
            return
        digests = {
            (candidate / _ROW_DIGEST_FILE).read_text(encoding="utf-8").strip()
            for candidate in valid
        }
        if len(digests) != 1:
            raise ValueError("multiple staged S2ST row results disagree.")
        os.replace(valid[0], final)
        for candidate in valid[1:]:
            shutil.rmtree(candidate)


@dataclass(frozen=True)
class _WorkRowsFactory:
    work: _StageWork
    count: int

    def __call__(self) -> MapStyleABC:
        return _WorkRows(self.work, self.count)


@dataclass(frozen=True)
class TranslationPartition:
    """One device worker's translation rows from an immutable source store."""

    config: GenerationConfig
    store: Path
    records: tuple[PairIndexRecord, ...]
    indexes: tuple[int, ...]
    work: _StageWork
    batch_size: int
    num_workers: int


@dataclass(frozen=True)
class TTSPartition:
    """One device worker's TTS rows from an immutable translation store."""

    config: GenerationConfig
    store: Path
    records: tuple[PairIndexRecord, ...]
    indexes: tuple[int, ...]
    work: _StageWork
    provider_id: str
    batch_size: int
    num_workers: int


@dataclass(frozen=True)
class _TTSRequest:
    text: str
    language: str
    speaker: str | None
    reference: AudioItem | None


@dataclass(frozen=True)
class _SourceAudioPlan:
    key: tuple[str, int]
    request: _TTSRequest
    directory: Path
    identity: Mapping[str, object]
    lock_path: Path


TranslationRunner = Callable[[Sequence[TranslationPartition]], None]
TTSRunner = Callable[[Sequence[TTSPartition]], None]


class _FrozenSources:
    """Atomically freeze each new family input once per source-stage attempt."""

    def __init__(self, work: _StageWork) -> None:
        self.directory = work.directory / "sources"

    def load(self, source_slot: str, source_row: int) -> Sample | None:
        identity = self._identity(source_slot, source_row)
        key = self._key(source_slot, source_row)
        final = self.directory / key
        if not final.exists():
            self._recover(final, identity)
        if not final.exists():
            return None
        existing = _mapping(
            _read_json(final / "identity.json"),
            "frozen source identity",
        )
        if existing != identity:
            raise ValueError("frozen S2ST source identity changed.")
        store = final / "store"
        expected = (final / _ROW_DIGEST_FILE).read_text(encoding="utf-8").strip()
        if store_digest(store) != expected:
            raise ValueError("frozen S2ST source digest changed.")
        dataset = AnyDataset.from_store(store)
        try:
            if len(dataset) != 1:
                raise ValueError("frozen S2ST source must contain exactly one row.")
            return dataset[0]
        finally:
            _close_dataset(dataset)

    def save(
        self,
        source_slot: str,
        source_row: int,
        sample: Sample,
    ) -> None:
        identity = self._identity(source_slot, source_row)
        key = self._key(source_slot, source_row)
        self.directory.mkdir(parents=True, exist_ok=True)
        final = self.directory / key
        if final.exists():
            return
        temporary = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=self.directory))
        try:
            store = temporary / "store"
            _Rows((sample,)).write(
                store,
                dataset_id=f"s2st-frozen-source-{key[:16]}",
                split="generation",
                num_workers=0,
            )
            _write_json(temporary / "identity.json", identity)
            (temporary / _ROW_DIGEST_FILE).write_text(
                store_digest(store) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, final)
        except BaseException:
            if temporary.exists():
                shutil.rmtree(temporary)
            raise

    def _recover(self, final: Path, identity: Mapping[str, object]) -> None:
        if not self.directory.exists():
            return
        valid: list[Path] = []
        for candidate in sorted(self.directory.glob(f".{final.name}-*")):
            identity_path = candidate / "identity.json"
            digest_path = candidate / _ROW_DIGEST_FILE
            store = candidate / "store"
            if not identity_path.is_file() or not digest_path.is_file() or not store.is_dir():
                shutil.rmtree(candidate)
                continue
            existing = _mapping(
                _read_json(identity_path),
                "frozen source identity",
            )
            expected = digest_path.read_text(encoding="utf-8").strip()
            if existing != identity or store_digest(store) != expected:
                shutil.rmtree(candidate)
                continue
            valid.append(candidate)
        if not valid:
            return
        digests = {
            (candidate / _ROW_DIGEST_FILE).read_text(encoding="utf-8").strip()
            for candidate in valid
        }
        if len(digests) != 1:
            raise ValueError("multiple frozen S2ST source inputs disagree.")
        os.replace(valid[0], final)
        for candidate in valid[1:]:
            shutil.rmtree(candidate)

    @staticmethod
    def _identity(source_slot: str, source_row: int) -> dict[str, object]:
        return {
            "schema": _FROZEN_SOURCE_SCHEMA,
            "source_slot": source_slot,
            "source_row": source_row,
        }

    @staticmethod
    def _key(source_slot: str, source_row: int) -> str:
        payload = json.dumps(
            {"source_slot": source_slot, "source_row": source_row},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()


class GenerationController:
    """Plan, resume and publish the fixed S2ST snapshot pipeline."""

    def __init__(
        self,
        config: GenerationConfig,
        *,
        lock_timeout: float = 3600.0,
    ) -> None:
        if not isinstance(config, GenerationConfig):
            raise TypeError("config must be a GenerationConfig.")
        _positive_float("lock_timeout", lock_timeout)
        self.config = config
        self.root = config.root
        self.lock_timeout = float(lock_timeout)
        self.publishers = {
            stage: CatalogPublisher(
                self.root,
                config.lineage_id,
                stage=stage,
                lock_timeout=lock_timeout,
            )
            for stage in S2STStage
        }
        self.publisher = self.publishers[S2STStage.TTS]

    def require_open(self) -> None:
        """Reject producer startup before any heavyweight backend is loaded."""

        if self.publisher.load().sealed:
            raise RuntimeError("S2ST final catalog is sealed; generation is stopped.")

    def decisions_once(
        self,
        *,
        num_workers: int = 0,
        options: Mapping[str, object] | None = None,
    ) -> FactoryStep:
        """Publish at most one committed decision window per unique source input."""

        _non_negative_int("decision num_workers", num_workers)
        kwargs = {} if options is None else dict(options)
        with self._factory_lock("decisions"):
            producers: dict[str, object] = {}
            for slot in self.config.dataset.slots:
                key = _decision_key(slot.dataset)
                if key is None or key in producers:
                    continue
                producers[key] = slot.dataset
            if not producers:
                return FactoryStep(
                    factory="decisions",
                    action=StepAction.IDLE,
                    waiting_for="decision producers",
                )
            before_total = 0
            after_total = 0
            expected_total = 0
            details: list[dict[str, object]] = []
            for key, producer in producers.items():
                before = _decision_status(producer)
                before_total += int(before.completed_samples)
                status = _produce_decisions(
                    producer,
                    num_workers=num_workers,
                    options=kwargs,
                )
                after_total += int(status.completed_samples)
                expected_total += int(status.expected_samples)
                details.append(
                    {
                        "key": key,
                        "expected_samples": int(status.expected_samples),
                        "completed_samples": int(status.completed_samples),
                        "pending_samples": int(status.pending_samples),
                    }
                )
            progressed = after_total > before_total
            _event(
                "s2st.decisions.updated",
                producers=len(producers),
                expected_samples=expected_total,
                completed_samples=after_total,
                added_samples=after_total - before_total,
            )
            if progressed:
                return FactoryStep(
                    factory="decisions",
                    action=StepAction.COMMITTED,
                    details={
                        "expected_samples": expected_total,
                        "completed_samples": after_total,
                        "added_samples": after_total - before_total,
                        "sources": details,
                    },
                )
            return FactoryStep(
                factory="decisions",
                action=StepAction.IDLE,
                waiting_for="decision coverage",
                details={
                    "expected_samples": expected_total,
                    "completed_samples": after_total,
                    "sources": details,
                },
            )

    def source_once(
        self,
        *,
        commit_samples: int | None = None,
        num_workers: int = 0,
        decision_options: Mapping[str, object] | None = None,
    ) -> FactoryStep:
        """Advance source decisions and commit one bounded source increment."""

        _non_negative_int("source num_workers", num_workers)
        decisions = self.decisions_once(
            num_workers=num_workers,
            options=decision_options,
        )
        with self._factory_lock("source"):
            self._cleanup_committed_work(S2STStage.SOURCE)
            recovered = self._recover_catalog(S2STStage.SOURCE)
            if recovered is not None:
                return FactoryStep(
                    factory="source",
                    action=StepAction.RECOVERED,
                    manifest=recovered,
                    details={"decisions": dict(decisions.details)},
                )
            revision = self._latest_revision(S2STStage.SOURCE) + 1
            committed = self._source(
                revision,
                num_workers=num_workers,
                commit_samples=commit_samples,
            )
            if committed is None:
                return FactoryStep(
                    factory="source",
                    action=StepAction.IDLE,
                    waiting_for="source coverage",
                    details={"decisions": dict(decisions.details)},
                )
            return FactoryStep(
                factory="source",
                action=StepAction.COMMITTED,
                manifest=committed.manifest,
                details={"decisions": dict(decisions.details)},
            )

    def quality_once(
        self,
        stage: S2STStage,
        *,
        num_workers: int = 0,
        options: Mapping[str, object] | None = None,
    ) -> FactoryStep:
        """Publish one bounded generated-stage quality decision window."""

        names = {
            S2STStage.TRANSLATION: "translation_filter",
            S2STStage.TTS: "speech_filter",
        }
        try:
            factory = names[stage]
        except KeyError as error:
            raise ValueError("quality stage must be translation or TTS.") from error
        _non_negative_int(f"{factory} num_workers", num_workers)
        kwargs = {} if options is None else dict(options)
        view = quality_decisions(self.root, self.config.lineage_id, stage)
        with self._factory_lock(factory):
            before = view.status()
            status = cast(Any, view.produce)(num_workers=num_workers, **kwargs)
        details = {
            "rule": view.rule.name,
            "labels": list(view.labels),
            "metrics": view.metrics,
            "expected_samples": int(status.expected_samples),
            "completed_samples": int(status.completed_samples),
            "added_samples": int(status.completed_samples - before.completed_samples),
        }
        if status.completed_samples > before.completed_samples:
            return FactoryStep(
                factory=factory,
                action=StepAction.COMMITTED,
                details=details,
            )
        return FactoryStep(
            factory=factory,
            action=StepAction.IDLE,
            waiting_for=f"new {stage.value} candidates",
            details=details,
        )

    def translation_once(
        self,
        backends: Sequence[TranslatorBackend],
        *,
        batch_size: int = 8,
        commit_samples: int | None = None,
        num_workers: int = 0,
        runner: TranslationRunner | None = None,
    ) -> FactoryStep:
        values = _backends("translation", backends)
        _positive_int("translation batch_size", batch_size)
        if commit_samples is not None:
            commit_samples = _positive_int("translation commit_samples", commit_samples)
        _non_negative_int("translation num_workers", num_workers)
        with self._factory_lock("translation"):
            catalog = self.publisher.load()
            if catalog.sealed:
                raise RuntimeError("S2ST final catalog is sealed; generation is stopped.")
            self._cleanup_committed_work(S2STStage.TRANSLATION)
            recovered = self._recover_catalog(S2STStage.TRANSLATION)
            if recovered is not None:
                return FactoryStep(
                    factory="translation",
                    action=StepAction.RECOVERED,
                    manifest=recovered,
                )
            translated_revision = self._latest_revision(S2STStage.TRANSLATION)
            revision = translated_revision + 1
            source_revision = self._latest_revision(S2STStage.SOURCE)
            if source_revision < revision:
                return FactoryStep(
                    factory="translation",
                    action=StepAction.WAITING,
                    waiting_for="source coverage",
                )
            source_snapshot = self._snapshot(S2STStage.SOURCE, revision)

            started = time.monotonic()
            _event(
                "s2st.stage.started",
                stage=S2STStage.TRANSLATION.value,
                revision=revision,
                upstream_snapshot_id=source_snapshot.manifest.snapshot_id,
                replicas=len(values),
                batch_size=batch_size,
            )
            provider_id = _backend_provider_id(
                self.config.provider_id(S2STStage.TRANSLATION),
                values,
            )
            work = self._work(
                S2STStage.TRANSLATION,
                source_snapshot.manifest,
                source_snapshot.records,
                provider_id=provider_id,
                extra={"batch_size": batch_size},
            )
            tasks = _translation_partitions(
                source_snapshot,
                work,
                config=self.config,
                replicas=len(values),
                batch_size=batch_size,
                num_workers=num_workers,
            )
            if runner is None:
                _parallel(values, tasks, execute_translation_partition)
            else:
                runner(tasks)
            samples = work.dataset(len(source_snapshot.records))
            previous = self._latest(S2STStage.TRANSLATION)
            manifest = self._commit(
                stage=S2STStage.TRANSLATION,
                upstream=source_snapshot.manifest,
                previous=None if previous is None else previous.manifest.snapshot_id,
                samples=samples,
                records=source_snapshot.records,
                state=None,
                num_workers=num_workers,
            )
            self.publishers[S2STStage.TRANSLATION].publish(
                manifest,
                source_snapshot.records,
            )
            work.cleanup()
            _stage_completed(manifest, started, replicas=len(values))
            return FactoryStep(
                factory="translation",
                action=StepAction.COMMITTED,
                manifest=manifest,
            )

    def tts_once(
        self,
        backends: Sequence[TTSBackend],
        *,
        batch_size: int = 1,
        num_workers: int = 0,
        runner: TTSRunner | None = None,
    ) -> FactoryStep:
        values = _backends("tts", backends)
        _positive_int("TTS batch_size", batch_size)
        _non_negative_int("TTS num_workers", num_workers)
        with self._factory_lock("speech"):
            catalog = self.publisher.load()
            if catalog.sealed:
                raise RuntimeError("S2ST final catalog is sealed; generation is stopped.")
            pinned_catalog_id = catalog.latest_snapshot_id
            self._cleanup_committed_work(S2STStage.TTS)
            recovered = self._recover_catalog(S2STStage.TTS)
            if recovered is not None:
                return FactoryStep(
                    factory="speech",
                    action=StepAction.RECOVERED,
                    manifest=recovered,
                )

            tts_revision = self._latest_revision(S2STStage.TTS)
            revision = tts_revision + 1
            translated_revision = self._latest_revision(S2STStage.TRANSLATION)
            if translated_revision < revision:
                return FactoryStep(
                    factory="speech",
                    action=StepAction.WAITING,
                    waiting_for="translation coverage",
                )
            parent = self._snapshot(S2STStage.TRANSLATION, revision)

            started = time.monotonic()
            _event(
                "s2st.stage.started",
                stage=S2STStage.TTS.value,
                revision=revision,
                upstream_snapshot_id=parent.manifest.snapshot_id,
                replicas=len(values),
                batch_size=batch_size,
            )
            provider_id = _backend_provider_id(
                self.config.provider_id(S2STStage.TTS),
                values,
            )
            work = self._work(
                S2STStage.TTS,
                parent.manifest,
                parent.records,
                provider_id=provider_id,
                previous_snapshot_id=pinned_catalog_id,
            )
            tasks = _tts_partitions(
                parent,
                work,
                config=self.config,
                provider_id=provider_id,
                replicas=len(values),
                batch_size=batch_size,
                num_workers=num_workers,
            )
            if runner is None:
                _parallel(values, tasks, execute_tts_partition)
            else:
                runner(tasks)
            samples = work.dataset(len(parent.records))
            catalog = self.publisher.load()
            if catalog.sealed:
                raise RuntimeError("S2ST final catalog was sealed while the TTS stage was running.")
            if catalog.latest_snapshot_id != pinned_catalog_id:
                raise RuntimeError(
                    "S2ST final catalog changed while the TTS stage was running; "
                    "refusing to publish against a different previous snapshot."
                )
            manifest = self._commit(
                stage=S2STStage.TTS,
                upstream=parent.manifest,
                previous=pinned_catalog_id,
                samples=samples,
                records=parent.records,
                state=None,
                num_workers=num_workers,
            )
            self.publisher.publish(manifest, parent.records)
            work.cleanup()
            _stage_completed(manifest, started, replicas=len(values))
            _event(
                "s2st.catalog.updated",
                revision=revision,
                snapshot_id=manifest.snapshot_id,
                added_samples=manifest.added_pairs,
                total_samples=manifest.total_pairs,
            )
            return FactoryStep(
                factory="speech",
                action=StepAction.COMMITTED,
                manifest=manifest,
            )

    def produce(
        self,
        factory: str,
        backends: Sequence[TranslatorBackend] | Sequence[TTSBackend],
        *,
        translation_batch_size: int = 8,
        tts_batch_size: int = 1,
        commit_samples: int | None = None,
        num_workers: int = 0,
        translation_runner: TranslationRunner | None = None,
        tts_runner: TTSRunner | None = None,
        quality_options: Mapping[str, object] | None = None,
    ) -> FactoryStep:
        """Execute one bounded generation or generated-quality producer step."""

        if factory not in {
            "source",
            "translation",
            "translation_filter",
            "speech",
            "speech_filter",
        }:
            raise ValueError(
                "factory must be source, translation, translation_filter, "
                "speech or speech_filter."
            )
        _positive_int("translation_batch_size", translation_batch_size)
        _positive_int("tts_batch_size", tts_batch_size)
        if commit_samples is not None:
            commit_samples = _positive_int("commit_samples", commit_samples)
        _non_negative_int("num_workers", num_workers)
        if factory == "source":
            return self.source_once(
                commit_samples=commit_samples,
                num_workers=num_workers,
            )
        if factory == "translation":
            return self.translation_once(
                cast(Sequence[TranslatorBackend], backends),
                batch_size=translation_batch_size,
                commit_samples=commit_samples,
                num_workers=num_workers,
                runner=translation_runner,
            )
        if factory == "translation_filter":
            return self.quality_once(
                S2STStage.TRANSLATION,
                num_workers=num_workers,
                options=quality_options,
            )
        if factory == "speech_filter":
            return self.quality_once(
                S2STStage.TTS,
                num_workers=num_workers,
                options=quality_options,
            )
        return self.tts_once(
            cast(Sequence[TTSBackend], backends),
            batch_size=tts_batch_size,
            num_workers=num_workers,
            runner=tts_runner,
        )

    def _source(
        self,
        revision: int,
        *,
        num_workers: int,
        commit_samples: int | None = None,
    ) -> _Snapshot | None:
        if commit_samples is not None:
            commit_samples = _positive_int("source commit_samples", commit_samples)
        latest_revision = self._latest_revision(S2STStage.SOURCE)
        if latest_revision >= revision:
            snapshot = self._snapshot(S2STStage.SOURCE, revision)
            self.publishers[S2STStage.SOURCE].publish(
                snapshot.manifest,
                snapshot.records,
            )
            return snapshot
        if latest_revision != revision - 1:
            raise ValueError(
                "source snapshots must advance one revision at a time: "
                f"latest={latest_revision}, requested={revision}."
            )
        previous = self._latest(S2STStage.SOURCE)
        previous_state = None if previous is None else previous.state
        if previous is not None and previous_state is None:
            raise ValueError("source snapshot is missing its persisted S2ST state.")

        started = time.monotonic()
        plan = plan_growth(
            _commit_limited_config(
                self.config.dataset,
                previous_state=previous_state,
                commit_samples=commit_samples,
            ),
            previous_state,
        )
        if not plan.changed:
            return None
        if plan.revision != revision:
            raise ValueError(
                f"growth planner returned revision {plan.revision}, expected {revision}."
            )

        _event(
            "s2st.plan",
            revision=revision,
            phase=plan.phase.value,
            added_sources=len(plan.added_families),
            added_pairs=len(plan.added_pairs),
            total_sources=len(plan.state.families),
            total_pairs=len(plan.state.pairs),
            source_cursors=[cursor.to_dict() for cursor in plan.state.cursors],
        )
        if (
            previous_state is not None
            and plan.state.speaker_pool_revision != previous_state.speaker_pool_revision
        ):
            _event(
                "s2st.speakers.updated",
                old_count=len(previous_state.declaration.speakers),
                new_count=len(plan.state.declaration.speakers),
                pool_revision=plan.state.speaker_pool_revision,
                effective_source_sequence=len(previous_state.families),
                future_only=True,
            )

        _event(
            "s2st.stage.started",
            stage=S2STStage.SOURCE.value,
            revision=revision,
            phase=plan.phase.value,
            replicas=0,
        )
        families = {family.key: family for family in plan.state.families}
        records = tuple(
            PairIndexRecord.from_plan(families[pair.key.source], pair) for pair in plan.added_pairs
        )
        work = self._work(
            S2STStage.SOURCE,
            None,
            records,
            provider_id=self.config.provider_id(S2STStage.SOURCE),
            config_revision=plan.state.declaration.revision,
            revision=revision,
            previous_snapshot_id=(None if previous is None else previous.manifest.snapshot_id),
            extra={"state": _digest_json(plan.state.to_dict())},
        )
        pending = work.pending(len(records))
        source_keys = tuple(dict.fromkeys(plan.added_pairs[index].key.source for index in pending))
        new_keys = {family.key for family in plan.added_families}
        frozen_sources = _FrozenSources(work)
        inputs: dict[SourceKey, Sample] = {}
        unfrozen_old: set[tuple[str, int]] = set()
        unfrozen_new: list[SourceKey] = []
        for key in source_keys:
            sample = frozen_sources.load(key.slot, key.row)
            if sample is not None:
                inputs[key] = sample
                continue
            if key not in new_keys:
                unfrozen_old.add((key.slot, key.row))
                continue
            unfrozen_new.append(key)

        for value in self.config.dataset.sources(unfrozen_new):
            key = value.key
            prepared_items: dict[Reference, Item] = {
                (Role.SOURCE, Modality.TEXT): value.text,
            }
            if value.audio is not None:
                prepared_items[(Role.SOURCE, Modality.AUDIO)] = value.audio
            frozen_sources.save(key.slot, key.row, prepared_items)
            sample = frozen_sources.load(key.slot, key.row)
            if sample is None:
                raise RuntimeError("failed to freeze S2ST source family input.")
            inputs[key] = sample

        historical = _historical_sources(self.root, self.publisher, unfrozen_old)
        missing = unfrozen_old - set(historical)
        if missing:
            raise ValueError(
                f"published source row is missing for backfill family: {min(missing)}."
            )
        for key in source_keys:
            if key in inputs:
                continue
            previous_sample = historical[(key.slot, key.row)]
            prepared_items = {
                reference: item
                for reference, item in previous_sample.items()
                if reference[0] is Role.SOURCE
            }
            frozen_sources.save(key.slot, key.row, prepared_items)
            sample = frozen_sources.load(key.slot, key.row)
            if sample is None:
                raise RuntimeError("failed to freeze published S2ST source family.")
            inputs[key] = sample

        for index in pending:
            pair = plan.added_pairs[index]
            work.save(index, dict(inputs[pair.key.source]))
        samples = work.dataset(len(records))
        manifest = self._commit(
            stage=S2STStage.SOURCE,
            upstream=None,
            previous=None if previous is None else previous.manifest.snapshot_id,
            samples=samples,
            records=records,
            state=plan.state,
            phase=plan.phase.value,
            previous_coverage=(() if previous is None else previous.manifest.coverage),
            num_workers=num_workers,
        )
        self.publishers[S2STStage.SOURCE].publish(manifest, records)
        work.cleanup()
        _stage_completed(
            manifest,
            started,
            phase=plan.phase.value,
            replicas=0,
        )
        return self._snapshot(S2STStage.SOURCE, revision)

    def _recover_catalog(self, stage: S2STStage) -> SnapshotManifest | None:
        publisher = self.publishers[stage]
        catalog = publisher.load()
        catalog_revision = -1 if not catalog.entries else catalog.entries[-1].revision
        stage_revision = self._latest_revision(stage)
        if catalog_revision > stage_revision:
            raise ValueError(
                f"{stage.value} catalog refers to a missing stage snapshot."
            )
        if catalog_revision == stage_revision:
            if catalog_revision >= 0:
                snapshot = self._snapshot(stage, catalog_revision)
                if catalog.latest_snapshot_id != snapshot.manifest.snapshot_id:
                    raise ValueError(
                        f"{stage.value} catalog latest id does not match its snapshot."
                    )
            return None
        revision = catalog_revision + 1
        snapshot = self._snapshot(stage, revision)
        publisher.publish(snapshot.manifest, snapshot.records)
        _event(
            "s2st.catalog.recovered",
            stage=stage.value,
            revision=revision,
            snapshot_id=snapshot.manifest.snapshot_id,
            added_samples=snapshot.manifest.added_pairs,
            total_samples=snapshot.manifest.total_pairs,
        )
        return snapshot.manifest

    def _work(
        self,
        stage: S2STStage,
        upstream: SnapshotManifest | None,
        records: Sequence[PairIndexRecord],
        *,
        provider_id: str,
        revision: int | None = None,
        config_revision: str | None = None,
        previous_snapshot_id: str | None = None,
        extra: Mapping[str, object] | None = None,
    ) -> _StageWork:
        resolved_revision = revision if upstream is None else upstream.revision
        if resolved_revision is None:
            raise ValueError("source stage work requires an explicit revision.")
        resolved_config = config_revision if upstream is None else upstream.config_revision
        if resolved_config is None:
            raise ValueError("source stage work requires config_revision.")
        identity: dict[str, object] = {
            "lineage_id": self.config.lineage_id,
            "config_revision": resolved_config,
            "stage": stage.value,
            "revision": resolved_revision,
            "upstream_snapshot_id": (None if upstream is None else upstream.snapshot_id),
            "upstream_digest": None if upstream is None else upstream.store_digest,
            "previous_snapshot_id": previous_snapshot_id,
            "provider_id": provider_id,
            "records_digest": _records_digest(records),
            "row_count": len(records),
        }
        if extra is not None:
            identity["options"] = dict(extra)
        return _StageWork(self.root, stage, resolved_revision, identity)

    def _commit(
        self,
        *,
        stage: S2STStage,
        upstream: SnapshotManifest | None,
        previous: str | None,
        samples: Sequence[Sample] | MapStyleABC,
        records: Sequence[PairIndexRecord],
        state: S2STState | None,
        phase: str | None = None,
        previous_coverage: Sequence[tuple[str, int]] | None = None,
        num_workers: int = 0,
    ) -> SnapshotManifest:
        values = tuple(records)
        _non_negative_int("snapshot num_workers", num_workers)
        if not values or len(values) != len(samples):
            raise ValueError("stage samples and pair records must have the same non-zero count.")
        if upstream is None:
            if stage is not S2STStage.SOURCE or state is None:
                raise ValueError("only source snapshots persist state without an upstream.")
            revision = state.revision
            added_sources = len(
                {
                    (record.source_slot, record.source_row)
                    for record in values
                    if record.first_for_source
                }
            )
            total_sources = len(state.families)
            total_pairs = len(state.pairs)
            config_revision = state.declaration.revision
            coverage = _extended_coverage(previous_coverage or (), values)
            if sum(count for _name, count in coverage) != total_pairs:
                raise ValueError("source snapshot coverage does not match persisted total_pairs.")
        else:
            if stage is S2STStage.SOURCE or state is not None:
                raise ValueError("translation and tts snapshots require only an upstream.")
            if previous_coverage is not None:
                raise ValueError("translation and tts snapshots do not accept previous_coverage.")
            revision = upstream.revision
            added_sources = upstream.added_sources
            total_sources = upstream.total_sources
            total_pairs = upstream.total_pairs
            config_revision = upstream.config_revision
            coverage = upstream.coverage

        final = self._snapshot_dir(stage, revision)
        if final.exists():
            existing = self._snapshot(stage, revision)
            if existing.records != values:
                raise ValueError("existing stage snapshot has different pair records.")
            if upstream is not None:
                validate_upstream(existing.manifest, upstream)
            return existing.manifest

        staging_root = self.root / _ASSEMBLY_ROOT
        staging_root.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f"{stage.value}-{revision:08d}-",
                dir=staging_root,
            )
        )
        try:
            store = staging / "store"
            dataset = samples if isinstance(samples, MapStyleABC) else _Rows(samples)
            dataset_factory = (
                _WorkRowsFactory(dataset.work, len(dataset))
                if isinstance(dataset, _WorkRows) and num_workers > 0
                else None
            )
            # Keep decoded waveform rows and their final writes in one process.
            dataset.write(
                store,
                dataset_id=(f"s2st-{stage.value}-{self.config.lineage_id[:12]}-{revision:08d}"),
                split="generation",
                num_workers=0,
                dataset_factory=dataset_factory,
            )
            _write_records(store / _PAIRS_FILE, values)
            if state is not None:
                _write_json(
                    store / _STATE_FILE,
                    {
                        "schema": _STATE_SCHEMA,
                        "phase": phase,
                        "state": state.to_dict(),
                    },
                )
            digest = store_digest(store)
            store_path = str((final / "store").relative_to(self.root))
            snapshot_id = _snapshot_id(
                lineage_id=self.config.lineage_id,
                config_revision=config_revision,
                revision=revision,
                stage=stage,
                upstream=None if upstream is None else upstream.snapshot_id,
                previous=previous,
                store_digest_value=digest,
            )
            manifest = SnapshotManifest(
                lineage_id=self.config.lineage_id,
                config_revision=config_revision,
                revision=revision,
                stage=stage,
                snapshot_id=snapshot_id,
                upstream_snapshot_id=None if upstream is None else upstream.snapshot_id,
                upstream_digest=None if upstream is None else upstream.store_digest,
                previous_snapshot_id=previous,
                added_sources=added_sources,
                added_pairs=len(values),
                total_sources=total_sources,
                total_pairs=total_pairs,
                coverage=coverage,
                store_path=store_path,
                store_digest=digest,
            )
            write_snapshot_manifest(staging / _SNAPSHOT_FILE, manifest)
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging, final)
            return manifest
        except BaseException:
            if staging.exists():
                shutil.rmtree(staging)
            raise

    def _snapshot(self, stage: S2STStage, revision: int) -> _Snapshot:
        directory = self._snapshot_dir(stage, revision)
        manifest = read_snapshot_manifest(directory / _SNAPSHOT_FILE)
        if manifest.lineage_id != self.config.lineage_id:
            raise ValueError("stage snapshot lineage does not match generation config.")
        if manifest.stage is not stage or manifest.revision != revision:
            raise ValueError("stage snapshot path does not match its manifest.")
        expected_store = str((directory / "store").relative_to(self.root))
        if manifest.store_path != expected_store:
            raise ValueError("stage snapshot store_path does not match its revision path.")
        store = self.root / manifest.store_path
        actual_digest = store_digest(store)
        if actual_digest != manifest.store_digest:
            raise ValueError("stage snapshot store digest changed.")
        records = _read_records(store / _PAIRS_FILE)
        if len(records) != manifest.added_pairs:
            raise ValueError("stage pair record count does not match the manifest.")
        dataset = AnyDataset.from_store(store)
        try:
            if len(dataset) != len(records):
                raise ValueError("stage store sample count does not match pair records.")
        finally:
            _close_dataset(dataset)
        state = _read_state(store / _STATE_FILE) if stage is S2STStage.SOURCE else None
        if state is not None:
            if state.lineage_id != manifest.lineage_id or state.revision != revision:
                raise ValueError("persisted S2ST state does not match source manifest.")
            if len(state.families) != manifest.total_sources:
                raise ValueError("persisted S2ST source count does not match manifest.")
            if len(state.pairs) != manifest.total_pairs:
                raise ValueError("persisted S2ST pair count does not match manifest.")
            if state.declaration.revision != manifest.config_revision:
                raise ValueError("persisted S2ST config revision does not match manifest.")
        if stage is S2STStage.TRANSLATION:
            parent = self._snapshot(S2STStage.SOURCE, revision)
            validate_upstream(manifest, parent.manifest)
            if records != parent.records:
                raise ValueError("translation pair records differ from source snapshot.")
        elif stage is S2STStage.TTS:
            parent = self._snapshot(S2STStage.TRANSLATION, revision)
            validate_upstream(manifest, parent.manifest)
            if records != parent.records:
                raise ValueError("tts pair records differ from translation snapshot.")
        return _Snapshot(manifest, records, store, state)

    def _latest(self, stage: S2STStage) -> _Snapshot | None:
        revision = self._latest_revision(stage)
        return None if revision < 0 else self._snapshot(stage, revision)

    def _latest_revision(self, stage: S2STStage) -> int:
        root = self.root / _SNAPSHOT_ROOT / stage.value
        if not root.exists():
            return -1
        revisions: list[int] = []
        for path in root.iterdir():
            if not path.is_dir() or len(path.name) != 8 or not path.name.isdigit():
                raise ValueError(f"invalid S2ST {stage.value} snapshot path: {path}.")
            revisions.append(int(path.name))
        revisions.sort()
        if revisions != list(range(len(revisions))):
            raise ValueError(f"S2ST {stage.value} snapshot revisions must be dense.")
        return -1 if not revisions else revisions[-1]

    def _snapshot_dir(self, stage: S2STStage, revision: int) -> Path:
        return self.root / _SNAPSHOT_ROOT / stage.value / f"{revision:08d}"

    def _cleanup_committed_work(self, stage: S2STStage) -> None:
        work_root = self.root / _STAGING_ROOT / stage.value
        if not work_root.exists():
            return
        latest_revision = self._latest_revision(stage)
        for path in work_root.iterdir():
            if not path.is_dir() or len(path.name) != 8 or not path.name.isdigit():
                continue
            if int(path.name) <= latest_revision:
                shutil.rmtree(path)

    def _factory_lock(self, factory: str) -> FileLock:
        return FileLock(
            self.root / _LOCK_ROOT / f"{factory}.lock",
            wait_timeout=self.lock_timeout,
        )


class FakeTranslator:
    """Small deterministic backend for local workflow and recovery tests."""

    def config_hash(self) -> str:
        return "workspace-fake-translator-v1"

    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[str],
        target_languages: Sequence[str],
    ) -> list[str]:
        if len(texts) != len(source_languages) or len(texts) != len(target_languages):
            raise ValueError("fake translation inputs must have equal lengths.")
        return [
            f"fake {source}->{target}: {text}"
            for text, source, target in zip(texts, source_languages, target_languages)
        ]


@dataclass(frozen=True)
class _FakeTTSOutput:
    waveform: torch.Tensor
    sample_rate: int
    duration: float


class FakeTTS:
    """Small deterministic waveform backend for local workflow tests."""

    sample_rate = 16000

    def config_hash(self) -> str:
        return "workspace-fake-tts-v1"

    def synthesize(
        self,
        text: str,
        options: object | None = None,
        **kwargs: object,
    ) -> _FakeTTSOutput:
        speaker = None if options is None else getattr(options, "speaker", None)
        language = None if options is None else getattr(options, "language", None)
        reference = kwargs.get("reference_audio")
        payload = f"{text}|{speaker}|{language}|{reference is not None}".encode()
        offset = int.from_bytes(hashlib.sha256(payload).digest()[:2], "big") / 65535
        waveform = torch.arange(32, dtype=torch.float32).unsqueeze(0) / 32 + offset
        return _FakeTTSOutput(
            waveform=waveform,
            sample_rate=self.sample_rate,
            duration=waveform.shape[-1] / self.sample_rate,
        )


def config_from_environment(
    environment: Mapping[str, str],
    *,
    tts_options: Mapping[str, object] | None = None,
) -> GenerationConfig:
    """Resolve the generation resource from ``S2ST_ROOT`` and JSON payload."""

    root = Path(_required(environment, "S2ST_ROOT")).expanduser().resolve()
    try:
        raw = json.loads(_required(environment, "S2ST_CONFIG_JSON"))
    except json.JSONDecodeError as error:
        raise ValueError("S2ST_CONFIG_JSON must contain valid JSON.") from error
    payload = _mapping(raw, "S2ST_CONFIG_JSON")
    if payload.get("schema") != GENERATION_SCHEMA:
        raise ValueError("unsupported S2ST generation config schema.")

    language_values = _list(payload.get("languages"), "languages")
    languages: dict[str, list[Mapping[str, object]]] = {}
    for raw_language in language_values:
        declaration = _mapping(raw_language, "language declaration")
        language = _string(declaration.get("language"), "language")
        if language in languages:
            raise ValueError(f"duplicate S2ST language: {language!r}.")
        languages[language] = [
            _mapping(value, "source declaration")
            for value in _list(declaration.get("sources"), "sources")
        ]

    translator = _profile("translator", _mapping(payload.get("translator"), "translator"))
    tts = _profile("tts", _mapping(payload.get("tts"), "tts"))
    voice = _mapping(payload.get("voice"), "voice")
    mode = _string(voice.get("mode"), "voice mode")
    growth = _mapping(payload.get("growth"), "growth")
    name = _string(payload.get("name"), "dataset name")
    translator_name = _string(translator.get("name"), "translator name")
    tts_name = _string(tts.get("name"), "tts name")
    initial_sources = _integer(
        growth.get("initial_sources"),
        "initial_sources",
        minimum=1,
    )
    interval_sources = _integer(
        growth.get("interval_sources"),
        "interval_sources",
        minimum=1,
    )
    if mode == "speaker":
        speakers = tuple(
            _string(value, "speaker") for value in _list(voice.get("speakers"), "speakers")
        )
        resource = source(
            root=root,
            name=name,
            languages=languages,
            translator=translator_name,
            tts=tts_name,
            initial_sources=initial_sources,
            interval_sources=interval_sources,
            speaker_list=speakers,
            speaker_seed=_integer(voice.get("seed"), "speaker seed", minimum=0),
        )
    elif mode == "reference":
        resource = source(
            root=root,
            name=name,
            languages=languages,
            translator=translator_name,
            tts=tts_name,
            initial_sources=initial_sources,
            interval_sources=interval_sources,
            reference_audio=True,
        )
    else:
        raise ValueError("voice mode must be speaker or reference.")
    canonical_json = resource.generate().factories["translation"].environment["S2ST_CONFIG_JSON"]
    canonical = _mapping(json.loads(canonical_json), "canonical generation config")
    if translator != canonical.get("translator"):
        raise ValueError(
            "S2ST_CONFIG_JSON translator profile does not match the canonical workspace profile."
        )
    if tts != canonical.get("tts"):
        raise ValueError(
            "S2ST_CONFIG_JSON TTS profile does not match the canonical workspace profile."
        )
    lineage_id = _string(payload.get("lineage_id"), "lineage_id")
    revision = _string(payload.get("config_revision"), "config_revision")
    if resource.lineage_id != lineage_id:
        raise ValueError("S2ST_CONFIG_JSON lineage_id does not match its declarations.")
    if resource.config.declaration.revision != revision:
        raise ValueError("S2ST_CONFIG_JSON config_revision does not match its declarations.")
    if payload != canonical:
        raise ValueError(
            "S2ST_CONFIG_JSON does not match the canonical workspace generation config."
        )
    return GenerationConfig.from_resource(
        resource,
        translator=translator,
        tts=tts,
        tts_options=tts_options,
    )


def _translation_partitions(
    snapshot: _Snapshot,
    work: _StageWork,
    *,
    config: GenerationConfig,
    replicas: int,
    batch_size: int,
    num_workers: int,
) -> tuple[TranslationPartition, ...]:
    pending = work.pending(len(snapshot.records))
    return tuple(
        TranslationPartition(
            config=config,
            store=snapshot.store,
            records=snapshot.records,
            indexes=indexes,
            work=work,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        for indexes in _partitions(pending, replicas)
    )


def _tts_partitions(
    snapshot: _Snapshot,
    work: _StageWork,
    *,
    config: GenerationConfig,
    provider_id: str,
    replicas: int,
    batch_size: int,
    num_workers: int,
) -> tuple[TTSPartition, ...]:
    pending = work.pending(len(snapshot.records))
    groups: dict[tuple[str, int], list[int]] = {}
    for index in pending:
        record = snapshot.records[index]
        groups.setdefault((record.source_slot, record.source_row), []).append(index)
    partitions: list[list[int]] = [[] for _replica in range(replicas)]
    for group_index, indexes in enumerate(groups.values()):
        partitions[group_index % replicas].extend(indexes)
    return tuple(
        TTSPartition(
            config=config,
            store=snapshot.store,
            records=snapshot.records,
            indexes=tuple(indexes),
            work=work,
            provider_id=provider_id,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        for indexes in partitions
    )


def execute_translation_partition(
    backend: TranslatorBackend,
    task: TranslationPartition,
) -> None:
    if not task.indexes:
        return
    provider = TranslationProvider(_CanonicalTranslator(backend, task.config))
    for batch in _sample_batches(
        task.store,
        len(task.records),
        task.indexes,
        batch_size=task.batch_size,
        num_workers=task.num_workers,
    ):
        indexes = tuple(index for index, _sample in batch)
        samples = tuple(sample for _index, sample in batch)
        requests = tuple(
            translation_request(sample, Lang(task.records[index].target_language))
            for index, sample in zip(indexes, samples, strict=True)
        )
        outputs = provider.call_batch(requests)
        for index, request, output in zip(indexes, requests, outputs, strict=True):
            result = {
                **request,
                (Role.TARGET, Modality.TEXT): output[Role.TARGET, Modality.TEXT],
            }
            task.work.save(index, result)


def execute_tts_partition(
    backend: TTSBackend,
    task: TTSPartition,
) -> None:
    if not task.indexes:
        return
    voice = task.config.dataset.voice
    source_keys = {
        (task.records[index].source_slot, task.records[index].source_row) for index in task.indexes
    }
    new_source_keys = {
        (record.source_slot, record.source_row)
        for record in task.records
        if record.first_for_source
    }
    publisher = CatalogPublisher(
        task.config.root,
        task.config.lineage_id,
        stage=S2STStage.TTS,
    )
    historical_samples = _historical_sources(
        task.config.root,
        publisher,
        source_keys - new_source_keys,
    )
    historical = {key: _audio(sample, Role.SOURCE) for key, sample in historical_samples.items()}
    for batch in _sample_batches(
        task.store,
        len(task.records),
        task.indexes,
        batch_size=task.batch_size,
        num_workers=task.num_workers,
    ):
        rows = tuple(
            (
                index,
                task.records[index],
                dict(loaded),
                _text(loaded, Role.SOURCE),
                _text(loaded, Role.TARGET),
            )
            for index, loaded in batch
        )
        if isinstance(voice, SpeakerList):
            source_audios = _speaker_source_audios(
                root=task.config.root,
                backend=backend,
                config=task.config,
                provider_id=task.provider_id,
                lineage_id=task.config.lineage_id,
                rows=tuple((record, source_text) for _, record, _, source_text, _ in rows),
                historical=historical,
                new_source_keys=new_source_keys,
                options=task.config.tts_options,
            )
            requests = tuple(
                _TTSRequest(
                    text=target_text,
                    language=record.target_language,
                    speaker=_speaker_id(record),
                    reference=None,
                )
                for _, record, _, _, target_text in rows
            )
        else:
            source_audios = {}
            requests_list: list[_TTSRequest] = []
            for _, record, sample, _, target_text in rows:
                source_key = (record.source_slot, record.source_row)
                source_audio = historical.get(source_key)
                if source_audio is None:
                    if source_key not in new_source_keys:
                        raise ValueError(
                            "published reference waveform is missing for "
                            f"backfill family: {source_key}."
                        )
                    source_audio = _audio(sample, Role.SOURCE)
                source_audios[source_key] = source_audio
                requests_list.append(
                    _TTSRequest(
                        text=target_text,
                        language=record.target_language,
                        speaker=None,
                        reference=source_audio,
                    )
                )
            requests = tuple(requests_list)
        target_audios = _resilient_tts_audios(
            backend,
            requests,
            config=task.config,
            options=task.config.tts_options,
            operation="target",
        )
        for (index, record, sample, _, _), target_audio in zip(
            rows,
            target_audios,
            strict=True,
        ):
            source_audio = source_audios[(record.source_slot, record.source_row)]
            sample[(Role.SOURCE, Modality.AUDIO)] = source_audio
            sample[(Role.TARGET, Modality.AUDIO)] = target_audio
            task.work.save(index, sample)


Backend = TypeVar("Backend")
Partition = TypeVar("Partition")


def _parallel(
    backends: Sequence[Backend],
    partitions: Sequence[Partition],
    worker: Callable[[Backend, Partition], None],
) -> None:
    with ThreadPoolExecutor(max_workers=len(backends)) as executor:
        futures = [
            executor.submit(worker, backend, indexes)
            for backend, indexes in zip(backends, partitions)
            if getattr(indexes, "indexes", ())
        ]
        for future in futures:
            future.result()


def _sample_batches(
    store: Path,
    count: int,
    indexes: tuple[int, ...],
    *,
    batch_size: int,
    num_workers: int,
) -> Iterator[tuple[tuple[int, Sample], ...]]:
    rows = _PhysicalRows(store, count)
    kwargs: dict[str, object] = {
        "batch_size": batch_size,
        "collate_fn": _collate_rows,
        "num_workers": num_workers,
        "sampler": _IndexSampler(indexes),
    }
    if num_workers > 0:
        kwargs["multiprocessing_context"] = "spawn"
    loader = DataLoader(rows, **cast(dict[str, Any], kwargs))
    try:
        yield from cast(Iterator[tuple[tuple[int, Sample], ...]], iter(loader))
    finally:
        rows.close()


def _collate_rows(
    rows: Sequence[tuple[int, Sample]],
) -> tuple[tuple[int, Sample], ...]:
    return tuple(rows)


def _partitions(indexes: Sequence[int], replicas: int) -> tuple[tuple[int, ...], ...]:
    values: list[list[int]] = [[] for _replica in range(replicas)]
    for offset, index in enumerate(indexes):
        values[offset % replicas].append(index)
    return tuple(tuple(value) for value in values)


def _decision_key(producer: object) -> str | None:
    key = getattr(producer, "decision_key", None)
    if not callable(key):
        return None
    value = key()
    if not isinstance(value, str) or not value:
        raise ValueError("source decision_key() must return a non-empty string.")
    return value


def _decision_status(producer: object) -> DecisionStatus:
    status = getattr(producer, "decision_status", None)
    if not callable(status):
        raise TypeError("source decision producer is missing decision_status().")
    return cast(DecisionStatus, status())


def _produce_decisions(
    producer: object,
    *,
    num_workers: int,
    options: Mapping[str, object],
) -> DecisionStatus:
    produce = getattr(producer, "produce_decisions", None)
    if not callable(produce):
        raise TypeError("source decision producer is missing produce_decisions().")
    kwargs = dict(options)
    kwargs.setdefault("num_workers", num_workers)
    return cast(DecisionStatus, produce(**kwargs))


def _synthesize_audio(
    backend: TTSBackend,
    text: str,
    *,
    config: GenerationConfig,
    language: str,
    speaker: str | None,
    reference: AudioItem | None,
    options: Mapping[str, object],
) -> AudioItem:
    from anytrain.tts import WaveformReference

    resolved = _resolved_tts_options(
        config,
        language=language,
        speaker=speaker,
        options=options,
    )
    kwargs: dict[str, object] = {}
    if reference is not None:
        waveform, sample_rate = _waveform(reference)
        kwargs["reference_audio"] = WaveformReference(waveform, sample_rate)
    output = backend.synthesize(text, resolved, **kwargs)
    if isinstance(output, Sequence):
        raise TypeError("single-text TTS synthesis must return one TTSOutput.")
    return _audio_output(output, speaker=speaker)


def _resilient_tts_audios(
    backend: TTSBackend,
    requests: Sequence[_TTSRequest],
    *,
    config: GenerationConfig,
    options: Mapping[str, object],
    operation: str,
) -> tuple[AudioItem, ...]:
    def on_oom(batch_size: int, left_size: int, right_size: int) -> None:
        _LOGGER.warning(
            "s2st.tts.oom_split %s",
            json.dumps(
                {
                    "batch_size": batch_size,
                    "left_size": left_size,
                    "operation": operation,
                    "right_size": right_size,
                },
                sort_keys=True,
            ),
        )

    outputs = tuple(
        iter_resilient_batch_outputs(
            requests,
            lambda batch: _synthesize_audio_batch(
                backend,
                batch,
                config=config,
                options=options,
            ),
            on_oom=on_oom,
        )
    )
    if len(outputs) != len(requests):
        raise ValueError("TTS batch output count does not match its input batch.")
    return outputs


def _synthesize_audio_batch(
    backend: TTSBackend,
    requests: Sequence[_TTSRequest],
    *,
    config: GenerationConfig,
    options: Mapping[str, object],
) -> tuple[AudioItem, ...]:
    from anytrain.tts import TTSOptions, WaveformReference

    if not requests:
        return ()
    if len(requests) == 1:
        request = requests[0]
        return (
            _synthesize_audio(
                backend,
                request.text,
                config=config,
                language=request.language,
                speaker=request.speaker,
                reference=request.reference,
                options=options,
            ),
        )

    texts = [request.text for request in requests]
    speakers = [request.speaker for request in requests]
    if all(speaker is not None for speaker in speakers):
        synthesize_custom_voice = getattr(backend, "synthesize_custom_voice", None)
        if not callable(synthesize_custom_voice):
            return tuple(
                _synthesize_audio(
                    backend,
                    request.text,
                    config=config,
                    language=request.language,
                    speaker=request.speaker,
                    reference=request.reference,
                    options=options,
                )
                for request in requests
            )
        languages = [config.tts_language(request.language) for request in requests]
        if any(language is None for language in languages):
            raise ValueError("speaker-conditioned TTS batches require model languages.")
        outputs = synthesize_custom_voice(
            texts,
            speakers=cast(list[str], speakers),
            languages=cast(list[str], languages),
            options=cast(Any, TTSOptions)(**dict(options)),
        )
    elif all(speaker is None for speaker in speakers):
        language_names = [config.tts_language(request.language) for request in requests]
        if len(set(language_names)) > 1:
            return tuple(
                _synthesize_audio(
                    backend,
                    request.text,
                    config=config,
                    language=request.language,
                    speaker=None,
                    reference=request.reference,
                    options=options,
                )
                for request in requests
            )
        values = dict(options)
        if language_names[0] is not None:
            values["language"] = language_names[0]
        references = []
        for request in requests:
            if request.reference is None:
                raise ValueError("reference-conditioned TTS batches require reference audio.")
            waveform, sample_rate = _waveform(request.reference)
            references.append(WaveformReference(waveform, sample_rate))
        outputs = backend.synthesize(
            texts,
            cast(Any, TTSOptions)(**values),
            reference_audios=references,
        )
    else:
        raise ValueError("TTS batches cannot mix speaker and reference conditioning.")
    if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
        raise TypeError("batched TTS synthesis must return a sequence.")
    if len(outputs) != len(requests):
        raise ValueError("batched TTS synthesis output count mismatch.")
    return tuple(
        _audio_output(output, speaker=request.speaker)
        for request, output in zip(requests, outputs, strict=True)
    )


def _resolved_tts_options(
    config: GenerationConfig,
    *,
    language: str,
    speaker: str | None,
    options: Mapping[str, object],
) -> object:
    from anytrain.tts import TTSOptions

    values = dict(options)
    if speaker is not None:
        values["speaker"] = speaker
    language_name = config.tts_language(language)
    if language_name is not None:
        values["language"] = language_name
    return cast(Any, TTSOptions)(**values)


def _audio_output(output: object, *, speaker: str | None) -> AudioItem:
    waveform = getattr(output, "waveform", None)
    sample_rate = getattr(output, "sample_rate", None)
    duration = getattr(output, "duration", None)
    if not isinstance(waveform, torch.Tensor) or waveform.ndim != 2:
        raise TypeError("TTS output waveform must be a rank-2 Tensor.")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise TypeError("TTS output sample_rate must be a positive integer.")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration <= 0:
        raise TypeError("TTS output duration must be positive.")
    meta: dict[AudioMeta, object] = {AudioMeta.DURATION: float(duration)}
    if speaker is not None:
        meta[AudioMeta.SPEAKER_ID] = speaker
    return AudioItem(
        views={AudioView.WAVEFORM: (waveform.detach().cpu().contiguous(), sample_rate)},
        meta=meta,
    )


def _speaker_source_audios(
    *,
    root: Path,
    backend: TTSBackend,
    config: GenerationConfig,
    provider_id: str,
    lineage_id: str,
    rows: Sequence[tuple[PairIndexRecord, str]],
    historical: Mapping[tuple[str, int], AudioItem],
    new_source_keys: set[tuple[str, int]],
    options: Mapping[str, object],
) -> dict[tuple[str, int], AudioItem]:
    resolved: dict[tuple[str, int], AudioItem] = {}
    pending: list[_SourceAudioPlan] = []
    seen: set[tuple[str, int]] = set()
    for record, text in rows:
        source_key = (record.source_slot, record.source_row)
        if source_key in seen:
            continue
        seen.add(source_key)
        plan = _source_audio_plan(
            root=root,
            config=config,
            provider_id=provider_id,
            lineage_id=lineage_id,
            record=record,
            text=text,
        )
        published = historical.get(source_key)
        with FileLock(plan.lock_path, wait_timeout=3600.0):
            if source_key not in new_source_keys and published is None:
                raise ValueError(
                    f"published source waveform is missing for backfill family: {source_key}."
                )
            cached = _read_source_audio(plan.directory, plan.identity)
            if published is not None:
                if cached is not None and not _same_waveform(cached, published):
                    raise ValueError(
                        "cached source waveform differs from the published family source."
                    )
                if cached is None:
                    _write_source_audio(plan.directory, plan.identity, published)
                resolved[source_key] = published
            elif cached is not None:
                resolved[source_key] = cached
            else:
                pending.append(plan)

    generated = _resilient_tts_audios(
        backend,
        tuple(plan.request for plan in pending),
        config=config,
        options=options,
        operation="source",
    )
    for plan, audio in zip(pending, generated, strict=True):
        with FileLock(plan.lock_path, wait_timeout=3600.0):
            cached = _read_source_audio(plan.directory, plan.identity)
            if cached is None:
                _write_source_audio(plan.directory, plan.identity, audio)
                cached = audio
            resolved[plan.key] = cached
    return resolved


def _source_audio_plan(
    *,
    root: Path,
    config: GenerationConfig,
    provider_id: str,
    lineage_id: str,
    record: PairIndexRecord,
    text: str,
) -> _SourceAudioPlan:
    speaker = _speaker_id(record)
    source_id = f"{record.source_slot}:{record.source_row}"
    key = hashlib.sha256(source_id.encode()).hexdigest()
    directory = root / "source-audio" / key
    identity = {
        "schema": _SOURCE_AUDIO_SCHEMA,
        "lineage_id": lineage_id,
        "provider_id": provider_id,
        "source_slot": record.source_slot,
        "source_row": record.source_row,
        "source_language": record.source_language,
        "speaker_id": speaker,
        "text_digest": hashlib.sha256(text.encode()).hexdigest(),
    }
    return _SourceAudioPlan(
        key=(record.source_slot, record.source_row),
        request=_TTSRequest(
            text=text,
            language=record.source_language,
            speaker=speaker,
            reference=None,
        ),
        directory=directory,
        identity=identity,
        lock_path=root / _LOCK_ROOT / "source-audio" / f"{key}.lock",
    )


def _speaker_id(record: PairIndexRecord) -> str:
    if record.speaker_id is None:
        raise ValueError("speaker-list rows require a persisted speaker id.")
    return record.speaker_id


def _read_source_audio(
    directory: Path,
    identity: Mapping[str, object],
) -> AudioItem | None:
    if not directory.exists():
        _recover_source_audio(directory, identity)
    if not directory.exists():
        return None
    existing = _mapping(_read_json(directory / "identity.json"), "source audio identity")
    if existing != identity:
        raise ValueError("cached S2ST source audio identity changed.")
    expected = (directory / _ROW_DIGEST_FILE).read_text(encoding="utf-8").strip()
    store = directory / "store"
    if store_digest(store) != expected:
        raise ValueError("cached S2ST source audio digest changed.")
    dataset = AnyDataset.from_store(store)
    try:
        if len(dataset) != 1:
            raise ValueError("cached S2ST source audio must contain one row.")
        return _audio(dataset[0], Role.SOURCE)
    finally:
        _close_dataset(dataset)


def _recover_source_audio(
    directory: Path,
    identity: Mapping[str, object],
) -> None:
    if not directory.parent.exists():
        return
    valid: list[Path] = []
    for candidate in sorted(directory.parent.glob(f".{directory.name}-*")):
        identity_path = candidate / "identity.json"
        digest_path = candidate / _ROW_DIGEST_FILE
        store = candidate / "store"
        if not identity_path.is_file() or not digest_path.is_file() or not store.is_dir():
            shutil.rmtree(candidate)
            continue
        existing = _mapping(_read_json(identity_path), "source audio identity")
        expected = digest_path.read_text(encoding="utf-8").strip()
        if existing != identity or store_digest(store) != expected:
            shutil.rmtree(candidate)
            continue
        valid.append(candidate)
    if not valid:
        return
    digests = {
        (candidate / _ROW_DIGEST_FILE).read_text(encoding="utf-8").strip() for candidate in valid
    }
    if len(digests) != 1:
        raise ValueError("multiple staged source waveforms disagree.")
    os.replace(valid[0], directory)
    for candidate in valid[1:]:
        shutil.rmtree(candidate)


def _write_source_audio(
    directory: Path,
    identity: Mapping[str, object],
    audio: AudioItem,
) -> None:
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    try:
        store = temporary / "store"
        _Rows((cast(Sample, {(Role.SOURCE, Modality.AUDIO): audio}),)).write(
            store,
            dataset_id=f"s2st-source-audio-{directory.name[:16]}",
            split="generation",
            num_workers=0,
        )
        _write_json(temporary / "identity.json", identity)
        (temporary / _ROW_DIGEST_FILE).write_text(
            store_digest(store) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, directory)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def _historical_sources(
    root: Path,
    publisher: CatalogPublisher,
    source_keys: set[tuple[str, int]],
) -> dict[tuple[str, int], Sample]:
    found: dict[tuple[str, int], Sample] = {}
    if not source_keys:
        return found
    catalog = publisher.load()
    locations = catalog_source_locations(catalog, source_keys)
    grouped: dict[FinalCatalogEntry, dict[tuple[str, int], int]] = {}
    for key, (entry, local_index) in locations.items():
        grouped.setdefault(entry, {})[key] = local_index
    for entry, selected in grouped.items():
        store = root / entry.store_path
        validate_catalog_entry(root, entry)
        dataset = AnyDataset.from_store(store)
        try:
            if len(dataset) != entry.sample_count:
                raise ValueError("historical S2ST store count does not match its catalog entry.")
            for key, index in selected.items():
                sample = dataset[index]
                _text(sample, Role.SOURCE)
                _audio(sample, Role.SOURCE)
                found[key] = sample
        finally:
            _close_dataset(dataset)
    return found


def _same_waveform(first: AudioItem, second: AudioItem) -> bool:
    first_waveform, first_rate = _waveform(first)
    second_waveform, second_rate = _waveform(second)
    return first_rate == second_rate and torch.equal(first_waveform, second_waveform)


def _extended_coverage(
    previous: Sequence[tuple[str, int]],
    records: Sequence[PairIndexRecord],
) -> tuple[tuple[str, int], ...]:
    counts = dict(previous)
    for record in records:
        name = f"{record.source_language}->{record.target_language}"
        counts[name] = counts.get(name, 0) + 1
    return tuple(sorted(counts.items()))


def _commit_limited_config(
    config: S2STConfig,
    *,
    previous_state: S2STState | None,
    commit_samples: int | None,
) -> S2STConfig:
    if commit_samples is None:
        return config
    targets_per_source = max(1, len(config.languages) - 1)
    source_limit = max(1, commit_samples // targets_per_source)
    growth = config.growth
    initial_sources = (
        min(growth.initial_sources, source_limit)
        if previous_state is None
        else growth.initial_sources
    )
    interval_sources = (
        growth.interval_sources
        if previous_state is None
        else min(growth.interval_sources, source_limit)
    )
    if (
        initial_sources == growth.initial_sources
        and interval_sources == growth.interval_sources
    ):
        return config
    return replace(
        config,
        growth=Growth(
            initial_sources=initial_sources,
            interval_sources=interval_sources,
        ),
    )


def _snapshot_id(
    *,
    lineage_id: str,
    config_revision: str,
    revision: int,
    stage: S2STStage,
    upstream: str | None,
    previous: str | None,
    store_digest_value: str,
) -> str:
    payload = json.dumps(
        {
            "lineage_id": lineage_id,
            "config_revision": config_revision,
            "revision": revision,
            "stage": stage.value,
            "upstream": upstream,
            "previous": previous,
            "store_digest": store_digest_value,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _write_records(path: Path, records: Sequence[PairIndexRecord]) -> None:
    path.write_text(
        "".join(
            json.dumps(
                {"schema": PAIR_INDEX_SCHEMA, **record.to_dict()},
                sort_keys=True,
            )
            + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


def _read_records(path: Path) -> tuple[PairIndexRecord, ...]:
    records: list[PairIndexRecord] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid S2ST pair JSON at {path}:{line_number}.") from error
        value = _mapping(raw, "pair index row")
        if value.get("schema") != PAIR_INDEX_SCHEMA:
            raise ValueError(f"unsupported pair schema at {path}:{line_number}.")
        records.append(PairIndexRecord.from_dict(value))
    if not records:
        raise ValueError(f"S2ST pair index is empty: {path}.")
    return tuple(records)


def _read_state(path: Path) -> S2STState:
    value = _mapping(_read_json(path), "S2ST state")
    if value.get("schema") != _STATE_SCHEMA:
        raise ValueError("unsupported workspace S2ST state schema.")
    return S2STState.from_dict(value.get("state"))


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON file: {path}.") from error


def _text(sample: Sample, role: Role) -> str:
    item = sample.get((role, Modality.TEXT))
    if not isinstance(item, TextItem):
        raise TypeError(f"S2ST {role.value} text must be a TextItem.")
    value = item.views.get(TextView.TEXT)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"S2ST {role.value} text view must be non-empty.")
    return value


def _audio(sample: Sample, role: Role) -> AudioItem:
    item = sample.get((role, Modality.AUDIO))
    if not isinstance(item, AudioItem):
        raise TypeError(f"S2ST {role.value} audio must be an AudioItem.")
    _waveform(item)
    return item


def _waveform(item: AudioItem) -> tuple[torch.Tensor, int]:
    value = item.views.get(AudioView.WAVEFORM)
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or not isinstance(value[0], torch.Tensor)
        or value[0].ndim != 2
        or isinstance(value[1], bool)
        or not isinstance(value[1], int)
        or value[1] <= 0
    ):
        raise TypeError("S2ST waveform view must be a ([channels, time], sample_rate) tuple.")
    return value


def _backend_provider_id(
    profile_id: str,
    backends: Sequence[object],
) -> str:
    identities: set[str] = set()
    for backend in backends:
        config_hash = getattr(backend, "config_hash", None)
        if callable(config_hash):
            value = config_hash()
            if not isinstance(value, str) or not value:
                raise ValueError("backend config_hash() must return a non-empty string.")
            identities.add(value)
        else:
            identities.add(f"{type(backend).__module__}.{type(backend).__qualname__}")
    if len(identities) != 1:
        raise ValueError("all replicas for one factory must have the same config identity.")
    return _digest_json({"profile_id": profile_id, "backend_config_hash": next(iter(identities))})


def _records_digest(records: Sequence[PairIndexRecord]) -> str:
    return _digest_json([record.to_dict() for record in records])


def _digest_json(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _backends(name: str, values: Sequence[Backend]) -> tuple[Backend, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} backends must be a sequence.")
    backends = tuple(values)
    if not backends:
        raise ValueError(f"{name} requires at least one backend replica.")
    return backends


def _stage_completed(
    manifest: SnapshotManifest,
    started: float,
    **details: object,
) -> None:
    _event(
        "s2st.stage.completed",
        stage=manifest.stage.value,
        revision=manifest.revision,
        snapshot_id=manifest.snapshot_id,
        added_sources=manifest.added_sources,
        added_pairs=manifest.added_pairs,
        total_sources=manifest.total_sources,
        total_pairs=manifest.total_pairs,
        upstream_snapshot_id=manifest.upstream_snapshot_id,
        previous_snapshot_id=manifest.previous_snapshot_id,
        store_path=manifest.store_path,
        store_digest=manifest.store_digest,
        elapsed_seconds=time.monotonic() - started,
        **details,
    )


def _event(name: str, **values: object) -> None:
    _LOGGER.info("%s %s", name, json.dumps(values, sort_keys=True))


def _close_dataset(dataset: AnyDataset) -> None:
    prepared = dataset.dataset
    close = getattr(prepared, "close", None)
    if callable(close):
        close()


def _required(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name)
    if value is None or not value.strip():
        raise ValueError(f"{name} is required.")
    return value


def _profile(name: str, value: Mapping[str, object]) -> Mapping[str, object]:
    for profile_field in ("name", "model", "revision", "runtime"):
        _string(value.get(profile_field), f"{name} {profile_field}")
    return value


_TTS_FACTORY_OPTION_KEYS = frozenset(
    ("max_new_tokens", "temperature", "top_p", "seed", "extra")
)


def _tts_options(value: Mapping[str, object]) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError("TTS factory options must be a mapping.")
    unknown = set(value) - _TTS_FACTORY_OPTION_KEYS
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unsupported TTS factory options: {names}.")
    if "max_new_tokens" in value:
        _integer(value["max_new_tokens"], "TTS max_new_tokens", minimum=1)
    if "temperature" in value:
        temperature = value["temperature"]
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise TypeError("TTS temperature must be numeric.")
        if temperature <= 0:
            raise ValueError("TTS temperature must be positive.")
    if "top_p" in value:
        top_p = value["top_p"]
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            raise TypeError("TTS top_p must be numeric.")
        if not 0 < top_p <= 1:
            raise ValueError("TTS top_p must be in (0, 1].")
    if "seed" in value:
        _integer(value["seed"], "TTS seed", minimum=0)
    if "extra" in value:
        extra = _mapping(value["extra"], "TTS extra")
        try:
            json.dumps(extra, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise TypeError("TTS extra must be JSON serializable.") from error
    return value


def _language_names(
    name: str,
    profile: Mapping[str, object],
    *,
    allow_none: bool,
) -> Mapping[str, str] | None:
    if "language_names" not in profile:
        raise ValueError(f"{name} profile requires language_names.")
    value = profile["language_names"]
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} language_names must be a mapping.")
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} language_names must be a mapping or None.")
    names: dict[str, str] = {}
    for code, language_name in value.items():
        key = _string(code, f"{name} language code")
        names[key] = _string(language_name, f"{name} language name")
    return names


def _language_name(name: str, names: Mapping[str, str], value: str) -> str:
    code = _string(value, f"{name} language code")
    try:
        return names[code]
    except KeyError as error:
        raise ValueError(f"{name} does not support language {code!r}.") from error


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    return cast(Mapping[str, object], value)


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list.")
    return value


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must not be empty.")
    return value


def _integer(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")
    result = float(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive.")
    return result


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _non_negative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value


__all__ = [
    "FactoryStep",
    "FakeTTS",
    "FakeTranslator",
    "GenerationConfig",
    "GenerationController",
    "StepAction",
    "TTSBackend",
    "TTSPartition",
    "TranslatorBackend",
    "TranslationPartition",
    "config_from_environment",
    "execute_translation_partition",
    "execute_tts_partition",
]
