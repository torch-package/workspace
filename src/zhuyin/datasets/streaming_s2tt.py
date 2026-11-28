"""Asynchronous materialized target store for streaming S2TT.

``StreamingS2TT`` owns the workspace/AnyDataset lifecycle only: it binds one
reopenable source dataset to an append-only target store, exposes fixed and
live readers, and starts a resumable producer in a background process.  The
producer itself is injected so force alignment and MT runtimes stay outside
the training reader and can live in a task-specific environment.

The source factory must return samples containing
``(Role.SOURCE, Modality.TEXT)`` with the full source request.  It may also
carry source audio or codec views for the provider; only the source text is
retained in the target store, so waveform/code payloads are not duplicated.
A provider created by ``provider_factory(device)`` returns the same source
sample plus a ``(Role.TARGET, Modality.TEXT)`` item whose text is the
serialized ``S2TT_STREAMING`` target record.  Provider factories must be
top-level, picklable callables because ``start()`` launches a separate
process.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from os import PathLike
from pathlib import Path
from typing import Protocol, TypedDict, Unpack, cast

from anydataset.dataset import MapStyleABC
from anydataset.filter import (
    DecisionSource,
    DecisionStatus,
    FilterDecision,
    FilterLabel,
    FilterPipeline,
    FilterRule,
)
from anydataset.permissions import WritePermissions
from anydataset.runtime import ProducerHandle, Runtime
from anydataset.store import (
    MaterializationStatus,
    MaterializedSampleBinding,
    MaterializedViewAccess,
    ViewMaterializationOptions,
)
from anydataset.types import (
    Lang,
    Modality,
    Role,
    Sample,
    Schema,
    TextItem,
    TextMeta,
    TextReq,
    TextView,
)

from zhuyin.env import asset_root

SourceFactory = Callable[[], MapStyleABC]


class ProduceOptions(TypedDict, total=False):
    """Execution options forwarded to the AnyDataset decision producer.

    Declared once so the public ``materialize_decisions`` / ``follow_decisions``
    kwargs keep their real types instead of collapsing to ``object``.
    """

    device: str | Iterable[str]
    batch_size: int
    num_workers: int
    prefetch_factor: int | None
    commit_samples: int
    max_shard_samples: int | None
    write_workers: int
    write_prefetch: int | None
    worker_timeout: float | None
    runtime: Runtime


ProviderFactory = Callable[[str], "StreamingS2TTProvider"]

_ALIGNMENT_ELIGIBILITY_RULE = "s2tt-streaming-alignment-eligibility"
_ALIGNMENT_ELIGIBILITY_VERSION = "1"

# The target store and its resumable staging area are durable dataset artifacts
# and therefore live below STATIC_HOME.  Keep newly-created catalog/segment
# metadata readable by the owning team instead of inheriting AnyDataset's
# private 0600 default.
_MATERIALIZATION_PERMISSIONS = WritePermissions(file=0o664, directory=0o775)


class StreamingS2TTProvider(Protocol):
    """Provider contract for one complete source-to-target materialization.

    A provider may additionally implement :meth:`StreamingS2TTBatchProvider.call_batch`;
    pass ``ViewMaterializationOptions(batch_size > 1)`` to make the materializer use
    that path.
    """

    output: TextView

    def __call__(self, sample: Sample) -> Sample: ...


class StreamingS2TTBatchProvider(StreamingS2TTProvider, Protocol):
    """Optional batch extension used by the asynchronous producer."""

    def call_batch(self, samples: Sequence[Sample]) -> Sequence[Sample]: ...


@dataclass(frozen=True)
class _AlignmentEligibilityFactory:
    eligible: bool

    def __call__(self) -> _AlignmentEligibilityPredicate:
        return _AlignmentEligibilityPredicate(self.eligible)


@dataclass(frozen=True)
class _AlignmentEligibilityPredicate:
    eligible: bool

    def __call__(self, sample: Sample) -> FilterDecision:
        item = sample[(Role.TARGET, Modality.TEXT)]
        if not isinstance(item, TextItem):
            raise TypeError("streaming S2TT target must be a TextItem.")
        raw = item.views[TextView.TEXT]
        if not isinstance(raw, str):
            raise TypeError("streaming S2TT target text must be a string.")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or type(payload.get("training_eligible")) is not bool:
            raise ValueError("streaming S2TT target lacks boolean training_eligible.")
        actual = cast(bool, payload["training_eligible"])
        return FilterDecision(
            "accept" if actual is self.eligible else "reject",
            {
                "artifact_type": str(payload.get("artifact_type", "")),
                "training_eligible": actual,
                "reason": str(
                    payload.get("rejection", {}).get("reason", "")
                    if isinstance(payload.get("rejection"), dict)
                    else ""
                ),
            },
        )


@dataclass(frozen=True)
class StreamingS2TT:
    """Logical async materialized resource for ``S2TT_STREAMING`` targets."""

    source_factory: SourceFactory = field(repr=False, compare=False)
    source_id: str
    split: str = "train"
    root: str | PathLike[str] | None = None
    provider_id: str = "s2tt-streaming-provider-v1"
    filters: FilterPipeline = field(default_factory=FilterPipeline, repr=False)
    # Override the static AnyDataset staging directory for isolated producers.
    # This is useful when two sequential materializers share the same logical
    # input/output identity but must not share in-flight fragments.
    staging_root: str | PathLike[str] | None = None
    # Materialized identity fields read-only consumers tolerate drifting. A live
    # input store grows between catalog seals, so readers of its committed
    # prefix ignore ``input_id``; the binding validates the supported keys.
    identity_ignore_keys: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not callable(self.source_factory):
            raise TypeError("streaming S2TT source_factory must be callable.")
        for name, value in (
            ("source_id", self.source_id),
            ("split", self.split),
            ("provider_id", self.provider_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"streaming S2TT {name} must be a non-empty string.")
            if value != value.strip():
                raise ValueError(f"streaming S2TT {name} must not have outer whitespace.")
        if not isinstance(self.filters, FilterPipeline):
            raise TypeError("streaming S2TT filters must be a FilterPipeline.")
        if not isinstance(self.identity_ignore_keys, frozenset):
            raise TypeError("streaming S2TT identity_ignore_keys must be a frozenset.")
        if self.staging_root is not None:
            staging = Path(self.staging_root).expanduser()
            if not staging.is_absolute():
                raise ValueError("streaming S2TT staging_root must be absolute.")

    @property
    def output_dir(self) -> Path:
        if self.root is not None:
            return Path(self.root).expanduser()
        return asset_root("s2tt/streaming") / self.source_id / self.split

    @property
    def input_id(self) -> str:
        return f"source:{self.source_id}:{self.split}"

    def load(self, *, allow_scan: bool = False) -> MapStyleABC:
        """Open the currently committed target prefix read-only.

        ``allow_scan=True`` lets a decision filter resolve (and durably
        publish) decisions for the committed prefix in one pass; use it for the
        one-time eligibility materialization, not on every reader open.
        """

        if not self.filters:
            return self._binding(MaterializedViewAccess.READ).open()
        return _StreamingS2TTSelectionFactory(self, self.filters)(allow_scan=allow_scan)

    def filter(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        metrics: bool = False,
    ) -> StreamingS2TT:
        """Append one durable selection stage over the target store."""

        return replace(self, filters=self.filters.append(rule, labels, metrics=metrics))

    def eligible(self) -> StreamingS2TT:
        """Select force-alignment records safe for training."""

        return self.filter(_alignment_eligibility_rule(True), labels="accept", metrics=True)

    def rejected(self) -> StreamingS2TT:
        """Select retained but unusable alignment records for audit."""

        return self.filter(_alignment_eligibility_rule(False), labels="accept", metrics=True)

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
        allow_scan: bool = False,
    ) -> MapStyleABC:
        """Open a reader that follows newly published target samples.

        ``allow_scan=True`` resolves (and durably publishes) missing decisions
        for the committed prefix before following growth; later refreshes only
        process newly committed segments.
        """

        if not self.filters:
            return self._binding(MaterializedViewAccess.READ).open_live(
                timeout=timeout,
                poll_interval=poll_interval,
            )
        return _StreamingS2TTSelectionFactory(self, self.filters).open_live(
            timeout=timeout,
            poll_interval=poll_interval,
            allow_scan=allow_scan,
        )

    def materialize_decisions(
        self,
        *,
        allow_scan: bool = False,
        max_windows: int | None = None,
        **produce_options: Unpack[ProduceOptions],
    ) -> tuple[DecisionStatus, ...]:
        """Publish this resource's filter decisions for the committed prefix.

        Each filter stage produces append-only decision windows until its
        published coverage reaches the currently committed sample count; reruns
        only fill newly committed segments. Durable publication is required
        before a reader can use ``eligible()``/``filter()`` selections.
        """

        if not self.filters:
            return ()
        return _StreamingS2TTSelectionFactory(self, self.filters).produce(
            allow_scan=allow_scan,
            max_windows=max_windows,
            **produce_options,
        )

    def follow_decisions(
        self,
        *,
        poll_interval: float = 30.0,
        allow_scan: bool = False,
        until_sealed: bool = True,
        max_passes: int | None = None,
        **produce_options: Unpack[ProduceOptions],
    ) -> tuple[DecisionStatus, ...]:
        """Continuously publish decisions as the target store grows.

        Use this as the long-lived maintenance producer; training readers only
        consume the published catalogs.
        """

        if not self.filters:
            return ()
        return _StreamingS2TTSelectionFactory(self, self.filters).follow(
            poll_interval=poll_interval,
            allow_scan=allow_scan,
            until_sealed=until_sealed,
            max_passes=max_passes,
            **produce_options,
        )

    def status(self) -> MaterializationStatus:
        """Return the committed target watermark without loading a provider."""

        return self._binding(MaterializedViewAccess.READ).status()

    def produce(
        self,
        provider_factory: ProviderFactory,
        *,
        device: str = "cpu",
        max_new_samples: int | None = None,
        options: ViewMaterializationOptions | None = None,
    ) -> MaterializationStatus:
        """Run one resumable producer call in the current process."""

        return self._binding(
            MaterializedViewAccess.WRITE,
            provider_factory=provider_factory,
        ).produce(options, device=device, max_new_samples=max_new_samples)

    def start(
        self,
        provider_factory: ProviderFactory,
        *,
        device: str = "cpu",
        max_new_samples: int | None = None,
        options: ViewMaterializationOptions | None = None,
    ) -> ProducerHandle[MaterializationStatus]:
        """Start one bounded producer call in an independent process."""

        return self._binding(
            MaterializedViewAccess.WRITE,
            provider_factory=provider_factory,
        ).start(options, device=device, max_new_samples=max_new_samples)

    def _binding(
        self,
        access: MaterializedViewAccess,
        *,
        provider_factory: ProviderFactory | None = None,
    ) -> MaterializedSampleBinding:
        return MaterializedSampleBinding(
            output_dir=self.output_dir,
            access=access,
            dataset_factory=self.source_factory,
            provider_factory=provider_factory,
            staging_dir=(
                Path(self.staging_root).expanduser()
                if self.staging_root is not None
                else (asset_root("s2tt/streaming/staging") / self.source_id / self.split)
            ),
            split=self.split,
            dataset_id=f"s2tt-streaming-v1:{self.source_id}",
            input_id=self.input_id,
            provider_id=self.provider_id,
            identity_ignore_keys=self.identity_ignore_keys,
            output=TextView.TEXT,
            keep_schema=_source_schema(),
            schema=_target_schema(),
            permissions=_MATERIALIZATION_PERMISSIONS,
        )


def _source_schema() -> Schema:
    return {
        (Role.SOURCE, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        )
    }


def _target_schema() -> Schema:
    return {
        **_source_schema(),
        (Role.TARGET, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        ),
    }


def _alignment_eligibility_rule(eligible: bool) -> FilterRule:
    if type(eligible) is not bool:
        raise TypeError("streaming S2TT eligibility must be a boolean.")
    label = "eligible" if eligible else "rejected"
    return FilterRule(
        f"{_ALIGNMENT_ELIGIBILITY_RULE}-{label}",
        _AlignmentEligibilityFactory(eligible),
        rule_id=_ALIGNMENT_ELIGIBILITY_RULE,
        version=_ALIGNMENT_ELIGIBILITY_VERSION,
        content_id=f"{_ALIGNMENT_ELIGIBILITY_RULE}:{label}:v1",
    )


@dataclass(frozen=True)
class _StreamingS2TTSelectionFactory:
    resource: StreamingS2TT
    filters: FilterPipeline

    def __call__(self, *, allow_scan: bool = False) -> MapStyleABC:
        opened = self.resource._binding(MaterializedViewAccess.READ).open()
        dataset: MapStyleABC | None = opened
        try:
            selected = self.filters.bind(
                _OpenedStreamingS2TTFactory(opened),
                input_id=f"target:{self.resource.input_id}",
                source=DecisionSource.segment_catalog(
                    f"s2tt-streaming-v1:{self.resource.source_id}:{self.resource.split}"
                ),
            ).open(allow_scan=allow_scan)
            dataset = None
            return selected
        finally:
            _close(dataset)

    def open_live(
        self,
        *,
        timeout: float | None,
        poll_interval: float,
        allow_scan: bool = False,
    ) -> MapStyleABC:
        opened = self.resource._binding(MaterializedViewAccess.READ).open_live(
            timeout=timeout,
            poll_interval=poll_interval,
        )
        dataset: MapStyleABC | None = opened
        try:
            selected = self.filters.bind(
                _OpenedStreamingS2TTFactory(opened),
                input_id=f"target:{self.resource.input_id}",
                source=DecisionSource.segment_catalog(
                    f"s2tt-streaming-v1:{self.resource.source_id}:{self.resource.split}"
                ),
            ).open_live(
                timeout=timeout,
                poll_interval=poll_interval,
                allow_scan=allow_scan,
            )
            dataset = None
            return selected
        finally:
            _close(dataset)

    def produce(
        self,
        *,
        allow_scan: bool = False,
        max_windows: int | None = None,
        **produce_options: Unpack[ProduceOptions],
    ) -> tuple[DecisionStatus, ...]:
        """Publish decisions for one filter stage's committed prefix.

        Each ``produce`` call owns and closes the dataset it opened, so the
        decision view is given a reopening factory rather than one shared
        instance; the closure stays in-process because production runs the rule
        over segment datasets it opens itself.
        """

        def reopen() -> MapStyleABC:
            return self.resource._binding(MaterializedViewAccess.READ).open()

        input_id = f"target:{self.resource.input_id}"
        source = DecisionSource.segment_catalog(
            f"s2tt-streaming-v1:{self.resource.source_id}:{self.resource.split}"
        )
        statuses: list[DecisionStatus] = []
        for stage in self.filters.stages:
            view = stage.rule.bind(
                dataset_factory=reopen,
                labels=stage.labels,
                input_id=input_id,
                metrics=stage.metrics,
                max_new_samples=100_000,
                source=source,
                # The target store is an append-only, dense materialization: it
                # exposes positional sample ids but never reorders or inserts,
                # so positional decision lineage is stable for this source.
                allow_positional_sample_ids=True,
            )
            previous = -1
            windows = 0
            status: DecisionStatus | None = None
            while True:
                status = view.produce(allow_scan=allow_scan, **produce_options)
                windows += 1
                if status.completed_samples >= status.total_samples:
                    break
                if status.completed_samples <= previous:
                    break
                previous = status.completed_samples
                if max_windows is not None and windows >= max_windows:
                    break
            if status is not None:
                statuses.append(status)
        return tuple(statuses)

    def follow(
        self,
        *,
        poll_interval: float = 30.0,
        allow_scan: bool = False,
        until_sealed: bool = True,
        max_passes: int | None = None,
        **produce_options: Unpack[ProduceOptions],
    ) -> tuple[DecisionStatus, ...]:
        """Publish decisions repeatedly as the target store grows.

        One warm decision view per stage is reused across passes so historical
        lineage is not revalidated on every poll; each pass only produces the
        newly committed segments.  Stops when the store is sealed (and caught
        up) or after ``max_passes``.
        """

        import time

        if poll_interval <= 0:
            raise ValueError("decision follow poll_interval must be positive.")
        if max_passes is not None and max_passes <= 0:
            raise ValueError("decision follow max_passes must be positive.")

        def reopen() -> MapStyleABC:
            return self.resource._binding(MaterializedViewAccess.READ).open()

        input_id = f"target:{self.resource.input_id}"
        source = DecisionSource.segment_catalog(
            f"s2tt-streaming-v1:{self.resource.source_id}:{self.resource.split}"
        )
        views = [
            stage.rule.bind(
                dataset_factory=reopen,
                labels=stage.labels,
                input_id=input_id,
                metrics=stage.metrics,
                max_new_samples=100_000,
                source=source,
                # Append-only dense target store: positional lineage is stable.
                allow_positional_sample_ids=True,
            )
            for stage in self.filters.stages
        ]

        latest: tuple[DecisionStatus, ...] = ()
        passes = 0
        while True:
            for view in views:
                previous = -1
                while True:
                    status = view.produce(allow_scan=allow_scan, **produce_options)
                    if status.completed_samples >= status.total_samples:
                        break
                    if status.completed_samples <= previous:
                        break
                    previous = status.completed_samples
            latest = tuple(view.status(allow_scan=allow_scan) for view in views)
            passes += 1
            sealed = self.resource.status().sealed
            caught_up = all(status.completed_samples >= status.total_samples for status in latest)
            if until_sealed and sealed and caught_up:
                break
            if max_passes is not None and passes >= max_passes:
                break
            if not until_sealed and caught_up:
                break
            time.sleep(poll_interval)
        return latest


@dataclass(frozen=True)
class _OpenedStreamingS2TTFactory:
    dataset: MapStyleABC

    def __call__(self) -> MapStyleABC:
        return self.dataset


def _close(dataset: MapStyleABC | None) -> None:
    if dataset is not None:
        close = getattr(dataset, "close", None)
        if callable(close):
            close()


def target_item(text: str, language: Lang | str = Lang.UND) -> TextItem:
    """Build the target JSON/text item returned by a provider."""

    lang = language if isinstance(language, Lang) else Lang(language)
    if not isinstance(text, str) or not text:
        raise ValueError("streaming S2TT target text must be non-empty.")
    return TextItem(
        views={TextView.TEXT: text},
        meta={TextMeta.LANG: lang},
    )


__all__ = [
    "ProduceOptions",
    "ProviderFactory",
    "StreamingS2TT",
    "StreamingS2TTBatchProvider",
    "StreamingS2TTProvider",
    "SourceFactory",
    "target_item",
]
