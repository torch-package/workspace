"""Compose logical dataset resources with shared audio-token materialization.

``TokenizedView`` keeps only the source, tokenizer name, optional canonical
root, and read-time filter pipeline. Dataset/provider factories and the store
contract come from ``MaterializedViewBinding``; only ``produce()`` may invoke
the pinned provider factory and load AnyTrain. Filtered reads bind the binding's
concrete input identity and the resource-owned decision identity, and reads go
through the store mirror when ``ZHUYIN_STORE_MIRROR_HOME`` names one.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Generic, Literal, Protocol, TypeVar, runtime_checkable

from anydataset.dataset.cost import CostSource
from anydataset.filter import FilterPipeline, FilterRule
from anydataset.runtime import resolve_devices
from anydataset.store import MaterializedViewAccess, ViewMaterializationOptions

from zhuyin._model_factories import audio_tokenizer_factory
from zhuyin.datasets._localize import mirrored_store_root

if TYPE_CHECKING:
    from anydataset.dataset import MapStyleABC
    from anydataset.filter import DecisionSource, DecisionView, FilterLabel
    from anydataset.store import MaterializationStatus, MaterializedViewBinding


PayloadIntegrityLevel = Literal["fast", "normal", "full"]


class TokenizationSource(Protocol):
    """Dataset resource that can bind one named shared audio tokenizer."""

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> MaterializedViewBinding:
        """Return the complete lazy materialization contract for ``tokenizer``."""
        ...


@runtime_checkable
class DecisionSourceProvider(Protocol):
    """Resource that owns the decision identity of its filtered reads."""

    def decision_source(self) -> DecisionSource:
        """Return the identity shared by decision production and readers."""
        ...


SourceT = TypeVar("SourceT", bound=TokenizationSource)


@dataclass(frozen=True)
class TokenizedView(Generic[SourceT]):  # noqa: UP046
    """Deferred tokenized view derived from one immutable dataset resource."""

    source: SourceT
    tokenizer: str
    root: str | Path | None = None
    filters: FilterPipeline = field(default_factory=FilterPipeline, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.tokenizer, str) or not self.tokenizer:
            raise ValueError("Tokenizer name must be a non-empty string.")
        if not isinstance(self.filters, FilterPipeline):
            raise TypeError("Tokenized view filters must be a FilterPipeline.")

    def open(self) -> MapStyleABC:
        """Open the fixed committed token prefix visible for this epoch."""

        binding = self._mirrored(self._binding())
        if not self.filters:
            return binding.open()
        return self.filters.bind(
            dataset_factory=binding.open,
            input_id=binding.input_id,
            source=self._decision_source(),
        ).open()

    def load(self) -> MapStyleABC:
        """Compatibility alias for :meth:`open`."""

        return self.open()

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> MapStyleABC:
        """Open a reader that follows newly committed token segments."""

        binding = self._mirrored(self._binding())

        def open_binding() -> MapStyleABC:
            return binding.open_live(
                timeout=timeout,
                poll_interval=poll_interval,
            )

        if not self.filters:
            return open_binding()
        return self.filters.bind(
            dataset_factory=open_binding,
            input_id=binding.input_id,
            source=self._decision_source(),
        ).open_live(
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def filter(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
    ) -> TokenizedView[SourceT]:
        """Append one committed decision stage at the tokenized boundary."""

        return replace(self, filters=self.filters.append(rule, labels))

    def status(self) -> MaterializationStatus:
        """Inspect committed token coverage without loading the provider."""

        return self._binding().status()

    @property
    def output_dir(self) -> Path:
        """Return the materialization root of this tokenized view."""

        return Path(self._binding().output_dir)

    def filter_decisions(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        metrics: bool = False,
        max_new_samples: int = 100_000,
    ) -> DecisionView:
        """Bind one decision catalog to this view's fixed tokenized input."""

        binding = self._mirrored(self._binding())
        if binding.input_id is None:
            raise RuntimeError("filter decisions require a concrete tokenized input ID.")
        return rule.bind(
            dataset_factory=binding.open,
            labels=labels,
            metrics=metrics,
            max_new_samples=max_new_samples,
            input_id=binding.input_id,
            source=self._decision_source(),
        )

    @property
    def input_id(self) -> str:
        """Return the stable logical source identity used by materialization."""

        value = self._binding().input_id
        if not isinstance(value, str) or not value:
            raise RuntimeError("Tokenized view binding requires a concrete input identity.")
        return value

    def produce(
        self,
        *,
        device: str | Sequence[str] = "auto",
        max_new_samples: int | None = None,
        max_shard_samples: int = 100_000,
        batch_size: int = 1,
        commit_samples: int | None = None,
        costs: CostSource | None = None,
        max_batch_memory: int | None = None,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        write_workers: int = 1,
        write_prefetch: int | None = None,
        payload_integrity_level: PayloadIntegrityLevel = "full",
    ) -> MaterializationStatus:
        """Run one explicit bounded tokenizer step on one or more devices."""

        options = ViewMaterializationOptions(
            max_shard_samples=max_shard_samples,
            batch_size=batch_size,
            costs=costs,
            max_batch_memory=max_batch_memory,
            fragment_samples=commit_samples,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
            payload_integrity_level=payload_integrity_level,
        )
        devices = resolve_devices(device)
        binding = replace(
            self._binding(),
            access=MaterializedViewAccess.WRITE,
            provider_factory=audio_tokenizer_factory(self.tokenizer),
        )
        return binding.produce(
            options,
            device=devices,
            max_new_samples=max_new_samples,
        )

    def _binding(self) -> MaterializedViewBinding:
        """Return the read-only binding used by load and status operations."""

        return self.source._tokenization_binding(self.tokenizer, root=self.root)

    def _mirrored(self, binding: MaterializedViewBinding) -> MaterializedViewBinding:
        """Redirect the binding to its local mirror when mirroring is configured."""

        output_dir = Path(binding.output_dir)
        mirror = mirrored_store_root(output_dir)
        if mirror == output_dir:
            return binding
        return replace(binding, output_dir=mirror)

    def _decision_source(self) -> DecisionSource | None:
        """Return the decision identity for filtered reads, when the resource owns one."""

        if isinstance(self.source, DecisionSourceProvider):
            return self.source.decision_source()
        return None


def staging_dir(
    base: str | Path,
    *,
    custom_root: str | Path | None = None,
) -> Path:
    """Return the default staging slot or a path-isolated custom-root slot."""

    resolved = Path(base).expanduser()
    if custom_root is None:
        return resolved
    identity = hashlib.sha256(
        str(Path(custom_root).expanduser().resolve()).encode("utf-8")
    ).hexdigest()[:16]
    return resolved / f"root-{identity}"


__all__ = [
    "CostSource",
    "DecisionSourceProvider",
    "PayloadIntegrityLevel",
    "TokenizationSource",
    "TokenizedView",
    "staging_dir",
]
