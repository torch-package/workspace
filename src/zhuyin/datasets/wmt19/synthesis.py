"""Derive paired MOSS speech and audio-token views from native WMT19.

``MossSynthesis`` is an immutable logical resource owned by one :class:`WMT19`
source.  Source and speech filters are live selections only: paired waveform
synthesis and later tokenization always cover their complete current universe,
while the returned dataset applies the ordered intersection at its boundary.

The canonical path mirrors the logical transform chain.  ``moss_tts`` is a
resource-family container, with concrete view roots at
``datasets/wmt19/moss_tts/waveform`` and
``datasets/wmt19/moss_tts/<tokenizer>``; each split is a canonical leaf below
that root.  Separate leaves are required because an AnyDataset canonical store
 cannot also safely contain another canonical store. Consumers open only the
 fixed snapshot prefix. A separate ``produce`` call loads MOSS and appends
 immutable snapshot segments below the same root.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

from anydataset.filter import FilterRule
from anydataset.types import AudioView

from zhuyin.datasets._audio_tokenizers import audio_tokenizer
from zhuyin.datasets._filtering import FilterBinding, FilteredFactory, bind_filter
from zhuyin.datasets._tokenization import (
    TokenizationBinding,
    TokenizedView,
)
from zhuyin.datasets._tokenization import (
    staging_dir as materialization_staging_dir,
)
from zhuyin.env import datasets_home, dynamic_home

from ._moss import MossProviderFactory, text_schema, token_schema, waveform_schema

if TYPE_CHECKING:
    from anydataset.dataset import MapStyleABC
    from anydataset.filter import FilterLabel
    from anydataset.store import MaterializationStatus, SampleMaterializer

    from .wmt19 import WMT19, _DatasetFactory


_PROVIDER = "moss"
_RESOURCE_PATH = Path("wmt19") / "moss_tts"
_WAVEFORM_VIEW = "waveform"
_WAVEFORM_RECIPE_CONTRACT = {
    "name": "wmt19-paired-moss-waveform",
    "revision": 1,
    "roles": ("source", "target"),
    "target_reference": "generated-source-waveform",
    "output": AudioView.WAVEFORM.value,
    "retained": "paired-text-v1",
}

DatasetFactory = Callable[[], Any]


@dataclass(frozen=True)
class MossSynthesis:
    """Deferred paired MOSS waveform universe derived from one WMT19 source."""

    source: WMT19
    provider: str = _PROVIDER
    root: str | PathLike[str] | None = None
    reference_seconds: float | None = None
    filters: tuple[FilterBinding, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if self.provider != _PROVIDER:
            raise ValueError(
                f"Unsupported WMT19 synthesis provider {self.provider!r}; "
                f"available providers: {_PROVIDER}."
            )
        if isinstance(self.root, str) and not self.root:
            raise ValueError("WMT19 synthesis root must not be empty.")
        if self.reference_seconds is not None and (
            isinstance(self.reference_seconds, bool)
            or not isinstance(self.reference_seconds, (int, float))
            or self.reference_seconds <= 0
        ):
            raise ValueError("WMT19 synthesis reference_seconds must be positive or None.")
        if any(not isinstance(binding, FilterBinding) for binding in self.filters):
            raise TypeError("WMT19 synthesis filters must contain FilterBinding values.")

    def load(self) -> MapStyleABC:
        """Open the fixed published waveform prefix visible for this epoch."""

        selected = self._selection_factory()
        return self._complete_factory()() if selected is None else selected()

    def status(self) -> MaterializationStatus:
        """Inspect waveform canonical/staging coverage without loading MOSS."""

        provider = self._provider_factory()
        return self._materializer(provider).status(
            dataset_factory=self.source._dataset_factory(),
        )

    def produce(
        self,
        *,
        device: str = "cpu",
        snapshot_samples: int | None = None,
        max_shard_samples: int = 100_000,
        batch_size: int = 1,
        commit_samples: int | None = None,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        write_workers: int = 1,
        write_prefetch: int | None = None,
    ) -> MaterializationStatus:
        """Run the explicit MOSS producer and publish immutable waveform deltas."""

        provider = self._provider_factory()
        return self._materializer(
            provider,
            max_shard_samples=max_shard_samples,
            batch_size=batch_size,
            commit_samples=commit_samples,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
        ).produce(
            dataset_factory=self.source._dataset_factory(),
            provider_factory=provider,
            device=device,
            snapshot_samples=snapshot_samples,
        )

    def filter(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
    ) -> MossSynthesis:
        """Append one asynchronous full-waveform-universe filter selection."""

        return replace(self, filters=self.filters + (bind_filter(rule, labels),))

    def tokenize(
        self,
        tokenizer: str = "longcat",
        *,
        root: str | PathLike[str] | None = None,
    ) -> TokenizedView[MossSynthesis]:
        """Derive one aligned token view for both source and target waveforms."""

        canonical = None if root is None else Path(root).expanduser()
        return TokenizedView(self, tokenizer, canonical)

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> TokenizationBinding:
        descriptor = audio_tokenizer(tokenizer)
        if not isinstance(descriptor.output, AudioView):
            raise TypeError("WMT19 audio tokenizer output must be an AudioView.")
        output_dir = self._token_output_dir(descriptor.preset, root=root)
        staging_base = _split_path(
            dynamic_home() / "anydataset" / "materialize" / _RESOURCE_PATH / descriptor.preset,
            self.source.split,
        )
        custom_output = root is not None or self.root is not None
        return TokenizationBinding(
            output_dir=output_dir,
            staging_dir=materialization_staging_dir(
                staging_base,
                custom_root=output_dir if custom_output else None,
            ),
            split=self.source.split,
            dataset_id=self.source.split,
            dataset_factory=self._complete_factory(),
            selection_factory=self._selection_factory(),
            input_id=_waveform_input_id(
                self.source._dataset_factory(),
                self._provider_factory(),
            ),
            provider_factory=descriptor,
            provider_id=descriptor.provider_id,
            output=descriptor.output,
            keep_schema=text_schema(),
            schema=token_schema(descriptor.output),
        )

    def _complete_factory(self) -> _SynthesisFactory:
        return self._factory(with_source_selection=False)

    def _selection_factory(self) -> DatasetFactory | None:
        has_source_selection = bool(self.source.filters)
        if not has_source_selection and not self.filters:
            return None
        base = self._factory(with_source_selection=has_source_selection)
        if not self.filters:
            return base
        return FilteredFactory(base, self.filters)

    def _factory(self, *, with_source_selection: bool) -> _SynthesisFactory:
        provider = self._provider_factory()
        dataset_factory = self.source._dataset_factory()
        return _SynthesisFactory(
            dataset_factory=dataset_factory,
            selection_factory=(self.source._selection_factory() if with_source_selection else None),
            output_dir=self._output_dir(),
            staging_dir=self._staging_dir(),
            split=self.source.split,
            dataset_id=self.source.split,
            input_id=_wmt19_input_id(dataset_factory),
            provider_factory=provider,
        )

    def _provider_factory(self) -> MossProviderFactory:
        return MossProviderFactory(reference_seconds=self.reference_seconds)

    def _materializer(
        self,
        provider: MossProviderFactory,
        **options: Any,
    ) -> SampleMaterializer:
        from anydataset.store import SampleMaterializer

        return SampleMaterializer(
            self._output_dir(),
            staging_dir=self._staging_dir(),
            split=self.source.split,
            dataset_id=self.source.split,
            keep_schema=text_schema(),
            input_id=_wmt19_input_id(self.source._dataset_factory()),
            provider_id=provider.provider_id,
            output=AudioView.WAVEFORM,
            schema=waveform_schema(),
            **options,
        )

    def _output_dir(self) -> Path:
        return _split_path(
            self._resource_root() / _WAVEFORM_VIEW,
            self.source.split,
        )

    def _staging_dir(self) -> Path:
        base = _split_path(
            dynamic_home() / "anydataset" / "materialize" / _RESOURCE_PATH / _WAVEFORM_VIEW,
            self.source.split,
        )
        custom_root = None if self.root is None else self._output_dir()
        return materialization_staging_dir(base, custom_root=custom_root)

    def _token_output_dir(
        self,
        tokenizer: str,
        *,
        root: str | Path | None,
    ) -> Path:
        if root is not None:
            return Path(root).expanduser()
        return _split_path(
            self._resource_root() / tokenizer,
            self.source.split,
        )

    def _resource_root(self) -> Path:
        if self.root is not None:
            return Path(self.root).expanduser()
        return datasets_home() / _RESOURCE_PATH


@dataclass(frozen=True)
class _SynthesisFactory:
    """Open one complete synthesis universe, optionally replaying source selection."""

    dataset_factory: DatasetFactory
    selection_factory: DatasetFactory | None
    output_dir: Path
    staging_dir: Path
    split: str
    dataset_id: str
    input_id: str
    provider_factory: MossProviderFactory

    def __call__(self) -> MapStyleABC:
        from anydataset.store import SampleMaterializer

        return SampleMaterializer(
            self.output_dir,
            staging_dir=self.staging_dir,
            split=self.split,
            dataset_id=self.dataset_id,
            keep_schema=text_schema(),
            input_id=self.input_id,
            provider_id=self.provider_factory.provider_id,
            output=AudioView.WAVEFORM,
            schema=waveform_schema(),
        ).open(
            dataset_factory=self.dataset_factory,
            selection_factory=self.selection_factory,
        )


def _wmt19_input_id(factory: _DatasetFactory) -> str:
    return f"wmt19-source-v1:{factory.spec_id}"


def _waveform_input_id(
    factory: _DatasetFactory,
    provider: MossProviderFactory,
) -> str:
    payload = {
        "source_spec": factory.spec_id,
        "provider": provider.provider_id,
        "recipe": _WAVEFORM_RECIPE_CONTRACT,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"wmt19-moss-waveform-v1:{hashlib.sha256(encoded).hexdigest()}"


def _split_path(root: Path, split: str) -> Path:
    return root / split


__all__ = ["MossSynthesis"]
