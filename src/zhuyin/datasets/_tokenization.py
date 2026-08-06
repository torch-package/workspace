"""Compose dataset resources with online-materializing audio tokenization.

This private module defines the workspace boundary between dataset-specific
resources and :class:`anydataset.store.ViewMaterializer`. A source exposes one
``_tokenization_binding()`` hook that returns the complete immutable contract
for one tokenizer. ``TokenizedView`` owns only the logical source and tokenizer
name; it does not import AnyTrain or construct a model until the materializer
selects the online path.

Dataset and provider factories stored in a binding must be frozen, top-level,
picklable callables. This is required by multi-device finalization. A dataset
returned by ``load()`` owns physical resources: callers must use it as a context
manager or call ``close()``. In the online case that lifecycle also owns the
asynchronous staging writer and materializer lock.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

from anydataset.filter import FilterRule

from zhuyin.datasets._filtering import (
    FilterBinding,
    FilteredFactory,
    OpenedDatasetFactory,
    bind_filter,
)

if TYPE_CHECKING:
    from anydataset.dataset import MapStyleABC
    from anydataset.filter import FilterLabel
    from anydataset.store import MaterializationStatus, ViewMaterializer
    from anydataset.types import AudioView, Schema, View


DatasetFactory = Callable[[], Any]
InputIdFactory = Callable[[Any], str]
ProviderFactory = Callable[[str], Any]

_AUDIO_TOKENIZER_ADAPTER_ID = "anytrain-audio-tokenizer-v1+anydataset-audio-tokenizer-provider-v1"
_AUDIO_CODE_SCHEMAS = frozenset(
    {
        "frame",
        "semantic_acoustic",
        "semantic_global",
    }
)
_ACOUSTIC_LAYOUTS = frozenset({"frame_aligned", "fixed_length"})


@dataclass(frozen=True)
class AudioTokenizerSpec:
    """Primitive pinned form of AnyTrain's static audio token contract.

    Keeping this descriptor in workspace primitives lets ready canonical reads
    and status inspection construct bindings without importing AnyTrain. The
    factory compares every field with ``anytrain.codec.audio_spec()`` before it
    loads a tokenizer backend.
    """

    view: str
    schema: str
    sample_rate: int | None
    frame_rate: float
    frame_codebook_sizes: tuple[int, ...] = ()
    semantic_codebook_sizes: tuple[int, ...] = ()
    acoustic_codebook_sizes: tuple[int, ...] = ()
    global_codebook_sizes: tuple[int, ...] = ()
    acoustic_layout: str | None = None
    acoustic_unit_length: int | None = None
    global_unit_length: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.view, str) or not self.view:
            raise ValueError("Audio tokenizer spec view must be a non-empty string.")
        if self.schema not in _AUDIO_CODE_SCHEMAS:
            valid = ", ".join(sorted(_AUDIO_CODE_SCHEMAS))
            raise ValueError(f"Audio tokenizer spec schema must be one of: {valid}.")
        if self.sample_rate is not None:
            _positive_int("sample_rate", self.sample_rate)
        if (
            not isinstance(self.frame_rate, (int, float))
            or isinstance(self.frame_rate, bool)
            or self.frame_rate <= 0
        ):
            raise ValueError("Audio tokenizer spec frame_rate must be positive.")
        for name, sizes in (
            ("frame_codebook_sizes", self.frame_codebook_sizes),
            ("semantic_codebook_sizes", self.semantic_codebook_sizes),
            ("acoustic_codebook_sizes", self.acoustic_codebook_sizes),
            ("global_codebook_sizes", self.global_codebook_sizes),
        ):
            if not isinstance(sizes, tuple):
                raise TypeError(f"Audio tokenizer spec {name} must be a tuple.")
            for size in sizes:
                _positive_int(name, size)
        if self.acoustic_layout is not None and self.acoustic_layout not in _ACOUSTIC_LAYOUTS:
            valid = ", ".join(sorted(_ACOUSTIC_LAYOUTS))
            raise ValueError(f"Audio tokenizer spec acoustic_layout must be one of: {valid}.")
        if self.acoustic_unit_length is not None:
            _positive_int("acoustic_unit_length", self.acoustic_unit_length)
        if self.global_unit_length is not None:
            _positive_int("global_unit_length", self.global_unit_length)

    def payload(self) -> dict[str, object]:
        """Return stable JSON-compatible metadata used by provider identity."""

        return {
            "view": self.view,
            "schema": self.schema,
            "sample_rate": self.sample_rate,
            "frame_rate": self.frame_rate,
            "frame_codebook_sizes": self.frame_codebook_sizes,
            "semantic_codebook_sizes": self.semantic_codebook_sizes,
            "acoustic_codebook_sizes": self.acoustic_codebook_sizes,
            "global_codebook_sizes": self.global_codebook_sizes,
            "acoustic_layout": self.acoustic_layout,
            "acoustic_unit_length": self.acoustic_unit_length,
            "global_unit_length": self.global_unit_length,
        }


@dataclass(frozen=True)
class PinnedAudioTokenizerFactory:
    """Lazy AnyTrain tokenizer descriptor and AnyDataset provider factory.

    The derived ``provider_id`` is global across datasets. It identifies only
    the pinned AnyTrain tokenizer contract and the shared AnyDataset adapter;
    source/filter identity belongs in ``input_id`` and the retained dataset
    shape belongs in the materializer's output contract.
    """

    preset: str
    artifact: str | None
    revision: str | None
    spec: AudioTokenizerSpec
    output: AudioView

    def __post_init__(self) -> None:
        _non_empty_string("preset", self.preset)
        if self.artifact is not None:
            _non_empty_string("artifact", self.artifact)
        if self.revision is not None:
            _non_empty_string("revision", self.revision)
        if self.spec.view != self.output.value:
            raise ValueError(
                f"Pinned audio tokenizer spec view {self.spec.view!r} does not "
                f"match output {self.output.value!r}."
            )

    @property
    def provider_id(self) -> str:
        """Return global tokenizer+adapter provenance without importing AnyTrain."""

        payload = {
            "adapter": _AUDIO_TOKENIZER_ADAPTER_ID,
            "identity": {
                "preset": self.preset,
                "artifact": self.artifact,
                "revision": self.revision,
            },
            "spec": self.spec.payload(),
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"audio-tokenizer-v1:{hashlib.sha256(encoded).hexdigest()}"

    def __call__(self, device: str) -> Any:
        """Validate the pinned registry contract, then load its provider."""

        try:
            from anytrain.codec import (
                audio_backend_identity,
                audio_spec,
                load_audio_tokenizer,
            )
        except ImportError as exc:
            raise ImportError(
                f"Online {self.preset!r} tokenization requires AnyTrain's audio tokenizer runtime."
            ) from exc

        from anydataset.provider import AudioTokenizerProvider
        from anydataset.types import AudioView

        identity = audio_backend_identity(self.preset)
        observed_identity = (
            identity.preset,
            identity.artifact,
            identity.revision,
        )
        expected_identity = (self.preset, self.artifact, self.revision)
        if observed_identity != expected_identity:
            raise RuntimeError(
                f"Registered {self.preset!r} audio tokenizer identity does not "
                f"match the pinned contract: expected {expected_identity!r}, "
                f"got {observed_identity!r}."
            )

        observed_spec = _audio_tokenizer_spec(audio_spec(self.preset))
        if observed_spec != self.spec:
            raise RuntimeError(
                f"Registered {self.preset!r} audio tokenizer spec does not match "
                f"the pinned contract: expected {self.spec!r}, got {observed_spec!r}."
            )
        if not isinstance(self.output, AudioView):
            raise TypeError("Pinned audio tokenizer output must be an AudioView.")
        tokenizer = load_audio_tokenizer(self.preset, device=device)
        return AudioTokenizerProvider(tokenizer, self.output)


@dataclass(frozen=True)
class TokenizationBinding:
    """Complete pure configuration for one source/tokenizer materialization.

    ``dataset_id`` is the stable logical store identity, while ``provider_id``
    and the output contract are global provenance. Execution settings such as
    device, batch size and writer concurrency deliberately stay on
    ``TokenizedView.load()`` or ``TokenizedView.finalize()`` and do not alter the
    binding identity.
    """

    output_dir: str | Path
    staging_dir: str | Path
    split: str
    dataset_id: str
    dataset_factory: DatasetFactory
    provider_factory: ProviderFactory
    provider_id: str
    output: View
    keep_schema: Schema | None
    schema: Schema
    input_id: str | None = None
    input_id_factory: InputIdFactory | None = None
    selection_factory: DatasetFactory | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.split, str) or not self.split:
            raise ValueError("Tokenization binding split must be a non-empty string.")
        if not isinstance(self.dataset_id, str) or not self.dataset_id:
            raise ValueError("Tokenization binding dataset_id must be a non-empty string.")
        if not callable(self.dataset_factory):
            raise TypeError("Tokenization binding dataset_factory must be callable.")
        if self.input_id is not None and self.input_id_factory is not None:
            raise ValueError(
                "Tokenization binding input_id and input_id_factory are mutually exclusive."
            )
        if self.input_id is None and self.input_id_factory is None:
            raise ValueError("Tokenization binding requires input_id or input_id_factory.")
        if self.input_id is not None and (not isinstance(self.input_id, str) or not self.input_id):
            raise ValueError("Tokenization binding input_id must be a non-empty string.")
        if self.input_id_factory is not None and not callable(self.input_id_factory):
            raise TypeError("Tokenization binding input_id_factory must be callable or None.")
        if not callable(self.provider_factory):
            raise TypeError("Tokenization binding provider_factory must be callable.")
        if self.selection_factory is not None and not callable(self.selection_factory):
            raise TypeError("Tokenization binding selection_factory must be callable or None.")
        if not isinstance(self.provider_id, str) or not self.provider_id:
            raise ValueError("Tokenization binding provider_id must be a non-empty string.")


class TokenizationSource(Protocol):
    """Dataset resource that can fully bind one named audio tokenizer."""

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> TokenizationBinding:
        """Return the complete lazy materialization contract for ``tokenizer``."""
        ...


SourceT = TypeVar("SourceT", bound=TokenizationSource)


@dataclass(frozen=True)
class TokenizedView(Generic[SourceT]):
    """Deferred tokenized view derived from one immutable dataset resource.

    The view itself owns no open dataset, model or writer. Each operation lazily
    asks the source for a binding. Upstream and token-stage filters remain
    selections only: they do not change the token transform identity or physical
    materialization slot.
    """

    source: SourceT
    tokenizer: str
    root: str | Path | None = None
    filters: tuple[FilterBinding, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.tokenizer, str) or not self.tokenizer:
            raise ValueError("Tokenizer name must be a non-empty string.")
        if any(not isinstance(binding, FilterBinding) for binding in self.filters):
            raise TypeError("Tokenized view filters must contain FilterBinding values.")

    def load(self, *, device: str = "cpu") -> MapStyleABC:
        """Open the complete canonical store or tokenize the source online.

        The returned dataset must be used as a context manager or explicitly
        closed. Online datasets support only single-process access and
        ``DataLoader(num_workers=0)`` while they own an asynchronous writer.
        """

        binding = self._binding()
        dataset = self._materializer(binding).open(
            dataset_factory=binding.dataset_factory,
            provider_factory=binding.provider_factory,
            selection_factory=binding.selection_factory,
            device=device,
        )
        if not self.filters:
            return dataset
        try:
            return FilteredFactory(
                OpenedDatasetFactory(dataset),
                self.filters,
            )()
        except BaseException:
            close = getattr(dataset, "close", None)
            if callable(close):
                close()
            raise

    def filter(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
    ) -> TokenizedView[SourceT]:
        """Append one full-token-universe filter at the returned boundary."""

        return replace(self, filters=self.filters + (bind_filter(rule, labels),))

    def status(self) -> MaterializationStatus:
        """Inspect canonical or staging coverage without loading the tokenizer."""

        binding = self._binding()
        return self._materializer(binding).status(
            dataset_factory=binding.dataset_factory,
            provider_factory=binding.provider_factory,
        )

    def finalize(
        self,
        *,
        devices: str = "auto",
        max_shard_samples: int = 100_000,
        batch_size: int = 1,
        commit_samples: int | None = None,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        write_workers: int = 1,
        write_prefetch: int | None = None,
    ) -> Path:
        """Fill missing indexes and atomically publish the canonical store."""

        binding = self._binding()
        result = self._materializer(
            binding,
            max_shard_samples=max_shard_samples,
            batch_size=batch_size,
            commit_samples=commit_samples,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
        ).write(
            dataset_factory=binding.dataset_factory,
            provider_factory=binding.provider_factory,
            devices=devices,
        )
        if isinstance(result, Path):
            return result
        raise RuntimeError(
            f"{self.tokenizer!r} tokenization stopped before publishing the "
            f"canonical store: {result.completed}/{result.expected} samples complete."
        )

    def _binding(self) -> TokenizationBinding:
        return self.source._tokenization_binding(self.tokenizer, root=self.root)

    @staticmethod
    def _materializer(
        binding: TokenizationBinding,
        **options: Any,
    ) -> ViewMaterializer:
        from anydataset.store import ViewMaterializer

        return ViewMaterializer(
            binding.output_dir,
            staging_dir=binding.staging_dir,
            split=binding.split,
            dataset_id=binding.dataset_id,
            keep_schema=binding.keep_schema,
            input_id=binding.input_id,
            input_id_factory=binding.input_id_factory,
            provider_id=binding.provider_id,
            output=binding.output,
            schema=binding.schema,
            **options,
        )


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


def _audio_tokenizer_spec(spec: Any) -> AudioTokenizerSpec:
    acoustic_layout = spec.acoustic_layout
    return AudioTokenizerSpec(
        view=spec.view,
        schema=spec.schema.value,
        sample_rate=spec.sample_rate,
        frame_rate=spec.frame_rate,
        frame_codebook_sizes=spec.frame_codebook_sizes,
        semantic_codebook_sizes=spec.semantic_codebook_sizes,
        acoustic_codebook_sizes=spec.acoustic_codebook_sizes,
        global_codebook_sizes=spec.global_codebook_sizes,
        acoustic_layout=None if acoustic_layout is None else acoustic_layout.value,
        acoustic_unit_length=spec.acoustic_unit_length,
        global_unit_length=spec.global_unit_length,
    )


def _positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"Audio tokenizer spec {name} must contain positive integers.")


def _non_empty_string(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Pinned audio tokenizer {name} must be a non-empty string.")


__all__ = [
    "AudioTokenizerSpec",
    "PinnedAudioTokenizerFactory",
    "TokenizationBinding",
    "TokenizationSource",
    "TokenizedView",
    "staging_dir",
]
