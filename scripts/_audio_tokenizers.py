"""Bridge script workflows to workspace-private audio-tokenizer descriptors.

Dataset users select tokenizers through ``source.tokenize(name)``. Producer and
maintenance workflows additionally need the pinned provider descriptor or
implementation factory; those details deliberately remain outside the public
``zhuyin`` API and are centralized here for scripts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

from anydataset.provider import PinnedAudioTokenizerFactory
from anydataset.provider_service import (
    ProviderServer,
    RemoteProviderFactory,
)
from anydataset.runtime import Runtime, resolve_devices
from anydataset.store import (
    MaterializationStatus,
    MaterializedSampleBinding,
    MaterializedViewAccess,
    MaterializedViewBinding,
    ViewMaterializationOptions,
)

from zhuyin._audio_tokenizer_bindings import (
    audio_tokenizer_binding as _audio_tokenizer_binding,
)
from zhuyin._audio_tokenizer_bindings import (
    audio_tokenizer_names as _audio_tokenizer_names,
)
from zhuyin._model_factories import audio_bpe as _audio_bpe
from zhuyin._model_factories import (
    audio_tokenizer_factory as _audio_tokenizer_factory,
)
from zhuyin._model_factories import bicodec_detokenizer as bicodec_detokenizer

type ProviderFactory = Callable[[str], Any]
type Device = str | Sequence[str]

_PROVIDER_STARTUP_TIMEOUT = 300.0


class TokenizerView(Protocol):
    """Internal binding capability required by producer workflows."""

    def _binding(self) -> MaterializedViewBinding: ...


@dataclass(frozen=True)
class AudioTokenizerService:
    """Caller-owned long-lived provider service shared by materializers."""

    devices: tuple[str, ...]
    provider_factory: RemoteProviderFactory
    runtime: Runtime


def audio_tokenizer_binding(name: str) -> PinnedAudioTokenizerFactory:
    """Return one workspace-approved tokenizer descriptor for a workflow."""

    return _audio_tokenizer_binding(name)


def audio_tokenizer_names() -> tuple[str, ...]:
    """Return tokenizer names approved for workspace producer workflows."""

    return _audio_tokenizer_names()


def audio_tokenizer_factory(name: str) -> ProviderFactory:
    """Return the artifact-backed provider factory for ``name``."""

    return _audio_tokenizer_factory(name)


@contextmanager
def audio_tokenizer_service(
    name: str,
    device: Device,
) -> Iterator[AudioTokenizerService]:
    """Keep one tokenizer provider replica alive on each resolved device."""

    devices = resolve_devices(device)
    descriptor = audio_tokenizer_binding(name)
    provider_factory = audio_tokenizer_factory(name)
    with TemporaryDirectory(prefix=f"workspace-{name}-provider-") as temporary:
        root = Path(temporary)
        addresses: dict[str, Path] = {}
        with ExitStack() as stack:
            for index, selected in enumerate(devices):
                address = root / f"provider-{index}.sock"
                stack.enter_context(
                    ProviderServer(
                        address=address,
                        provider_factory=provider_factory,
                        device=selected,
                        start_method="spawn",
                        startup_timeout=_PROVIDER_STARTUP_TIMEOUT,
                    )
                )
                addresses[selected] = address
            yield AudioTokenizerService(
                devices=devices,
                provider_factory=RemoteProviderFactory(
                    output=descriptor.output,
                    addresses=addresses,
                ),
                runtime=Runtime(server_start_method="spawn"),
            )


def produce_audio_tokens(
    view: TokenizerView,
    service: AudioTokenizerService,
    *,
    max_new_samples: int,
    max_shard_samples: int,
    batch_size: int,
    commit_samples: int | None,
    num_workers: int,
    prefetch_factor: int | None,
    write_workers: int,
    write_prefetch: int | None,
) -> MaterializationStatus:
    """Run one bounded view write through a caller-owned provider service."""

    binding = replace(
        view._binding(),
        access=MaterializedViewAccess.WRITE,
        provider_factory=service.provider_factory,
    )
    return binding.produce(
        ViewMaterializationOptions(
            max_shard_samples=max_shard_samples,
            batch_size=batch_size,
            fragment_samples=commit_samples,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
            runtime=service.runtime,
        ),
        device=service.devices,
        max_new_samples=max_new_samples,
    )


def audio_bpe() -> type[Any]:
    """Return the pinned BiCodec semantic-BPE implementation."""

    return _audio_bpe()


__all__ = [
    "audio_bpe",
    "audio_tokenizer_binding",
    "audio_tokenizer_factory",
    "audio_tokenizer_names",
    "audio_tokenizer_service",
    "produce_audio_tokens",
]


def tokenizer_view_binding(view: TokenizerView) -> MaterializedViewBinding:
    """Resolve workflow storage details at the owned private boundary."""
    return view._binding()


class ReconstructionView(Protocol):
    def _binding(self, access: MaterializedViewAccess) -> MaterializedSampleBinding: ...


def reconstruction_binding(view: ReconstructionView) -> MaterializedSampleBinding:
    """Resolve reconstruction storage for explicit maintenance workflows."""
    return view._binding(MaterializedViewAccess.READ)
