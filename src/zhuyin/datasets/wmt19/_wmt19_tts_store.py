"""Internal adapter for historical prepared WMT19 TTS stores.

The public source-owned entrance is :class:`zhuyin.datasets.wmt19.WMT19` and its
``synthesize()`` / ``tokenize()`` chain. This private module keeps the original
``wmt19_tts/{base,codec...}`` reader available only to archival workflows and
historical dataset entrances that still reproduce those physical stores.

Passing root reads a prepared standard store root containing base/ and optional
codec sibling directories such as longcat/ or stable-1x46656_400bps/. Without an
explicit root, the loader chooses a private physical source registered for the
current location; Fudan uses the standard store under datasets_home().
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import auto
from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import Any, Literal, NoReturn, Protocol, Union, cast

from anydataset import AnyDataset
from anydataset.dataset import MapStyleABC
from anydataset.filter import FilterPredicate
from anydataset.types import (
    AudioItem,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Source,
    Spec,
    TextView,
)
from anydataset.types import (
    View as StoreView,
)

from zhuyin._compat import StrEnum
from zhuyin.datasets._wmt19_tts_selection import load as _load_selection
from zhuyin.datasets._wmt19_tts_stable import (
    DEFAULT_STABLE_QUANTIZER,
    StableQuantizer,
)
from zhuyin.datasets._wmt19_tts_stable import (
    store_dir as stable_store_dir,
)
from zhuyin.datasets.online import reject_replace
from zhuyin.env import Location, datasets_home, location

WMT19_TTS = "wmt19_tts"
_TTS_STORE_DIR = "base"
_FILTER_UNSET: Any = object()
_LOCATION_FILTERS: Mapping[Location, str] = {
    Location.FUDAN: "speech_translation_v1",
}
_TEXT_VIEWS = (
    (Role.SOURCE, Modality.TEXT, TextView.TEXT),
    (Role.TARGET, Modality.TEXT, TextView.TEXT),
)
torchaudio: Any | None = None

_FilterStep = Union[str, FilterPredicate]
Filter = Union[_FilterStep, Sequence[_FilterStep], None]


class Codec(StrEnum):
    """Logical codec view available under the MOSS-TTS resource."""

    BICODEC = auto()
    LONGCAT = auto()
    DAC = auto()
    STABLE = auto()
    UNICODEC = auto()


@dataclass(frozen=True)
class _ViewRequest:
    """Logical MOSS-TTS view request independent of its physical source."""

    store_dir: str
    split: str
    transforms: Any = None
    views: tuple[tuple[Role, Modality, StoreView], ...] | None = None
    file_mode: Literal["path", "bytes"] = "path"


@dataclass(frozen=True)
class _CodecViewConfig:
    """Store contract for one registered MOSS-TTS codec view."""

    store_dir: str
    transforms: Any = None


@dataclass(frozen=True)
class _ViewConfig:
    """Resolved logical MOSS-TTS view independent of path and filter binding."""

    loader: str
    store_dir: str
    transforms: Any = None
    views: tuple[tuple[Role, Modality, StoreView], ...] | None = None
    file_mode: Literal["path", "bytes"] = "path"


class _PhysicalSource(Protocol):
    """Physical source able to open one logical MOSS-TTS view."""

    def open(self, request: _ViewRequest) -> MapStyleABC:
        """Open the requested logical view."""
        ...

    def select(
        self,
        dataset: MapStyleABC,
        request: _ViewRequest,
        revision: str,
    ) -> MapStyleABC:
        """Apply one offline source selection to an already-opened view."""
        ...


@dataclass(frozen=True)
class _StandardStoreSource:
    """Read the standard WMT19 TTS store layout under one dataset root."""

    root: Path

    def open(self, request: _ViewRequest) -> MapStyleABC:
        return _store_dataset(
            store_dir=request.store_dir,
            root=self.root,
            split=request.split,
            transforms=request.transforms,
            views=request.views,
            file_mode=request.file_mode,
        )

    def select(
        self,
        dataset: MapStyleABC,
        request: _ViewRequest,
        revision: str,
    ) -> MapStyleABC:
        return _load_selection(
            dataset,
            root=self.root,
            store_dir=request.store_dir,
            revision=revision,
            split=request.split,
        )


_SourceFactory = Callable[[], _PhysicalSource]
_LOCATION_SOURCES: dict[Location, _SourceFactory] = {}


def _register_source(loc: Location) -> Callable[[_SourceFactory], _SourceFactory]:
    def register(factory: _SourceFactory) -> _SourceFactory:
        _LOCATION_SOURCES[loc] = factory
        return factory

    return register


@_register_source(Location.FUDAN)
def _fudan_source() -> _PhysicalSource:
    return _StandardStoreSource(dataset_root())


_CodecViewFactory = Callable[[Union[StableQuantizer, str]], _CodecViewConfig]
_CODEC_VIEWS: dict[Codec, _CodecViewFactory] = {}


def _register_codec(codec: Codec) -> Callable[[_CodecViewFactory], _CodecViewFactory]:
    def register(factory: _CodecViewFactory) -> _CodecViewFactory:
        _CODEC_VIEWS[codec] = factory
        return factory

    return register


@_register_codec(Codec.BICODEC)
def _bicodec_codec(_quantizer: StableQuantizer | str) -> _CodecViewConfig:
    return _CodecViewConfig(
        store_dir=Codec.BICODEC.value,
        transforms=_bicodec_transforms(),
    )


@_register_codec(Codec.LONGCAT)
def _longcat_codec(_quantizer: StableQuantizer | str) -> _CodecViewConfig:
    return _CodecViewConfig(
        store_dir=Codec.LONGCAT.value,
        transforms=_longcat_transforms(),
    )


@_register_codec(Codec.DAC)
def _dac_codec(_quantizer: StableQuantizer | str) -> _CodecViewConfig:
    return _CodecViewConfig(store_dir=Codec.DAC.value)


@_register_codec(Codec.STABLE)
def _stable_codec(quantizer: StableQuantizer | str) -> _CodecViewConfig:
    return _CodecViewConfig(store_dir=stable_store_dir(quantizer))


@_register_codec(Codec.UNICODEC)
def _unicodec_codec(_quantizer: StableQuantizer | str) -> _CodecViewConfig:
    return _CodecViewConfig(store_dir=Codec.UNICODEC.value)


@dataclass(frozen=True)
class View:
    """Deferred MOSS-TTS dataset view.

    The view captures a resolved logical view without opening the physical store.
    Call filter(...) to bind a WMT19 selection rule and load() to create the
    dataset object.
    """

    _config: _ViewConfig
    root: str | PathLike[str] | None = None
    split: str = "train"
    filter_value: object = _FILTER_UNSET

    def filter(self, value: Filter) -> View:
        """Bind the WMT19 source filter for this view."""

        return replace(self, filter_value=value)

    def load(self) -> MapStyleABC:
        """Open the selected MOSS-TTS view."""

        return _store_view(
            loader=self._config.loader,
            store_dir=self._config.store_dir,
            root=self.root,
            split=self.split,
            filter=self.filter_value,
            transforms=self._config.transforms,
            views=self._config.views,
            file_mode=self._config.file_mode,
        )


def waveform(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> View:
    """Select the MOSS-TTS waveform dataset view."""

    return View(
        _config=_ViewConfig(
            loader="prepared_wmt19_tts.waveform",
            store_dir=_TTS_STORE_DIR,
            transforms=_waveform_transforms(),
            file_mode="bytes",
        ),
        root=root,
        split=split,
    )


def text(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> View:
    """Select the MOSS-TTS text-only source/target dataset view."""

    return View(
        _config=_ViewConfig(
            loader="prepared_wmt19_tts.text",
            store_dir=_TTS_STORE_DIR,
            views=_TEXT_VIEWS,
        ),
        root=root,
        split=split,
    )


def codec(
    codec: Codec | str = Codec.LONGCAT,
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> View:
    """Select one MOSS-TTS codec view."""

    config = _codec_view_config(Codec(codec), DEFAULT_STABLE_QUANTIZER)
    return View(
        _config=_ViewConfig(
            loader="prepared_wmt19_tts.codec",
            store_dir=config.store_dir,
            transforms=config.transforms,
        ),
        root=root,
        split=split,
    )


def stable(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    quantizer: StableQuantizer | str = DEFAULT_STABLE_QUANTIZER,
) -> View:
    """Select one posthoc-quantized Stable Codec view."""

    config = _codec_view_config(Codec.STABLE, quantizer)
    return View(
        _config=_ViewConfig(
            loader="prepared_wmt19_tts.stable",
            store_dir=config.store_dir,
            transforms=config.transforms,
        ),
        root=root,
        split=split,
    )


def dac(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> View:
    """Select the Descript Audio Codec view."""

    return codec(Codec.DAC, root=root, split=split)


def unicodec(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> View:
    """Select the UniCodec view."""

    return codec(Codec.UNICODEC, root=root, split=split)


def dataset_root(root: str | PathLike[str] | None = None) -> Path:
    """Resolve the standard WMT19 MOSS-TTS store root."""

    if root is not None:
        return Path(root).expanduser()
    return datasets_home() / WMT19_TTS


def _store_view(
    *,
    loader: str,
    store_dir: str,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    filter: object = _FILTER_UNSET,
    transforms=None,
    views: tuple[tuple[Role, Modality, StoreView], ...] | None = None,
    file_mode: Literal["path", "bytes"] = "path",
) -> MapStyleABC:
    source = _source(loader=loader, root=root)
    offline_name, online_preds = _filter(_filter_value(filter))
    request = _ViewRequest(
        store_dir=store_dir,
        split=split,
        transforms=transforms,
        views=views,
        file_mode=file_mode,
    )
    dataset = source.open(request)
    if offline_name is not None:
        dataset = source.select(dataset, request, offline_name)
    if not online_preds:
        return dataset
    return reject_replace(dataset, *online_preds)


def _source(*, loader: str, root: str | PathLike[str] | None) -> _PhysicalSource:
    if root is not None:
        return _StandardStoreSource(dataset_root(root))
    loc = location()
    factory = _LOCATION_SOURCES.get(loc)
    if factory is None:
        _raise_unimplemented_location(loader, loc)
    return factory()


def _codec_view_config(
    codec: Codec,
    quantizer: StableQuantizer | str,
) -> _CodecViewConfig:
    factory = _CODEC_VIEWS.get(codec)
    if factory is None:
        available = ", ".join(sorted(entry.value for entry in _CODEC_VIEWS))
        raise ValueError(
            f"unsupported MOSS-TTS codec view {codec.value!r}; "
            f"available codec views: {available}."
        )
    return factory(quantizer)


def _store_dataset(
    *,
    store_dir: str,
    root: Path,
    split: str = "train",
    transforms=None,
    views: tuple[tuple[Role, Modality, StoreView], ...] | None = None,
    file_mode: Literal["path", "bytes"] = "path",
) -> AnyDataset:
    if views is not None or file_mode != "path":
        return AnyDataset.from_store(
            root / store_dir,
            split=split,
            views=views,
            transforms=transforms,
            file_mode=file_mode,
        )
    return AnyDataset(
        Spec(source=Source.STORE, path=str(root / store_dir), split=split),
        transforms=transforms,
    )


def _filter_value(value: object) -> object:
    if value is _FILTER_UNSET:
        return _location_default_filter()
    return value


def _location_default_filter() -> str | None:
    loc = location()
    default = _LOCATION_FILTERS.get(loc)
    if default is not None:
        return default
    warnings.warn(
        f"location {loc.value!r} has no WMT19 MOSS-TTS filter rules; do not trust "
        "the raw store. Pass .filter(...) with a published offline revision "
        "name and/or an online callable predicate, or add filter rules for "
        "this location.",
        RuntimeWarning,
        stacklevel=5,
    )
    return None


def _filter(value: object) -> tuple[str | None, tuple[FilterPredicate, ...]]:
    steps = _filter_steps(value)
    if not steps:
        return None, ()

    offline_name: str | None = None
    online_preds: list[FilterPredicate] = []
    for step in steps:
        if isinstance(step, str):
            if step == "":
                raise TypeError("filter offline revision name must be a non-empty str.")
            if offline_name is not None:
                raise ValueError(
                    "filter accepts at most one offline revision name (str); "
                    "online steps use callable predicates."
                )
            offline_name = step
            continue
        if isinstance(step, Callable) and not isinstance(step, type):
            online_preds.append(cast(FilterPredicate, step))
            continue
        raise TypeError(
            "filter steps must be a non-empty offline revision name (str) or "
            "an online callable predicate Sample -> accept/reject; "
            f"got {type(step).__name__}."
        )
    return offline_name, tuple(online_preds)


def _filter_steps(value: object) -> tuple[object, ...]:
    if value is None:
        return ()
    if isinstance(value, str) or (
        isinstance(value, Callable) and not isinstance(value, type)
    ):
        return (value,)
    if isinstance(value, Sequence):
        return tuple(value)
    raise TypeError(
        "filter must be omitted for the location default, None for the complete "
        "store, an offline revision name (str), an online callable predicate, "
        "or a sequence of those steps; "
        f"got {type(value).__name__}."
    )


def _raise_unimplemented_location(loader: str, loc: Location) -> NoReturn:
    raise NotImplementedError(
        f"{loader} default loading has no source implementation for {loc.value!r}; "
        "pass root=... or add an explicit source implementation for this location."
    )


def _waveform_transforms():
    return {(role, Modality.AUDIO): _waveform_item for role in (Role.SOURCE, Role.TARGET)}


def _waveform_item(item: AudioItem) -> AudioItem:
    has_file = AudioView.FILE in item.views
    has_waveform = AudioView.WAVEFORM in item.views
    if has_file and has_waveform:
        raise ValueError(
            "WMT19 TTS base audio contains both file and waveform views; "
            "the physical audio contract must be unambiguous."
        )
    if has_waveform:
        return item
    if not has_file:
        raise ValueError("WMT19 TTS base audio requires a file or waveform view.")

    payload = item.views[AudioView.FILE]
    if isinstance(payload, FileBytes):
        if payload.suffix.lower() != ".flac":
            raise ValueError(
                f"WMT19 TTS base audio expects .flac files, got {payload.suffix!r}."
            )
        data = payload.data
    elif isinstance(payload, bytes):
        data = payload
    else:
        raise TypeError(
            "WMT19 TTS waveform loading with file_mode='bytes' requires "
            "FileBytes or bytes payloads."
        )

    try:
        waveform, sample_rate = _torchaudio().load(
            BytesIO(data),
            format="flac",
            channels_first=True,
        )
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "Failed to decode WMT19 TTS FLAC bytes; install the workspace "
            "torchaudio/torchcodec audio runtime and verify the payload."
        ) from exc

    import torch

    tensor = torch.as_tensor(waveform, dtype=torch.float32)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2:
        raise ValueError("decoded WMT19 TTS waveform must have shape [channel, time].")
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("decoded WMT19 TTS sample rate must be a positive integer.")
    views = {key: value for key, value in item.views.items() if key is not AudioView.FILE}
    views[AudioView.WAVEFORM] = (tensor, sample_rate)
    return AudioItem(views=views, meta=item.meta)


def _torchaudio():
    global torchaudio
    if torchaudio is not None:
        return torchaudio
    try:
        import torchaudio as loaded
    except ImportError as exc:
        raise ImportError(
            "WMT19 TTS FLAC stores require torchaudio with torchcodec support."
        ) from exc
    torchaudio = loaded
    return torchaudio


def _longcat_transforms():
    return {(role, Modality.AUDIO): _longcat_item for role in (Role.SOURCE, Role.TARGET)}


def _bicodec_transforms():
    return {(role, Modality.AUDIO): _bicodec_item for role in (Role.SOURCE, Role.TARGET)}


def _bicodec_item(item: AudioItem) -> AudioItem:
    import torch

    value = item.views[AudioView.BICODEC]
    if not isinstance(value, Mapping):
        raise TypeError(
            "stored BiCodec view must be a {'semantic', 'global'} mapping."
        )
    fields = set(value)
    if "acoustic" in fields:
        raise ValueError(
            "stored BiCodec view uses the legacy 'acoustic' field; run "
            "python -m scripts.anydataset_store.bicodec_global before loading it."
        )
    if fields != {"semantic", "global"}:
        raise ValueError(
            "stored BiCodec view must contain exactly 'semantic' and 'global'."
        )
    for name in ("semantic", "global"):
        units = value[name]
        if not isinstance(units, torch.Tensor):
            raise TypeError(f"stored BiCodec {name} units must be a Tensor.")
        if units.ndim != 2 or units.shape[0] < 1 or units.shape[1] < 1:
            raise ValueError(
                f"stored BiCodec {name} units must have shape [unit, codebook]."
            )
        if units.dtype == torch.bool or units.is_floating_point() or units.is_complex():
            raise TypeError(f"stored BiCodec {name} units must contain integer ids.")
        if bool((units < 0).any()):
            raise ValueError(f"stored BiCodec {name} units must not contain negative ids.")
    return item


def _longcat_item(item: AudioItem) -> AudioItem:
    import torch

    value = item.views[AudioView.LONGCAT]
    if not isinstance(value, torch.Tensor):
        raise TypeError(
            "stored LongCat view must use the anytrain [frame, codebook] Tensor "
            "contract; rematerialize the longcat store."
        )
    if value.ndim != 2:
        raise ValueError("stored LongCat codes must have shape [frame, codebook].")
    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise TypeError("stored LongCat codes must contain integer ids.")
    return item


__all__ = [
    "Codec",
    "DEFAULT_STABLE_QUANTIZER",
    "Filter",
    "StableQuantizer",
    "View",
    "WMT19_TTS",
    "codec",
    "dac",
    "dataset_root",
    "stable",
    "stable_store_dir",
    "text",
    "unicodec",
    "waveform",
]
