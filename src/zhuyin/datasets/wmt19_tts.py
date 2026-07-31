"""Load WMT19 zh-en TTS datasets and codec views as logical objects.

This module exposes WMT19 zh-en TTS and its codec-derived views as map-style
datasets with a stable logical sample schema. Filtering is a single ``filter=``
entry: a published offline revision name (``str``), an online callable
predicate, or an ordered sequence of those steps. See
``zhuyin.datasets.online`` for online helpers.

Omitting ``filter`` applies the current location's default filter when one is
configured (Fudan uses the published ``speech_translation_v1`` offline
revision). Locations without rules warn with the location name and load the
raw store. Pass ``filter=None`` only to audit or build the complete store.

Passing `root=...` always reads a prepared standard store. Without an explicit
root, physical loading is currently implemented only for the Fudan profile and
uses the standard store under `datasets_home()`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from enum import auto
from os import PathLike
from pathlib import Path
from typing import Any, cast

from anydataset import AnyDataset
from anydataset.dataset import MapStyleABC
from anydataset.filter import FilterPredicate
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
    Source,
    Spec,
    TextView,
)

from zhuyin._compat import StrEnum
from zhuyin.datasets._wmt19_tts_selection import load as _load_selection
from zhuyin.datasets._wmt19_tts_stable import (
    DEFAULT_STABLE_QUANTIZER,
    StableQuantizer,
)
from zhuyin.datasets._wmt19_tts_stable import (
    store_dir as _stable_store_dir,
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


class Codec(StrEnum):
    """Logical codec view selected by `wmt19_tts_codec()`."""

    LONGCAT = auto()
    DAC = auto()
    STABLE = auto()
    UNICODEC = auto()


def wmt19_tts(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    filter: str | FilterPredicate | Sequence[str | FilterPredicate] | None = _FILTER_UNSET,
) -> MapStyleABC:
    """Return the logical WMT19 zh-en TTS dataset.

    The returned object contains source and target text items plus audio
    waveform views. Omitting ``filter`` uses the location default when
    configured; ``filter=None`` loads the complete store.
    """

    if root is not None:
        return _store_view(
            store_dir=_TTS_STORE_DIR,
            root=root,
            split=split,
            filter=filter,
        )
    if location() is not Location.FUDAN:
        _raise_unimplemented_location("wmt19_tts")
    return _store_view(
        store_dir=_TTS_STORE_DIR,
        root=root,
        split=split,
        filter=filter,
    )


def wmt19_tts_text(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    filter: str | FilterPredicate | Sequence[str | FilterPredicate] | None = _FILTER_UNSET,
) -> MapStyleABC:
    """Return the WMT19 zh-en TTS text-only source/target dataset.

    This opens the same logical store as :func:`wmt19_tts` while selecting only
    source and target text views. It is intended for text-derived workflows such
    as TTS synthesis that must not page large waveform/file payloads from NAS.
    """

    if root is None and location() is not Location.FUDAN:
        _raise_unimplemented_location("wmt19_tts_text")
    return _store_view(
        store_dir=_TTS_STORE_DIR,
        root=root,
        split=split,
        filter=filter,
        views=_TEXT_VIEWS,
    )


def wmt19_tts_codec(
    *,
    codec: Codec | str = Codec.LONGCAT,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    filter: str | FilterPredicate | Sequence[str | FilterPredicate] | None = _FILTER_UNSET,
) -> MapStyleABC:
    """Return one codec view over the logical WMT19 zh-en TTS dataset."""

    resolved_codec = Codec(codec)
    if root is None and location() is not Location.FUDAN:
        _raise_unimplemented_location("wmt19_tts_codec")
    store_dir = _stable_store_dir() if resolved_codec is Codec.STABLE else resolved_codec.value
    return _store_view(
        store_dir=store_dir,
        root=root,
        split=split,
        filter=filter,
        transforms=_longcat_transforms() if resolved_codec is Codec.LONGCAT else None,
    )


def wmt19_tts_stable(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    quantizer: StableQuantizer | str = DEFAULT_STABLE_QUANTIZER,
    filter: str | FilterPredicate | Sequence[str | FilterPredicate] | None = _FILTER_UNSET,
) -> MapStyleABC:
    """Return one posthoc-quantized Stable Codec view of WMT19 zh-en TTS."""

    return _store_view(
        store_dir=_stable_store_dir(quantizer),
        root=root,
        split=split,
        filter=filter,
    )


def wmt19_tts_dac(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    filter: str | FilterPredicate | Sequence[str | FilterPredicate] | None = _FILTER_UNSET,
) -> MapStyleABC:
    """Return the Descript Audio Codec view of WMT19 zh-en TTS."""

    return wmt19_tts_codec(
        codec=Codec.DAC,
        root=root,
        split=split,
        filter=filter,
    )


def wmt19_tts_unicodec(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    filter: str | FilterPredicate | Sequence[str | FilterPredicate] | None = _FILTER_UNSET,
) -> MapStyleABC:
    """Return the UniCodec view of WMT19 zh-en TTS."""

    return wmt19_tts_codec(
        codec=Codec.UNICODEC,
        root=root,
        split=split,
        filter=filter,
    )


def _store_view(
    *,
    store_dir: str,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    filter: object = _FILTER_UNSET,
    transforms=None,
    views: tuple[tuple[Role, Modality, TextView], ...] | None = None,
) -> MapStyleABC:
    offline_name, online_preds = _filter(_resolve_filter(filter))
    resolved = dataset_root(root)
    dataset: MapStyleABC = _store_dataset(
        store_dir=store_dir,
        root=resolved,
        split=split,
        transforms=transforms,
        views=views,
    )
    if offline_name is not None:
        dataset = _load_selection(
            dataset,
            root=resolved,
            store_dir=store_dir,
            revision=offline_name,
            split=split,
        )
    if not online_preds:
        return dataset
    return reject_replace(dataset, *online_preds)


def _store_dataset(
    *,
    store_dir: str,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    transforms=None,
    views: tuple[tuple[Role, Modality, TextView], ...] | None = None,
) -> AnyDataset:
    resolved = dataset_root(root)
    if views is not None:
        return AnyDataset.from_store(
            resolved / store_dir,
            split=split,
            views=views,
            transforms=transforms,
        )
    return AnyDataset(
        Spec(source=Source.STORE, path=str(resolved / store_dir), split=split),
        transforms=transforms,
    )


def dataset_root(root: str | PathLike[str] | None = None) -> Path:
    """Resolve the standard WMT19 TTS store root."""

    if root is not None:
        return Path(root).expanduser()
    return datasets_home() / WMT19_TTS


def _resolve_filter(value: object) -> object:
    if value is _FILTER_UNSET:
        return _location_default_filter()
    return value


def _location_default_filter() -> str | None:
    loc = location()
    default = _LOCATION_FILTERS.get(loc)
    if default is not None:
        return default
    warnings.warn(
        f"location {loc.value!r} has no WMT19 TTS filter rules; do not trust "
        "the raw store. Pass filter= with a published offline revision name "
        "and/or an online callable predicate, or add filter rules for this "
        "location.",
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
                raise TypeError(
                    "filter offline revision name must be a non-empty str."
                )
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
        "filter must be omitted for the location default, None for the "
        "complete store, an offline revision name (str), an online callable "
        "predicate, or a sequence of those steps; "
        f"got {type(value).__name__}."
    )


def _raise_unimplemented_location(loader: str) -> None:
    raise NotImplementedError(
        f"{loader} default loading is only implemented for Fudan; pass root=... "
        "or add an explicit source implementation for this location."
    )


def _longcat_transforms():
    return {
        (role, Modality.AUDIO): _longcat_item
        for role in (Role.SOURCE, Role.TARGET)
    }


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
