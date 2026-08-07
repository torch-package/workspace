"""Expose WMT19 pairs as bidirectional teacher-translation seeds.

The native WMT19 loader returns one parallel text pair per row.  Synthetic
translation materialization instead treats each side as an independent seed:
the forward seed asks a teacher to translate the original source text, while
the reverse seed asks it to translate the original target text.  The original
opposite-side text is deliberately omitted from the returned target item so it
cannot be mistaken for the teacher-generated label.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

from anydataset.dataset import MapStyleABC
from anydataset.types import Lang, Modality, Role, Sample, TextItem, TextMeta, TextView

from . import wmt19


class TranslationSeedDataset(MapStyleABC):
    """Expand every parallel text pair into forward and reverse seed samples.

    Flat index ``2 * i`` uses the original source text and flat index
    ``2 * i + 1`` uses the original target text.  Each output contains the seed
    at ``(Role.SOURCE, Modality.TEXT)`` and a metadata-only target text item that
    declares the language the translation provider must generate.
    """

    __slots__ = ("_dataset",)

    def __init__(self, dataset: MapStyleABC) -> None:
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("translation seed input must be a MapStyleABC dataset.")
        self._dataset = dataset

    @property
    def dataset(self) -> MapStyleABC:
        return self._dataset

    def __len__(self) -> int:
        return 2 * len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        flat_index = _index(index, len(self))
        pair_index, reverse = divmod(flat_index, 2)
        pair = self.dataset[pair_index]
        source_role = Role.TARGET if reverse else Role.SOURCE
        target_role = Role.SOURCE if reverse else Role.TARGET
        source = _text(pair, source_role)
        target = _text(pair, target_role)
        source_language = _language(source, source_role)
        target_language = _language(target, target_role)
        if source_language is target_language:
            raise ValueError("translation seed source and target languages must differ.")
        source_index = _global_index(self.dataset, pair_index)
        return {
            (Role.SOURCE, Modality.TEXT): _source_item(source, source_index),
            (Role.TARGET, Modality.TEXT): TextItem(
                meta={
                    TextMeta.LANG: target_language,
                    TextMeta.SOURCE_INDEX: source_index,
                }
            ),
        }

    def source_index(self, index: int) -> int:
        """Return the original dataset global index for one expanded seed."""

        flat_index = _index(index, len(self))
        pair_index = flat_index // 2
        return _global_index(self.dataset, pair_index)

    def reference_translation(self, index: int) -> TextItem:
        """Return the original opposite-side text for diagnostics only.

        This value is intentionally exposed outside :meth:`__getitem__` so a
        synthesis producer can persist it in an audit sidecar without making
        the WMT19 reference available to the training collator as a label.
        """

        flat_index = _index(index, len(self))
        pair_index, reverse = divmod(flat_index, 2)
        role = Role.SOURCE if reverse else Role.TARGET
        return _text(self.dataset[pair_index], role)

    def global_index(self, index: int) -> int:
        """Return a direction-aware global index stable across local selections."""

        flat_index = _index(index, len(self))
        pair_index, reverse = divmod(flat_index, 2)
        return 2 * _global_index(self.dataset, pair_index) + reverse


def bidirectional(dataset: MapStyleABC) -> TranslationSeedDataset:
    """Wrap an already-selected WMT19-style text-pair dataset."""

    return TranslationSeedDataset(dataset)


def load(
    *,
    split: str = wmt19.DEFAULT_SPLIT,
    source_lang: Lang | str = wmt19.DEFAULT_SOURCE_LANG,
    target_lang: Lang | str = wmt19.DEFAULT_TARGET_LANG,
    filter: wmt19.Filter | str = wmt19.Filter.DEFAULT,
    **load_options: object,
) -> TranslationSeedDataset:
    """Load filtered WMT19 and expand each accepted pair into two directions."""

    return bidirectional(
        wmt19.load(
            split=split,
            source_lang=source_lang,
            target_lang=target_lang,
            filter=filter,
            **load_options,
        )
    )


def _text(sample: Sample, role: Role) -> TextItem:
    reference = (role, Modality.TEXT)
    try:
        item = sample[reference]
    except KeyError as error:
        raise KeyError(f"translation seed pair is missing {role.value} text.") from error
    if not isinstance(item, TextItem):
        raise TypeError(f"translation seed {role.value} text must be a TextItem.")
    value = item.views.get(TextView.TEXT)
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"translation seed {role.value} TextView.TEXT must be a non-empty string."
        )
    return item


def _language(item: TextItem, role: Role) -> Lang:
    language = item.meta.get(TextMeta.LANG)
    if not isinstance(language, Lang):
        raise TypeError(f"translation seed {role.value} text must declare one Lang value.")
    return language


def _source_item(item: TextItem, source_index: int) -> TextItem:
    meta = dict(item.meta)
    existing = meta.get(TextMeta.SOURCE_INDEX)
    if existing is not None and existing != source_index:
        raise ValueError(
            "translation seed source TextMeta.SOURCE_INDEX does not match the "
            "underlying dataset global index."
        )
    meta[TextMeta.SOURCE_INDEX] = source_index
    return TextItem(views=item.views, meta=meta)


def _global_index(dataset: MapStyleABC, index: int) -> int:
    method = getattr(dataset, "global_index", None)
    value = index if not callable(method) else cast(Callable[[int], int], method)(index)
    if type(value) is not int:
        raise TypeError("translation seed dataset global_index() must return an integer.")
    if value < 0:
        raise ValueError("translation seed dataset global_index() must be non-negative.")
    return value


def _index(index: int, length: int) -> int:
    if type(index) is not int:
        raise TypeError("translation seed index must be an integer.")
    resolved = index + length if index < 0 else index
    if resolved < 0 or resolved >= length:
        raise IndexError("translation seed index out of range.")
    return resolved


__all__ = ["TranslationSeedDataset", "bidirectional", "load"]
