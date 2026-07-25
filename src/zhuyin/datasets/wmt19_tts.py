"""Load WMT19 zh-en TTS datasets and codec views as logical objects.

This module exposes WMT19 zh-en TTS and its codec-derived views as
`anydataset.AnyDataset` objects with a stable logical sample schema.

Passing `root=...` always reads a prepared standard store. Without an explicit
root, physical loading is currently implemented only for the Fudan profile and
uses the standard store under `datasets_home()`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from enum import auto
from os import PathLike
from pathlib import Path
from typing import Any, cast

from anydataset import AnyDataset
from anydataset.types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    Sample,
    Source,
    Spec,
    TextItem,
    TextMeta,
)

from zhuyin._compat import StrEnum
from zhuyin.datasets._wmt19_tts_stable import (
    DEFAULT_STABLE_QUANTIZER,
    StableQuantizer,
)
from zhuyin.datasets._wmt19_tts_stable import (
    store_dir as _stable_store_dir,
)
from zhuyin.env import Location, datasets_home, dynamic_home, location

WMT19_TTS = "wmt19_tts"
_TTS_STORE_DIR = "base"
_BICODEC_SIDECAR_FORMAT = "bicodec_sidecar_v1"
_BICODEC_ENV = "WMT19_QWEN_TTS_ROLE_SPEAKER_BICODEC_ROOT"
_BICODEC_DEFAULT_DIR = "wmt19_qwen_tts_role_speaker_bicodec/train_0_1000"


class Codec(StrEnum):
    """Logical codec view selected by `wmt19_tts_codec()`."""

    LONGCAT = auto()
    BICODEC = auto()
    DAC = auto()
    STABLE = auto()
    UNICODEC = auto()


def wmt19_tts(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> AnyDataset:
    """Return the logical WMT19 zh-en TTS dataset.

    The returned object contains source and target text items plus audio
    waveform views.
    """

    if root is not None:
        return _store_view(store_dir=_TTS_STORE_DIR, root=root, split=split)
    if location() is not Location.FUDAN:
        _raise_unimplemented_location("wmt19_tts")
    return _store_view(store_dir=_TTS_STORE_DIR, root=root, split=split)


def wmt19_tts_codec(
    *,
    codec: Codec | str = Codec.LONGCAT,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> AnyDataset:
    """Return one codec view over the logical WMT19 zh-en TTS dataset."""

    resolved_codec = Codec(codec)
    if resolved_codec is Codec.BICODEC:
        return cast(AnyDataset, wmt19_qwen_tts_bicodec(root=root, split=split))
    if root is None and location() is not Location.FUDAN:
        _raise_unimplemented_location("wmt19_tts_codec")
    store_dir = _stable_store_dir() if resolved_codec is Codec.STABLE else resolved_codec.value
    return _store_view(
        store_dir=store_dir,
        root=root,
        split=split,
        transforms=_longcat_transforms() if resolved_codec is Codec.LONGCAT else None,
    )


def wmt19_tts_stable(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    quantizer: StableQuantizer | str = DEFAULT_STABLE_QUANTIZER,
) -> AnyDataset:
    """Return one posthoc-quantized Stable Codec view of WMT19 zh-en TTS."""

    return _store_view(
        store_dir=_stable_store_dir(quantizer),
        root=root,
        split=split,
    )


def wmt19_tts_dac(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> AnyDataset:
    """Return the Descript Audio Codec view of WMT19 zh-en TTS."""

    return wmt19_tts_codec(codec=Codec.DAC, root=root, split=split)


def wmt19_tts_unicodec(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> AnyDataset:
    """Return the UniCodec view of WMT19 zh-en TTS."""

    return wmt19_tts_codec(codec=Codec.UNICODEC, root=root, split=split)


def wmt19_qwen_tts_bicodec(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> BiCodecSidecarDataset:
    """Return Qwen-TTS single-utterance samples with BiCodec token sidecars."""

    return BiCodecSidecarDataset(_bicodec_root(root), split=split)


class BiCodecSidecarDataset:
    """Map a prepared BiCodec sidecar onto the single TTS sample schema."""

    def __init__(
        self,
        root: str | PathLike[str],
        *,
        split: str = "train",
    ) -> None:
        self.root = Path(root).expanduser()
        self.metadata = _bicodec_metadata(self.root)
        if self.metadata.get("codec") != Codec.BICODEC.value:
            raise ValueError("BiCodec sidecar metadata must use codec='bicodec'.")
        if self.metadata.get("format") != _BICODEC_SIDECAR_FORMAT:
            raise ValueError(
                "BiCodec sidecar metadata must use format "
                f"{_BICODEC_SIDECAR_FORMAT!r}."
            )
        if self.metadata.get("split") != split:
            raise ValueError(
                "BiCodec sidecar split does not match requested split: "
                f"{self.metadata.get('split')!r} != {split!r}."
            )
        input_dir = self.metadata.get("input_dir")
        if not isinstance(input_dir, str) or not input_dir:
            raise ValueError("BiCodec sidecar metadata must include input_dir.")
        self.dataset = AnyDataset(
            Spec(source=Source.STORE, path=input_dir, split=split),
        )
        self.rows = _bicodec_rows(self.root)
        sample_count = self.metadata.get("sample_count")
        if isinstance(sample_count, bool) or not isinstance(sample_count, int):
            raise TypeError("BiCodec sidecar sample_count must be an integer.")
        if len(self.rows) != sample_count:
            raise ValueError(
                "BiCodec sidecar rows do not match sample_count: "
                f"{len(self.rows)} != {sample_count}."
            )
        self.roles = _bicodec_roles(Path(input_dir))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Sample:
        if index < 0:
            index += len(self.rows)
        if index < 0 or index >= len(self.rows):
            raise IndexError(index)
        row = self.rows[index]
        flat_index = _row_index(row)
        sample = dict(cast(Mapping[tuple[Role, Modality], object], self.dataset[flat_index]))
        audio = sample.get((Role.DEFAULT, Modality.AUDIO))
        text = sample.get((Role.DEFAULT, Modality.TEXT))
        if not isinstance(audio, AudioItem):
            raise TypeError("BiCodec sidecar base sample must contain DEFAULT audio.")
        if not isinstance(text, TextItem):
            raise TypeError("BiCodec sidecar base sample must contain DEFAULT text.")
        token_path = row.get("token_path")
        if not isinstance(token_path, str) or not token_path:
            raise ValueError("BiCodec sidecar row must include token_path.")
        sample[(Role.DEFAULT, Modality.AUDIO)] = AudioItem(
            views={
                **audio.views,
                AudioView.BICODEC: _bicodec_codes(self.root / token_path),
            },
            meta=audio.meta,
        )
        sample[(Role.DEFAULT, Modality.TEXT)] = _text_with_language(
            text,
            self.roles.get(flat_index),
        )
        return cast(Sample, sample)


def _store_view(
    *,
    store_dir: str,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    transforms=None,
) -> AnyDataset:
    return _store_dataset(
        store_dir=store_dir,
        root=root,
        split=split,
        transforms=transforms,
    )


def _store_dataset(
    *,
    store_dir: str,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    transforms=None,
) -> AnyDataset:
    resolved = dataset_root(root)
    return AnyDataset(
        Spec(source=Source.STORE, path=str(resolved / store_dir), split=split),
        transforms=transforms,
    )


def dataset_root(root: str | PathLike[str] | None = None) -> Path:
    """Resolve the standard WMT19 TTS store root."""

    if root is not None:
        return Path(root).expanduser()
    return datasets_home() / WMT19_TTS


def _bicodec_root(root: str | PathLike[str] | None) -> Path:
    if root is not None:
        return Path(root).expanduser()
    value = os.environ.get(_BICODEC_ENV)
    if value:
        return Path(value).expanduser()
    return dynamic_home() / "datasets" / _BICODEC_DEFAULT_DIR


def _bicodec_metadata(root: Path) -> Mapping[str, Any]:
    return _json_object(root / "metadata.json", name="BiCodec sidecar metadata")


def _bicodec_rows(root: Path) -> list[Mapping[str, Any]]:
    path = root / "samples.jsonl"
    rows = []
    try:
        handle = path.open(encoding="utf-8")
    except FileNotFoundError as error:
        raise FileNotFoundError(f"BiCodec sidecar samples file not found: {path}") from error
    with handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if not isinstance(row, Mapping):
                raise TypeError(
                    f"BiCodec sidecar row {line_number} must be a JSON object."
                )
            rows.append(row)
    return rows


def _bicodec_roles(input_dir: Path) -> dict[int, Role]:
    path = input_dir / "role_speaker_manifest.jsonl"
    if not path.is_file():
        return {}
    roles: dict[int, Role] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if not isinstance(row, Mapping):
                raise TypeError(
                    f"role speaker manifest row {line_number} must be a JSON object."
                )
            flat_index = row.get("flat_index")
            role = row.get("role")
            if isinstance(flat_index, bool) or not isinstance(flat_index, int):
                raise TypeError("role speaker manifest flat_index must be an integer.")
            if not isinstance(role, str):
                raise TypeError("role speaker manifest role must be a string.")
            roles[flat_index] = Role(role)
    return roles


def _json_object(path: Path, *, name: str) -> Mapping[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{name} not found: {path}") from error
    if not isinstance(data, Mapping):
        raise TypeError(f"{name} must be a JSON object.")
    return data


def _row_index(row: Mapping[str, Any]) -> int:
    value = row.get("flat_index")
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("BiCodec sidecar flat_index must be an integer.")
    if value < 0:
        raise ValueError("BiCodec sidecar flat_index must be non-negative.")
    return value


def _bicodec_codes(path: Path):
    import torch
    from safetensors.torch import load_file

    tensors = load_file(path)
    semantic = tensors.get("semantic")
    global_tokens = tensors.get("global_tokens")
    if not isinstance(semantic, torch.Tensor):
        raise TypeError("BiCodec sidecar semantic tokens must be a Tensor.")
    if not isinstance(global_tokens, torch.Tensor):
        raise TypeError("BiCodec sidecar global_tokens must be a Tensor.")
    return _codes_from_bicodec_tokens(semantic, global_tokens)


def _codes_from_bicodec_tokens(semantic, global_tokens):
    import torch

    semantic = _semantic_tokens(semantic)
    global_tokens = _global_tokens(global_tokens)
    return torch.cat(
        [semantic[:, None], global_tokens.expand(semantic.size(0), -1)],
        dim=-1,
    ).to(dtype=torch.long)


def _semantic_tokens(value):
    import torch

    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise TypeError("BiCodec semantic tokens must contain integer ids.")
    if value.dim() == 2:
        if value.size(0) != 1:
            raise ValueError("BiCodec sidecar semantic tokens must contain one sample.")
        value = value[0]
    if value.dim() != 1:
        raise ValueError("BiCodec semantic tokens must have shape [time] or [1, time].")
    if value.numel() == 0:
        raise ValueError("BiCodec semantic tokens must not be empty.")
    return value.to(dtype=torch.long)


def _global_tokens(value):
    import torch

    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise TypeError("BiCodec global tokens must contain integer ids.")
    if value.dim() == 3:
        if value.size(0) != 1 or value.size(1) != 1:
            raise ValueError(
                "BiCodec sidecar global tokens must have shape [1, 1, codebooks]."
            )
        value = value[0, 0]
    elif value.dim() == 2:
        if value.size(0) != 1:
            raise ValueError(
                "BiCodec sidecar global tokens must have shape [1, codebooks]."
            )
        value = value[0]
    if value.dim() != 1:
        raise ValueError("BiCodec global tokens must have a codebook axis.")
    if value.numel() == 0:
        raise ValueError("BiCodec global tokens must not be empty.")
    return value.to(dtype=torch.long).view(1, -1)


def _text_with_language(text: TextItem, role: Role | None) -> TextItem:
    if TextMeta.LANG in text.meta:
        return text
    if role is None:
        raise ValueError(
            "BiCodec single text item is missing TextMeta.LANG and no role "
            "manifest is available to infer it."
        )
    meta = dict(text.meta)
    if role is Role.SOURCE:
        meta[TextMeta.LANG] = Lang.ZH
    elif role is Role.TARGET:
        meta[TextMeta.LANG] = Lang.EN
    else:
        raise ValueError(f"cannot infer WMT19 language from role {role.value!r}.")
    return TextItem(views=text.views, meta=meta)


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
