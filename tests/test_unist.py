from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from anydataset import Lang, Source, Spec
from anydataset.dataset.source import huggingface as hf_source
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from zhuyin.datasets import unist


def _row() -> dict[str, Any]:
    return {
        "source_glm": [1, 2, 3],
        "target_glm": [4, 5],
        "source_bicodec": [11, 12],
        "target_bicodec": [13, 14, 15],
        "bicodec_global": [21, 22],
        "src_lang": "eng",
        "tgt_lang": "cmn",
        "transcription": "Hello.",
        "translation": "你好。",
    }


def _audio(sample: Sample, role: Role) -> AudioItem:
    return cast(AudioItem, sample[role, Modality.AUDIO])


def _text(sample: Sample, role: Role) -> TextItem:
    return cast(TextItem, sample[role, Modality.TEXT])


def test_default_resource_is_frozen_and_constructs_upstream_lazy_dataset() -> None:
    resource = unist.UniST()
    dataset = resource.load()

    assert resource.split == "train"
    assert resource.revision == unist.DEFAULT_DATASET_REVISION
    assert dataset.dataset.spec.source is Source.HF
    assert dataset.dataset.spec.path == "cmots/UniST"
    assert dataset.dataset.spec.split == "train"
    assert dataset.dataset.spec.load_options == {
        "revision": unist.DEFAULT_DATASET_REVISION,
    }
    with pytest.raises(FrozenInstanceError):
        resource.split = "dev"  # type: ignore[misc]


def test_public_resource_hides_hugging_face_load_options() -> None:
    assert set(inspect.signature(unist.UniST).parameters) == {
        "split",
        "revision",
        "filter_revision",
    }
    assert not hasattr(unist, "load")


@pytest.mark.parametrize("split", ["validation", "test"])
def test_resource_selects_split_and_revision(split: str) -> None:
    dataset = unist.UniST(split=split, revision="revision-1").load()

    assert dataset.dataset.spec.split == split
    assert dataset.dataset.spec.load_options == {"revision": "revision-1"}


def test_default_parser_returns_paired_text_and_codec_tokens() -> None:
    sample = unist.UniST().load().parse_fn(_row())

    assert set(sample) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.AUDIO),
        (Role.TARGET, Modality.TEXT),
    }
    source_text = _text(sample, Role.SOURCE)
    target_text = _text(sample, Role.TARGET)
    assert source_text.views == {TextView.TEXT: "Hello."}
    assert source_text.meta == {TextMeta.LANG: Lang.EN}
    assert target_text.views == {TextView.TEXT: "你好。"}
    assert target_text.meta == {TextMeta.LANG: Lang.ZH}

    source_audio = _audio(sample, Role.SOURCE)
    target_audio = _audio(sample, Role.TARGET)
    assert torch.equal(
        source_audio.tokenizer_codes(AudioView.GLM4),
        torch.tensor([[1], [2], [3]], dtype=torch.long),
    )
    assert torch.equal(
        target_audio.tokenizer_codes(AudioView.GLM4),
        torch.tensor([[4], [5]], dtype=torch.long),
    )
    source_bicodec = source_audio.tokenizer_codes(AudioView.BICODEC)
    target_bicodec = target_audio.tokenizer_codes(AudioView.BICODEC)
    assert torch.equal(
        source_bicodec["semantic"],
        torch.tensor([[11], [12]], dtype=torch.long),
    )
    assert torch.equal(
        target_bicodec["semantic"],
        torch.tensor([[13], [14], [15]], dtype=torch.long),
    )
    assert torch.equal(source_bicodec["global"], target_bicodec["global"])


def test_first_index_access_prepares_hugging_face_source_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[Spec, Path]] = []

    def prepare(spec: Spec, cache_path: Path) -> list[dict[str, Any]]:
        calls.append((spec, cache_path))
        return [_row()]

    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path))
    monkeypatch.setattr(hf_source, "_prepare_hf", prepare)
    dataset = unist.UniST().load()

    assert calls == []
    assert _text(dataset[0], Role.TARGET).views[TextView.TEXT] == "你好。"
    assert _text(dataset[0], Role.TARGET).views[TextView.TEXT] == "你好。"
    assert len(calls) == 1
    assert calls[0][0] is dataset.dataset.spec
    assert calls[0][1].is_dir()


def test_default_filter_drops_empty_target_bicodec_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    invalid = _row()
    invalid["target_bicodec"] = []
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path))
    monkeypatch.setattr(hf_source, "_prepare_hf", lambda _spec, _cache: [_row(), invalid])

    filtered = unist.UniST().load()
    raw = unist.UniST().raw()

    assert len(filtered) == 1
    assert len(raw) == 2


@pytest.mark.parametrize("split", ["dev", "clean_test", "", 3])
def test_resource_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="UniST split"):
        unist.UniST(split=split).load()  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", " ", 3])
def test_resource_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="UniST revision"):
        unist.UniST(revision=revision).load()  # type: ignore[arg-type]
