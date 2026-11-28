from __future__ import annotations

import inspect
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import pytest
from anydataset import AnyDataset, Lang, Source, Spec
from anydataset.dataset import MapStyleABC, SampleIdentity
from anydataset.dataset.source import huggingface as hf_source
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
    TextView,
)

from zhuyin import env
from zhuyin.datasets import covost2
from zhuyin.datasets._tokenization import TokenizedView


def _row() -> dict[str, Any]:
    return {
        "audio": {"array": [0.0, 0.25], "sampling_rate": 16_000},
        "client_id": "speaker-7",
        "file": "clip.mp3",
        "sentence": "你好",
        "translation": "Hello",
        "id": "sample-1",
    }


def _audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.SOURCE, Modality.AUDIO])


def _text(sample: Sample, role: Role) -> TextItem:
    return cast(TextItem, sample[role, Modality.TEXT])


def test_default_resource_is_frozen_and_constructs_pinned_lazy_dataset() -> None:
    resource = covost2.CoVoST2()
    dataset = resource.load()

    assert resource.split == "validation"
    assert resource.source_lang is Lang.ZH
    assert resource.target_lang is Lang.EN
    assert resource.revision == covost2.DEFAULT_DATASET_REVISION
    assert isinstance(dataset, AnyDataset)
    assert dataset.spec.source is Source.HF
    assert dataset.spec.path == "fixie-ai/covost2"
    assert dataset.spec.split == "validation"
    assert dataset.spec.load_options == {
        "config_name": "zh-CN_en",
        "revision": covost2.DEFAULT_DATASET_REVISION,
    }
    with pytest.raises(FrozenInstanceError):
        resource.split = "test"  # type: ignore[misc]


def test_public_resource_does_not_expose_hugging_face_load_options() -> None:
    assert set(inspect.signature(covost2.CoVoST2).parameters) == {
        "split",
        "source_lang",
        "target_lang",
        "revision",
        "hotwords_table",
    }
    assert not hasattr(covost2, "load")


def test_default_parser_returns_canonical_s2tt_sample_with_duration() -> None:
    sample = covost2.CoVoST2().load().parse_fn(_row())

    assert set(sample) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.TEXT),
    }
    audio = _audio(sample)
    source = _text(sample, Role.SOURCE)
    target = _text(sample, Role.TARGET)
    assert audio.views[AudioView.WAVEFORM] == ([0.0, 0.25], 16_000)
    assert audio.meta == {
        AudioMeta.DURATION: 2 / 16_000,
        AudioMeta.SPEAKER_ID: "speaker-7",
    }
    assert source.views[TextView.TEXT] == "你好"
    assert source.meta[TextMeta.LANG] is Lang.ZH
    assert target.views[TextView.TEXT] == "Hello"
    assert target.meta[TextMeta.LANG] is Lang.EN


def test_resource_normalizes_reverse_language_pair() -> None:
    dataset = covost2.CoVoST2(source_lang="EN", target_lang="zh_CN").load()
    sample = dataset.parse_fn(_row())

    assert dataset.spec.load_options["config_name"] == "en_zh-CN"
    assert _text(sample, Role.SOURCE).meta[TextMeta.LANG] is Lang.EN
    assert _text(sample, Role.TARGET).meta[TextMeta.LANG] is Lang.ZH


def test_resource_normalizes_regional_covost_language() -> None:
    dataset = covost2.CoVoST2(source_lang=Lang.SV, target_lang=Lang.EN).load()

    assert dataset.spec.load_options["config_name"] == "sv-SE_en"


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
    dataset = covost2.CoVoST2().load()

    assert calls == []
    assert _text(dataset[0], Role.TARGET).views[TextView.TEXT] == "Hello"
    assert _text(dataset[0], Role.TARGET).views[TextView.TEXT] == "Hello"
    assert len(calls) == 1
    assert calls[0][0] is dataset.spec
    assert calls[0][1].is_dir()


def test_resource_rejects_nonexistent_language_pair() -> None:
    with pytest.raises(ValueError, match="unsupported CoVoST2 language pair"):
        covost2.CoVoST2(source_lang=Lang.ZH, target_lang=Lang.DE).load()


def test_resource_rejects_upstream_language_missing_from_canonical_lang() -> None:
    with pytest.raises(ValueError, match="cannot be represented"):
        covost2.CoVoST2(source_lang="cy", target_lang=Lang.EN).load()


@pytest.mark.parametrize("split", ["dev", "", 3])
def test_resource_rejects_invalid_split(split: object) -> None:
    error = TypeError if not isinstance(split, str) else ValueError
    with pytest.raises(error, match="CoVoST2 split"):
        covost2.CoVoST2(split=split).load()  # type: ignore[arg-type]


@pytest.mark.parametrize("revision", ["", "   ", 3])
def test_resource_rejects_invalid_revision(revision: object) -> None:
    error = TypeError if not isinstance(revision, str) else ValueError
    with pytest.raises(error, match="CoVoST2 revision"):
        covost2.CoVoST2(revision=revision).load()  # type: ignore[arg-type]


def test_tokenize_binds_s2tt_keep_schema_under_covost2_tokenized_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path))
    resource = covost2.CoVoST2(split="test")
    view = resource.tokenize("bicodec")

    assert isinstance(view, TokenizedView)
    assert resource.config_name == "zh-CN_en"
    binding = view._binding()
    assert binding.output_dir == (
        tmp_path / "datasets" / "covost2_tokenized" / "bicodec" / "zh-CN_en" / "test"
    )
    # Staging is declared on the scratch side, so it follows the asset
    # declaration instead of the published root's home.
    assert binding.staging_dir == (
        env.asset_root("covost2/tokenized/staging") / "bicodec" / "zh-CN_en" / "test"
    )
    assert binding.dataset_id == "zh-CN_en-test"
    assert binding.split == "test"
    assert set(binding.keep_schema or ()) == {
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.TEXT),
    }
    assert binding.schema is not None
    assert set(binding.schema) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.SOURCE, Modality.TEXT),
        (Role.TARGET, Modality.TEXT),
    }
    assert AudioView.BICODEC in binding.schema[Role.SOURCE, Modality.AUDIO].views


class _TokenStore(MapStyleABC, SampleIdentity):
    """Tokenized-store stand-in with stable ``spec:...:<row>`` identities."""

    def __init__(self) -> None:
        self.close_count = 0

    def __len__(self) -> int:
        return 3

    def sample_id(self, index: int) -> str:
        return f"spec:dfee49854e9308ce:{index}"

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.SOURCE, Modality.AUDIO): cast(AudioItem, object()),
            (Role.SOURCE, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"Tesla spoke in {index}."},
                meta={TextMeta.LANG: Lang.EN},
            ),
            (Role.TARGET, Modality.TEXT): TextItem(
                views={TextView.TEXT: f"特斯拉汽车出现在 {index}。"},
                meta={TextMeta.LANG: Lang.ZH},
            ),
        }

    def close(self) -> None:
        self.close_count += 1


class _AnonymousStore(MapStyleABC):
    """Store stand-in without sample identity."""

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> Sample:
        return {}


class _TokenView:
    """Tokenized-view stand-in that opens one shared store."""

    def __init__(self, store: MapStyleABC) -> None:
        self._store = store
        self.loads = 0

    def load(self) -> MapStyleABC:
        self.loads += 1
        return self._store

    @property
    def output_dir(self) -> Path:
        return Path("/fake/covost2_tokenized/longcat/en_zh-CN/train")

    @property
    def input_id(self) -> str:
        return "spec:dfee49854e9308ce"


def _table(path: Path, *records: dict[str, Any]) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


_POOL = {"source_term": "Padua", "target_term": "帕多瓦"}
_GLOSS = {"source_term": "Tesla", "target_term": "特斯拉汽车"}


def test_tokenize_with_hotwords_requires_a_table() -> None:
    with pytest.raises(ValueError, match="requires hotwords_table"):
        covost2.CoVoST2().tokenize_with_hotwords("longcat")


def test_hotword_view_mounts_gloss_and_pool_read_time(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    store = _TokenStore()
    view = _TokenView(store)
    monkeypatch.setattr(
        covost2.CoVoST2,
        "tokenize",
        lambda self, tokenizer, *, root=None: view,
    )
    table = _table(
        tmp_path / "hotwords_table_train.jsonl",
        {"sample_id": "spec:dfee49854e9308ce:1", "gloss": [_GLOSS], "pool": [_POOL]},
        {"sample_id": "spec:dfee49854e9308ce:2", "gloss": [], "pool": [_POOL]},
    )
    resource = covost2.CoVoST2(
        split="train", source_lang="en", target_lang="zh-CN", hotwords_table=table
    )

    hotwords = resource.tokenize_with_hotwords("longcat")

    assert isinstance(hotwords, covost2._HotwordView)
    assert isinstance(hotwords, MapStyleABC)
    assert hotwords.output_dir == view.output_dir
    assert hotwords.input_id == view.input_id
    # The tokenized store still opens lazily.
    assert view.loads == 0

    annotated = _text(hotwords[1], Role.SOURCE)
    assert annotated.hotwords() == (_GLOSS,)
    assert annotated.hotword_pool() == (_POOL,)
    assert annotated.text() == "Tesla spoke in 1."
    assert _text(hotwords[1], Role.TARGET).hotwords() is None
    # Rows outside the table carry nothing; an empty gloss leaves only the pool.
    assert _text(hotwords[0], Role.SOURCE).hotwords() is None
    assert _text(hotwords[0], Role.SOURCE).hotword_pool() is None
    pool_only = _text(hotwords[2], Role.SOURCE)
    assert pool_only.hotwords() is None
    assert pool_only.hotword_pool() == (_POOL,)
    # The base store is opened once and never rewritten.
    assert view.loads == 1
    assert _text(store[1], Role.SOURCE).hotwords() is None
    assert hotwords.sample_id(-1) == "spec:dfee49854e9308ce:2"
    with pytest.raises(IndexError):
        hotwords[3]

    hotwords.close()

    assert store.close_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        hotwords[0]


def test_hotword_view_batch_access_annotates_every_row(tmp_path: Path) -> None:
    table = _table(
        tmp_path / "hotwords.jsonl",
        {"sample_id": "spec:dfee49854e9308ce:0", "gloss": [_GLOSS]},
    )
    hotwords = covost2._HotwordView(_TokenView(_TokenStore()), covost2._load_hotword_table(table))

    rows = hotwords.__getitems__([2, 0])

    assert len(hotwords) == 3
    assert _text(rows[0], Role.SOURCE).hotwords() is None
    assert _text(rows[1], Role.SOURCE).hotwords() == (_GLOSS,)
    assert hotwords.sample_ids([0, 2]) == (
        "spec:dfee49854e9308ce:0",
        "spec:dfee49854e9308ce:2",
    )


def test_hotword_view_requires_store_sample_identity() -> None:
    hotwords = covost2._HotwordView(_TokenView(_AnonymousStore()), {})

    with pytest.raises(TypeError, match="sample identity"):
        hotwords[0]


@pytest.mark.parametrize(
    ("record", "error", "match"),
    [
        ({"gloss": []}, ValueError, "sample_id"),
        ({"sample_id": "a", "gloss": "Tesla"}, TypeError, "list of term pairs"),
        ({"sample_id": "a", "gloss": ["Tesla"]}, TypeError, "JSON objects"),
        ({"sample_id": "a", "pool": [{"source_term": "Tesla"}]}, ValueError, "source_term"),
        ({"sample_id": "a", "pool": 3}, TypeError, "list of term pairs"),
    ],
)
def test_load_hotword_table_rejects_malformed_rows(
    tmp_path: Path,
    record: dict[str, Any],
    error: type[Exception],
    match: str,
) -> None:
    path = _table(tmp_path / "hotwords.jsonl", record)

    with pytest.raises(error, match=match):
        covost2._load_hotword_table(path)


def test_load_hotword_table_rejects_duplicates_and_invalid_json(tmp_path: Path) -> None:
    row = {"sample_id": "spec:a:0", "gloss": []}
    path = _table(tmp_path / "hotwords.jsonl", row, row)

    with pytest.raises(ValueError, match="duplicate hotword table sample_id"):
        covost2._load_hotword_table(path)
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        covost2._load_hotword_table(path)
    with pytest.raises(TypeError, match="filesystem path"):
        covost2._load_hotword_table(3)  # type: ignore[arg-type]


def test_load_hotword_table_skips_blank_lines_and_freezes_entries(tmp_path: Path) -> None:
    path = tmp_path / "hotwords.jsonl"
    record = {"sample_id": "spec:a:0", "gloss": [_GLOSS]}
    path.write_text("\n" + json.dumps(record) + "\n\n", encoding="utf-8")

    table = covost2._load_hotword_table(path)

    assert set(table) == {"spec:a:0"}
    assert table["spec:a:0"].gloss == (_GLOSS,)
    with pytest.raises(TypeError):
        table["spec:a:0"].gloss[0]["source_term"] = "x"  # type: ignore[index, union-attr]
