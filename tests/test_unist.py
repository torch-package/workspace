from __future__ import annotations

import inspect
import io
import json
import tarfile
import zipfile
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from urllib.error import URLError

import pytest
import torch
from anydataset import Lang, Source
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
from datasets import Dataset

from zhuyin.datasets import _unist_filter, unist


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


@pytest.mark.parametrize(
    "field",
    [
        "source_glm",
        "target_glm",
        "source_bicodec",
        "target_bicodec",
        "bicodec_global",
        "transcription",
        "translation",
        "src_lang",
        "tgt_lang",
    ],
)
def test_final_filter_requires_each_unist_field(field: str) -> None:
    missing = _row()
    missing.pop(field)
    assert not _unist_filter.all_fields_nonempty(missing)

    empty = _row()
    empty[field] = ""
    assert not _unist_filter.all_fields_nonempty(empty)

    valid = _row()
    assert _unist_filter.all_fields_nonempty(valid)


def _audio(sample: Sample, role: Role) -> AudioItem:
    return cast(AudioItem, sample[role, Modality.AUDIO])


def _text(sample: Sample, role: Role) -> TextItem:
    return cast(TextItem, sample[role, Modality.TEXT])


def test_default_resource_is_frozen_and_exposes_only_published_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resource = unist.UniST()
    marker = object()
    monkeypatch.setattr(
        "zhuyin.datasets._unist_filter.open_published",
        lambda **_kwargs: marker,
    )

    assert resource.split == "train"
    assert resource.revision == unist.DEFAULT_DATASET_REVISION
    assert resource.load() is marker
    assert not hasattr(resource, "raw")
    assert not hasattr(resource, "filter")
    with pytest.raises(FrozenInstanceError):
        resource.split = "dev"  # type: ignore[misc]


def test_public_resource_hides_hugging_face_load_options() -> None:
    assert set(inspect.signature(unist.UniST).parameters) == {"split", "revision"}
    assert not hasattr(unist, "load")


@pytest.mark.parametrize("split", ["validation", "test"])
def test_resource_selects_split_and_revision(
    split: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, str]] = []
    monkeypatch.setattr(
        "zhuyin.datasets._unist_filter.open_published",
        lambda **kwargs: calls.append(kwargs),
    )

    unist.UniST(split=split, revision="revision-1").load()

    assert calls == [{"split": split, "revision": "revision-1"}]


def test_default_parser_returns_paired_text_and_codec_tokens() -> None:
    dataset = unist._dataset(
        split="train",
        revision=unist.DEFAULT_DATASET_REVISION,
        parsed=True,
    )
    sample = dataset.parse_fn(_row())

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


def test_missing_published_filter_fails_without_online_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setattr(hf_source, "_prepare_hf", lambda _spec, _cache: [_row()])
    def fail_download(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("Unable to download test asset")

    monkeypatch.setattr(_unist_filter, "_download_release_asset", fail_download)

    with pytest.raises((FileNotFoundError, RuntimeError), match="(published filter is missing|published assets are missing|Unable to download)"):
        unist.UniST().load()


def test_release_archive_materializes_without_source_checkout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    revision = unist.DEFAULT_DATASET_REVISION
    archive_root = tmp_path / "archive"
    split_root = archive_root / "e0691e81bcd09002" / "train"
    split_root.mkdir(parents=True)
    split_manifest = {
        "format_version": 1,
        "filter_revision": _unist_filter.UNIST_FILTER_REVISION,
        "split": "train",
        "revision": revision,
        "source_spec_id": "fake-unist",
        "total_count": 1,
        "accepted_count": 1,
        "index_dtype": "uint32-le",
    }
    manifest_path = split_root / "manifest.json"
    index_path = split_root / "indices.u32"
    manifest_path.write_text(json.dumps(split_manifest), encoding="utf-8")
    index_path.write_bytes(b"\x00\x00\x00\x00")
    top_manifest = {
        "format_version": 1,
        "asset": "unist-filter-selection",
        "filter_revision": _unist_filter.UNIST_FILTER_REVISION,
        "source_revision": revision,
        "splits": {
            "train": {
                "manifest": _unist_filter._asset_file(
                    manifest_path, "e0691e81bcd09002/train/manifest.json"
                ).as_dict(),
                "index": _unist_filter._asset_file(
                    index_path, "e0691e81bcd09002/train/indices.u32"
                ).as_dict(),
            }
        },
    }
    top_manifest_path = archive_root / "manifest.json"
    top_manifest_path.write_text(json.dumps(top_manifest), encoding="utf-8")
    payload = tmp_path / "payload.tar.xz"
    with tarfile.open(payload, "w:xz") as output:
        output.add(top_manifest_path, arcname="manifest.json")
        output.add(manifest_path, arcname="e0691e81bcd09002/train/manifest.json")
        output.add(index_path, arcname="e0691e81bcd09002/train/indices.u32")
    archive = tmp_path / "unist-release.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as output:
        output.write(payload, arcname="unist-filter-all-fields-nonempty-v2.tar.xz")
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setattr(_unist_filter, "_release_url", lambda: archive.as_uri())

    _unist_filter.ensure_published(split="train", revision=revision)
    canonical = (
        tmp_path
        / "static"
        / "datasets"
        / "unist"
        / _unist_filter.UNIST_FILTER_REVISION
        / "e0691e81bcd09002"
        / "train"
    )
    assert (canonical / "manifest.json").read_bytes() == manifest_path.read_bytes()
    assert (canonical / "indices.u32").read_bytes() == index_path.read_bytes()


class _BytesResponse(io.BytesIO):
    def __enter__(self) -> _BytesResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def test_private_release_resolves_named_asset_with_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[Any] = []
    monkeypatch.setenv("GH_TOKEN", "release-token")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(
        _unist_filter,
        "_release_url",
        lambda: "https://github.com/torch-package/workspace/releases/download/asset.zip",
    )
    monkeypatch.setattr(
        _unist_filter,
        "_release_api_url",
        lambda: "https://api.github.test/releases/tag",
    )

    def open_api(request: Any, *, timeout: float) -> _BytesResponse:
        assert timeout == 120
        requests.append(request)
        return _BytesResponse(
            json.dumps(
                {
                    "tag_name": _unist_filter.UNIST_RELEASE_TAG,
                    "assets": [
                        {
                            "name": "other.zip",
                            "url": "https://api.github.test/assets/other",
                        },
                        {
                            "name": _unist_filter.UNIST_RELEASE_ASSET,
                            "url": "https://api.github.test/assets/unist",
                        },
                    ],
                }
            ).encode()
        )

    monkeypatch.setattr(_unist_filter, "urlopen", open_api)

    assert _unist_filter._release_asset_url() == "https://api.github.test/assets/unist"
    assert requests[0].full_url == "https://api.github.test/releases/tag"
    assert requests[0].headers["Authorization"] == "Bearer release-token"
    assert requests[0].headers["Accept"] == "application/vnd.github+json"


def test_private_release_without_token_explains_auth_requirement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(
        _unist_filter,
        "_release_url",
        lambda: "https://github.com/torch-package/workspace/releases/download/asset.zip",
    )
    monkeypatch.setattr(
        _unist_filter,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(URLError("private release")),
    )

    with pytest.raises(RuntimeError, match="GH_TOKEN or GITHUB_TOKEN"):
        _unist_filter._release_asset_url()


def test_published_filter_supports_len_and_random_access_without_predicate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    invalid = _row()
    invalid["target_bicodec"] = []
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setattr(hf_source, "_prepare_hf", lambda _spec, _cache: [_row(), invalid])

    manifest = _unist_filter.publish(
        split="train",
        revision=unist.DEFAULT_DATASET_REVISION,
    )
    assert manifest.total_count == 2
    assert manifest.accepted_count == 1

    def fail_if_called(_row: object) -> bool:
        raise AssertionError("training must not run the UniST filter predicate")

    monkeypatch.setattr(_unist_filter, "all_fields_nonempty", fail_if_called)
    filtered = cast(_unist_filter.PublishedSelection, unist.UniST().load())

    assert len(filtered) == 1
    assert _text(filtered[0], Role.TARGET).views[TextView.TEXT] == "你好。"
    assert filtered.global_index(0) == 0
    assert filtered.dataset.spec.source is Source.HF
    with pytest.raises(TypeError):
        filtered["0"]  # type: ignore[index]
    with pytest.raises(IndexError):
        filtered[1]
    filtered.close()
    with pytest.raises(RuntimeError, match="closed"):
        len(filtered)


class _BatchSource:
    def __init__(self, dataset: Dataset) -> None:
        self._dataset = dataset
        self.column_names = dataset.column_names
        self.selected_columns: tuple[str, ...] | None = None

    def select_columns(self, columns: list[str]) -> Dataset:
        self.selected_columns = tuple(columns)
        return self._dataset.select_columns(columns)

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> Any:
        raise AssertionError(f"batch filtering must not index raw row {index}")


@pytest.mark.parametrize(
    "field",
    [
        "source_glm",
        "target_glm",
        "source_bicodec",
        "target_bicodec",
        "bicodec_global",
        "transcription",
        "translation",
        "src_lang",
        "tgt_lang",
    ],
)
def test_publish_batch_path_requires_each_field(
    field: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    valid = _row()
    invalid = _row()
    sidecar_fields = _unist_filter._TOKEN_FIELDS[:-1]
    for token_field in sidecar_fields:
        valid[f"{token_field}_len"] = len(valid[token_field])
        invalid[f"{token_field}_len"] = len(invalid[token_field])
    if field in sidecar_fields:
        invalid[f"{field}_len"] = 0
    elif field == "bicodec_global":
        invalid[field] = []
    else:
        invalid[field] = ""

    source = _BatchSource(Dataset.from_list([valid, invalid]))
    prepared = SimpleNamespace(
        dataset=source,
        spec=SimpleNamespace(id="fake-unist-batch"),
        close=lambda: None,
    )
    monkeypatch.setenv("STATIC_HOME", str(tmp_path))
    monkeypatch.setattr(_unist_filter, "_dataset", lambda **_kwargs: prepared)

    manifest = _unist_filter.publish(
        split="train",
        revision=unist.DEFAULT_DATASET_REVISION,
    )

    assert manifest.total_count == 2
    assert manifest.accepted_count == 1
    assert source.selected_columns == (
        "source_glm_len",
        "target_glm_len",
        "source_bicodec_len",
        "target_bicodec_len",
        "bicodec_global",
        "transcription",
        "translation",
        "src_lang",
        "tgt_lang",
    )


def test_published_filter_supports_empty_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    invalid = _row()
    invalid["target_bicodec"] = []
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path))
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setattr(hf_source, "_prepare_hf", lambda _spec, _cache: [invalid])

    manifest = _unist_filter.publish(
        split="validation",
        revision=unist.DEFAULT_DATASET_REVISION,
    )
    assert manifest.accepted_count == 0
    index_path = _unist_filter._root(
        "validation",
        unist.DEFAULT_DATASET_REVISION,
    ) / "indices.u32"
    index_path.write_bytes(b"\x00\x00\x00\x00")
    with pytest.raises(ValueError, match="index file size"):
        unist.UniST(split="validation").load()
    index_path.write_bytes(b"")

    filtered = cast(
        _unist_filter.PublishedSelection,
        unist.UniST(split="validation").load(),
    )
    assert len(filtered) == 0
    with pytest.raises(IndexError):
        filtered[0]
    filtered.close()


def test_missing_selection_is_downloaded_and_verified(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    revision = unist.DEFAULT_DATASET_REVISION
    static = tmp_path / "static"
    root = static / "datasets" / "unist" / _unist_filter.UNIST_FILTER_REVISION
    split_root = root / "e0691e81bcd09002" / "train"
    remote = tmp_path / "remote"
    remote_split = remote / "e0691e81bcd09002" / "train"
    remote_split.mkdir(parents=True)
    split_manifest = {
        "format_version": 1,
        "filter_revision": _unist_filter.UNIST_FILTER_REVISION,
        "split": "train",
        "revision": revision,
        "source_spec_id": "fake-unist",
        "total_count": 1,
        "accepted_count": 1,
        "index_dtype": "uint32-le",
    }
    (remote_split / "manifest.json").write_text(
        json.dumps(split_manifest), encoding="utf-8"
    )
    (remote_split / "indices.u32").write_bytes(b"\x00\x00\x00\x00")
    asset = {
        "format_version": 1,
        "asset": "unist-filter-selection",
        "filter_revision": _unist_filter.UNIST_FILTER_REVISION,
        "source_revision": revision,
        "splits": {
            "train": {
                "manifest": _unist_filter._asset_file(
                    remote_split / "manifest.json",
                    "e0691e81bcd09002/train/manifest.json",
                ).as_dict(),
                "index": _unist_filter._asset_file(
                    remote_split / "indices.u32",
                    "e0691e81bcd09002/train/indices.u32",
                ).as_dict(),
            }
        },
    }
    remote_manifest = remote / "manifest.json"
    remote_manifest.write_text(json.dumps(asset), encoding="utf-8")
    files = {
        "manifest.json": remote_manifest,
        "e0691e81bcd09002/train/manifest.json": remote_split / "manifest.json",
        "e0691e81bcd09002/train/indices.u32": remote_split / "indices.u32",
    }

    def download(*, destination_root: Path, revision: str) -> None:
        assert revision == unist.DEFAULT_DATASET_REVISION
        for filename, source in files.items():
            destination = destination_root / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())

    monkeypatch.setenv("STATIC_HOME", str(static))
    monkeypatch.setattr(_unist_filter, "_download_release_asset", download)
    _unist_filter.ensure_published(split="train", revision=revision)
    assert (split_root / "indices.u32").read_bytes() == b"\x00\x00\x00\x00"

    (split_root / "indices.u32").write_bytes(b"bad")
    with pytest.raises(ValueError, match="failed integrity"):
        _unist_filter.ensure_published(split="train", revision=revision)


def test_published_filter_rejects_path_traversal_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path))

    with pytest.raises(ValueError, match="UniST split"):
        _unist_filter.read_manifest(split="../outside", revision=unist.DEFAULT_DATASET_REVISION)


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
