from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch
from anydataset.dataset import MapStyleABC
from anydataset.store import DatasetWriter
from anydataset.types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
)

from scripts.streaming_s2st import codec_view
from zhuyin.datasets.wmt19 import moss_tts, streaming_s2st


class _Dataset(MapStyleABC):
    def __init__(self, count: int) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int):
        if index < 0 or index >= self.count:
            raise IndexError(index)
        return {}


class _View:
    def __init__(self, dataset: MapStyleABC) -> None:
        self.dataset = dataset
        self.filters: list[object] = []

    def filter(self, value: object) -> _View:
        self.filters.append(value)
        return self

    def load(self) -> MapStyleABC:
        return self.dataset


def test_resource_uses_independent_default_root(monkeypatch) -> None:
    monkeypatch.setenv("STATIC_HOME", "/data/static")

    assert streaming_s2st.dataset_root() == Path(
        "/data/static/datasets/streaming_s2st"
    )


def test_codec_view_loads_complete_bidirectional_store(monkeypatch) -> None:
    dataset = _Dataset(6)
    view = _View(dataset)
    calls: list[dict[str, object]] = []

    def codec(value: object, **kwargs: object) -> _View:
        calls.append({"codec": value, **kwargs})
        return view

    monkeypatch.setattr(moss_tts, "codec", codec)

    loaded = streaming_s2st.codec(
        "longcat",
        root="/data/synthetic",
        split="dev",
    ).load()

    assert loaded is dataset
    assert len(loaded) == 6
    assert view.filters == [None]
    assert calls == [
        {
            "codec": "longcat",
            "root": Path("/data/synthetic"),
            "split": "dev",
        }
    ]


def test_codec_materializer_uses_pair_schema_without_expanding(monkeypatch, tmp_path) -> None:
    source = _Dataset(4)
    materializer = SimpleNamespace(write=lambda **_kwargs: None)
    created: list[dict[str, Any]] = []

    def build_materializer(output: Path, **kwargs: Any):
        created.append({"output": output, **kwargs})
        return materializer

    monkeypatch.setattr(codec_view, "ViewMaterializer", build_materializer)
    monkeypatch.setattr(codec_view, "is_ready_store", lambda _path: False)
    monkeypatch.setattr(codec_view.WaveformFactory, "__call__", lambda _self: source)
    monkeypatch.setattr(
        codec_view,
        "read_store_manifest",
        lambda _path: SimpleNamespace(
            dataset_id="synthetic",
            split="train",
            sample_count=4,
            provenance={},
        ),
    )
    config = codec_view.CodecViewConfig(
        root=tmp_path,
        split="train",
        devices="cpu",
        max_shard_samples=100,
        batch_size=1,
        num_workers=0,
        read_prefetch=None,
        write_workers=1,
        write_prefetch=None,
        input_id="seed-v1",
        provider_id="longcat-v1",
    )

    result = codec_view.prepare_codec_view(config)

    assert result["sample_count"] == len(source)
    assert created[0]["output"] == tmp_path / "longcat"
    assert created[0]["keep_schema"] == codec_view.pair_text_schema()


def test_ready_codec_view_rejects_sample_count_mismatch(monkeypatch, tmp_path) -> None:
    manifests = {
        tmp_path / "base": SimpleNamespace(sample_count=4),
        tmp_path / "longcat": SimpleNamespace(sample_count=3),
    }
    monkeypatch.setattr(codec_view, "is_ready_store", lambda _path: True)
    monkeypatch.setattr(
        codec_view,
        "read_store_manifest",
        lambda path: manifests[path],
    )
    monkeypatch.setattr(
        codec_view,
        "ready_stage",
        lambda _name, _path: {
            "name": "longcat",
            "path": str(tmp_path / "longcat"),
            "reused": True,
            "seconds": None,
            "sample_count": 3,
        },
    )
    config = codec_view.CodecViewConfig(
        root=tmp_path,
        split="train",
        devices="cpu",
        max_shard_samples=100,
        batch_size=1,
        num_workers=0,
        read_prefetch=None,
        write_workers=1,
        write_prefetch=None,
        input_id="seed-v1",
        provider_id="longcat-v1",
    )

    try:
        codec_view.prepare_codec_view(config)
    except RuntimeError as error:
        assert "4 -> 3" in str(error)
    else:
        raise AssertionError("mismatched ready codec store was accepted")


def test_published_base_and_codec_stores_keep_bidirectional_length(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    base = tmp_path / "base"
    codec = tmp_path / "longcat"
    DatasetWriter(base, dataset_id="streaming_s2st_base", split="train").write(
        [_sample(index, AudioView.WAVEFORM) for index in range(4)]
    )
    DatasetWriter(codec, dataset_id="streaming_s2st_longcat", split="train").write(
        [_sample(index, AudioView.LONGCAT) for index in range(4)]
    )

    waveforms = streaming_s2st.waveform(root=tmp_path).load()
    codes = streaming_s2st.codec("longcat", root=tmp_path).load()

    assert len(waveforms) == 4
    assert len(codes) == 4
    assert waveforms[0][Role.SOURCE, Modality.TEXT].views[TextView.TEXT] == "source 0"
    assert codes[3][Role.TARGET, Modality.TEXT].views[TextView.TEXT] == "target 3"


def test_waveform_factory_loads_streaming_resource(monkeypatch, tmp_path) -> None:
    dataset = _Dataset(2)
    view = SimpleNamespace(load=lambda: dataset)
    calls: list[tuple[Path, str]] = []

    def waveform(*, root: Path, split: str):
        calls.append((root, split))
        return view

    monkeypatch.setattr(streaming_s2st, "waveform", waveform)

    loaded = codec_view.WaveformFactory(tmp_path, "dev")()

    assert cast(object, loaded) is dataset
    assert calls == [(tmp_path, "dev")]


def _sample(index: int, view: AudioView):
    if view is AudioView.WAVEFORM:
        audio_value: object = (torch.zeros(1, 8), 16_000)
    else:
        audio_value = torch.tensor([[index, index + 1]], dtype=torch.long)
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: f"source {index}"},
            meta={TextMeta.LANG: Lang.ZH},
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: f"target {index}"},
            meta={TextMeta.LANG: Lang.EN},
        ),
        (Role.SOURCE, Modality.AUDIO): AudioItem(views={view: audio_value}),
        (Role.TARGET, Modality.AUDIO): AudioItem(views={view: audio_value}),
    }
