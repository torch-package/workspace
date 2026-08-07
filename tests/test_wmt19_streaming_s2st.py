from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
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
from zhuyin.datasets.wmt19 import _wmt19_tts_store as moss_tts
from zhuyin.datasets.wmt19 import streaming_s2st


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


def test_unified_source_reports_missing_and_invalid_access(tmp_path: Path) -> None:
    missing = streaming_s2st.source(root=tmp_path, pair_limit=2).access()

    assert missing.state is streaming_s2st.AccessState.MISSING
    assert missing.layout is streaming_s2st.AccessLayout.STORE
    assert missing.sample_count is None
    with pytest.raises(streaming_s2st.MissingAccessError):
        missing.require()

    store = tmp_path / "longcat"
    store.mkdir()
    (store / ".ready").touch()
    invalid = streaming_s2st.source(root=tmp_path, pair_limit=2).access()

    assert invalid.state is streaming_s2st.AccessState.INVALID
    with pytest.raises(streaming_s2st.InvalidAccessError):
        invalid.require()


def test_unified_source_loads_ready_store_and_derives_count(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    DatasetWriter(
        tmp_path / "longcat",
        dataset_id="streaming-s2st-longcat",
        split="train",
    ).write([_sample(index, AudioView.LONGCAT) for index in range(4)])

    resource = streaming_s2st.source(root=tmp_path)
    access = resource.access()

    assert access.state is streaming_s2st.AccessState.READY
    assert access.layout is streaming_s2st.AccessLayout.STORE
    assert access.sample_count == 4
    assert resource.expected_samples == 4
    assert resource.identity.expected_samples == 4
    assert len(access.load()) == 4


def test_source_identity_is_logical_and_expected_count_can_be_resolved(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    first = streaming_s2st.source(root=tmp_path / "a", pair_limit=3)
    second = streaming_s2st.source(root=tmp_path / "b", pair_limit=3)

    assert first.identity.logical_id == second.identity.logical_id
    assert first.identity.stream_id == second.identity.stream_id
    assert first.expected_samples == 6

    monkeypatch.setattr(
        streaming_s2st.translation_seed,
        "load",
        lambda **_kwargs: _Dataset(10),
    )
    complete = streaming_s2st.source(root=tmp_path / "missing", pair_offset=1)

    assert complete.expected_samples is None
    assert complete.generation().resolve_expected_samples() == 8


def test_composed_toy_is_deterministic_and_schema_compatible(tmp_path: Path) -> None:
    resource = streaming_s2st.source(
        root=tmp_path,
        input_codec="glm4",
        codec="bicodec",
        toy_samples=2,
        toy_seed=7,
    )
    first = resource.toy().load()
    second = resource.toy().load()
    sample = first[0]
    repeated = second[0]
    source = sample[Role.SOURCE, Modality.AUDIO]
    target = sample[Role.TARGET, Modality.AUDIO]
    repeated_source = repeated[Role.SOURCE, Modality.AUDIO]

    assert isinstance(source, AudioItem)
    assert isinstance(target, AudioItem)
    assert isinstance(repeated_source, AudioItem)
    assert set(source.views) == {AudioView.GLM4, AudioView.BICODEC}
    assert set(target.views) == {AudioView.BICODEC}
    assert torch.equal(
        cast(torch.Tensor, source.views[AudioView.GLM4]),
        cast(torch.Tensor, repeated_source.views[AudioView.GLM4]),
    )
    structured = cast(dict[str, torch.Tensor], target.views[AudioView.BICODEC])
    assert structured["semantic"].shape == (4, 1)
    assert structured["global"].shape == (32, 1)


def test_generation_descriptor_exposes_command_requirements_and_placement(
    tmp_path: Path,
) -> None:
    resource = streaming_s2st.source(
        root=tmp_path,
        filter="model_v1",
        pair_offset=2,
        pair_limit=4,
    )
    generation = resource.generation()
    recipe = generation.placement_recipes[0]

    assert generation.available is True
    assert generation.entrypoint == "scripts.streaming_s2st.producer:main"
    assert generation.command == (
        str(
            Path(streaming_s2st.__file__).resolve().parents[4]
            / "jobs/streaming_s2st/producer.sh"
        ),
    )
    assert recipe.name == "isolated_4"
    assert recipe.generation_devices == 4
    assert recipe.minimum_training_devices == 1
    assert dict(recipe.stage_devices) == {
        "source_tts": 0,
        "translation": 1,
        "target_tts": 2,
        "codec": 3,
    }
    assert {requirement.stage for requirement in generation.requirements} == {
        "source_tts",
        "translation",
        "target_tts",
        "codec",
    }
    assert dict(generation.environment(recipe)) == {
        "WMT19_STREAMING_FILTER": "model_v1",
        "WMT19_STREAMING_PAIR_OFFSET": "2",
        "WMT19_STREAMING_PAIR_LIMIT": "4",
        "WMT19_STREAMING_SOURCE_TTS_DEVICE": "cuda:0",
        "WMT19_STREAMING_TRANSLATION_DEVICE": "cuda:1",
        "WMT19_STREAMING_TARGET_TTS_DEVICE": "cuda:2",
        "WMT19_STREAMING_CODEC_DEVICE": "cuda:3",
    }

    composed = streaming_s2st.source(
        root=tmp_path,
        input_codec="glm4",
        codec="bicodec",
    ).generation()
    assert composed.available is False
    with pytest.raises(NotImplementedError, match="independent codec runtimes"):
        composed.environment("isolated_4")


def test_sealed_stream_access_validates_catalog_stores_and_sidecar(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    resource = streaming_s2st.source(
        root=tmp_path,
        pair_limit=2,
        stream_id="sealed-test",
    )
    sidecar = _write_stream_snapshot(
        tmp_path,
        stream_id="sealed-test",
        sample_count=4,
        sealed=True,
    )

    access = resource.access()

    assert access.state is streaming_s2st.AccessState.READY
    assert access.layout is streaming_s2st.AccessLayout.STREAM
    assert access.sample_count == 4
    with pytest.raises(RuntimeError, match="snapshot reader"):
        access.load()

    sidecar.write_text('{"sample_index": 0, "text": "changed"}\n', encoding="utf-8")
    invalid = resource.access()
    assert invalid.state is streaming_s2st.AccessState.INVALID
    assert "digest mismatch" in invalid.detail


def test_unsealed_valid_stream_prefix_is_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset"))
    resource = streaming_s2st.source(
        root=tmp_path,
        pair_limit=2,
        stream_id="prefix-test",
    )
    _write_stream_snapshot(
        tmp_path,
        stream_id="prefix-test",
        sample_count=4,
        sealed=False,
    )

    access = resource.access()

    assert access.state is streaming_s2st.AccessState.MISSING
    assert access.layout is streaming_s2st.AccessLayout.STREAM
    assert access.sample_count == 4


def test_failed_stream_is_invalid_and_preserves_failure_evidence(
    tmp_path: Path,
) -> None:
    resource = streaming_s2st.source(
        root=tmp_path,
        pair_limit=2,
        stream_id="failed-test",
    )
    failure = tmp_path / "failed.json"
    failure.write_text(
        """{
  "schema": "speech-to-speech-stream-failure-v1",
  "stream_id": "failed-test",
  "expected_samples": 4,
  "input_codec": "longcat",
  "codec": "longcat",
  "error": "producer interrupted",
  "exit_code": 17
}
""",
        encoding="utf-8",
    )

    failed = resource.access()

    assert failed.state is streaming_s2st.AccessState.INVALID
    assert failed.layout is streaming_s2st.AccessLayout.STREAM
    assert "producer interrupted" in failed.detail
    with pytest.raises(streaming_s2st.InvalidAccessError):
        failed.require()

    failure.write_text("{}\n", encoding="utf-8")
    invalid = resource.access()

    assert invalid.state is streaming_s2st.AccessState.INVALID
    with pytest.raises(streaming_s2st.InvalidAccessError):
        invalid.require()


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


def _write_stream_snapshot(
    root: Path,
    *,
    stream_id: str,
    sample_count: int,
    sealed: bool,
) -> Path:
    snapshot = root / "snapshots" / "000000-samples"
    DatasetWriter(
        snapshot / "base",
        dataset_id=f"{stream_id}-base",
        split="train",
    ).write([_sample(index, AudioView.WAVEFORM) for index in range(sample_count)])
    DatasetWriter(
        snapshot / "longcat",
        dataset_id=f"{stream_id}-longcat",
        split="train",
    ).write([_sample(index, AudioView.LONGCAT) for index in range(sample_count)])
    sidecar = snapshot / "translation_references.jsonl"
    reference_data = "".join(
        json.dumps(
            {"sample_index": index, "text": f"reference {index}"},
            ensure_ascii=True,
            sort_keys=True,
        )
        + "\n"
        for index in range(sample_count)
    ).encode("utf-8")
    sidecar.write_bytes(reference_data)
    manifest = {
        "schema": "speech-to-speech-stream-snapshot-v2",
        "stream_id": stream_id,
        "expected_samples": sample_count,
        "input_codec": "longcat",
        "codec": "longcat",
        "sequence": 0,
        "snapshot_id": "samples",
        "sample_indices": list(range(sample_count)),
        "sample_count": sample_count,
        "translation_references": {
            "schema": "speech-to-speech-translation-references-v1",
            "file": "translation_references.jsonl",
            "sha256": hashlib.sha256(reference_data).hexdigest(),
        },
    }
    manifest_path = snapshot / "snapshot.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if sealed:
        identity = [
            {
                "sequence": 0,
                "snapshot_id": "samples",
                "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "sample_count": sample_count,
            }
        ]
        catalog_sha256 = hashlib.sha256(
            json.dumps(
                identity,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        (root / "sealed.json").write_text(
            json.dumps(
                {
                    "schema": "speech-to-speech-stream-seal-v1",
                    "stream_id": stream_id,
                    "expected_samples": sample_count,
                    "input_codec": "longcat",
                    "codec": "longcat",
                    "snapshot_count": 1,
                    "sample_count": sample_count,
                    "catalog_sha256": catalog_sha256,
                },
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
    return sidecar
