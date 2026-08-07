from __future__ import annotations

import os
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import anydataset.store.reader as store_reader
import pytest
import torch
from anydataset.store import DatasetWriter
from anydataset.store.manifest.io import read_view_manifest
from anydataset.store.paths import view_shard_path
from anydataset.store.payload.files import files_dir
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Source,
)

from zhuyin import env
from zhuyin.datasets.wmt19 import _wmt19_tts_store as module


class BuiltDataset:
    def __init__(
        self,
        spec: Any,
        parse_fn: Any = None,
        transforms: Any = None,
    ) -> None:
        self.spec = spec
        self.parse_fn = parse_fn
        self.transforms = transforms
        self.merged: BuiltDataset | None = None

    def merge(self, dataset: BuiltDataset) -> BuiltDataset:
        self.merged = dataset
        return self

    @classmethod
    def from_store(
        cls,
        path: Path,
        *,
        split: str,
        transforms: Any = None,
        views: Any = None,
        file_mode: str = "path",
    ) -> BuiltDataset:
        return cls(
            SimpleNamespace(
                source=Source.STORE,
                path=str(path),
                split=split,
                load_options={"file_mode": file_mode},
            ),
            transforms=transforms,
        )


def _built(dataset: Any) -> BuiltDataset:
    return cast(BuiltDataset, dataset)


def test_wmt19_tts_uses_explicit_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(module.waveform(root="/data/wmt19", split="dev").filter(None).load())

    assert dataset.spec.source == Source.STORE
    assert dataset.spec.path == "/data/wmt19/base"
    assert dataset.spec.split == "dev"
    assert dataset.spec.load_options == {"file_mode": "bytes"}


def test_waveform_transform_decodes_flac_file_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[bytes, str | None, bool]] = []

    def load(source: Any, *, format: str | None, channels_first: bool):
        calls.append((source.read(), format, channels_first))
        return torch.tensor([[0.25, -0.5]]), 16_000

    monkeypatch.setattr(module, "torchaudio", SimpleNamespace(load=load))
    item = AudioItem(
        views={AudioView.FILE: FileBytes(b"encoded-flac", ".flac")},
        meta={AudioMeta.SPEAKER_ID: "speaker"},
    )

    decoded = module._waveform_item(item)

    assert calls == [(b"encoded-flac", "flac", True)]
    assert AudioView.FILE not in decoded.views
    waveform, sample_rate = decoded.views[AudioView.WAVEFORM]
    assert torch.equal(waveform, torch.tensor([[0.25, -0.5]]))
    assert sample_rate == 16_000
    assert decoded.meta == item.meta


def test_waveform_transform_rejects_wrong_file_suffix() -> None:
    item = AudioItem(views={AudioView.FILE: FileBytes(b"audio", ".ogg")})

    with pytest.raises(ValueError, match="expects .flac"):
        module._waveform_item(item)


def test_waveform_transform_keeps_legacy_waveform_item() -> None:
    item = AudioItem(
        views={AudioView.WAVEFORM: (torch.tensor([[1.0]]), 16_000)},
    )

    assert module._waveform_item(item) is item


def test_waveform_transform_rejects_ambiguous_file_and_waveform() -> None:
    item = AudioItem(
        views={
            AudioView.FILE: FileBytes(b"audio", ".flac"),
            AudioView.WAVEFORM: (torch.tensor([[1.0]]), 16_000),
        },
    )

    with pytest.raises(ValueError, match="both file and waveform"):
        module._waveform_item(item)


def test_waveform_loader_round_trips_flac_bytes_without_file_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "wmt19_tts"
    store = root / "base"
    audio_views = tuple(
        (role, Modality.AUDIO, AudioView.FILE)
        for role in (Role.SOURCE, Role.TARGET)
    )
    samples = [
        {
            (role, Modality.AUDIO): AudioItem(
                views={AudioView.FILE: FileBytes(bytes([index]) * 6_000, ".flac")}
            )
            for role in (Role.SOURCE, Role.TARGET)
        }
        for index in range(2)
    ]
    DatasetWriter(
        store,
        dataset_id="wmt19_tts_unit",
        split="train",
        max_shard_bytes=10_240,
    ).write(samples)

    for view in audio_views:
        entries = tuple(read_view_manifest(store, view))
        assert [entry.shard for entry in entries] == ["000000.tar", "000001.tar"]
        for entry in entries:
            shard = view_shard_path(store, view, entry.shard)
            assert shard.stat().st_size <= 10_240
            with tarfile.open(shard) as archive:
                assert archive.getnames() == [f"{entry.sample_index:012d}.flac"]

    calls: list[bytes] = []

    def load(source: Any, *, format: str | None, channels_first: bool):
        calls.append(source.read())
        assert format == "flac"
        assert channels_first is True
        return torch.tensor([[0.25, -0.5]]), 16_000

    def fail_lease(_root: Path):
        raise AssertionError("bytes mode acquired a lease")

    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path / "anydataset_home"))
    monkeypatch.setattr(module, "torchaudio", SimpleNamespace(load=load))
    monkeypatch.setattr(
        store_reader,
        "lease_store_files",
        fail_lease,
    )

    dataset = cast(Any, module.waveform(root=root).filter(None).load())
    sample = dataset[0]

    assert calls == [bytes([0]) * 6_000, bytes([0]) * 6_000]
    for role in (Role.SOURCE, Role.TARGET):
        audio = cast(AudioItem, sample[role, Modality.AUDIO])
        assert AudioView.FILE not in audio.views
        waveform, sample_rate = audio.views[AudioView.WAVEFORM]
        assert torch.equal(waveform, torch.tensor([[0.25, -0.5]]))
        assert sample_rate == 16_000
    assert dataset.dataset._file_lease is None
    assert not files_dir(store).exists()


def test_wmt19_tts_explicit_root_ignores_location_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def blocked_source() -> Any:
        raise AssertionError("explicit root should use the standard store source")

    monkeypatch.setenv("LOCATION", "hz")
    monkeypatch.setattr(module, "_LOCATION_SOURCES", {env.Location.HZ: blocked_source})
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(module.waveform(root="/data/wmt19", split="dev").filter(None).load())

    assert dataset.spec.source == Source.STORE
    assert dataset.spec.path == "/data/wmt19/base"
    assert dataset.spec.split == "dev"


def test_wmt19_tts_location_source_handles_open_select_and_online_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[Any, ...]] = []

    class LocationSource:
        def open(self, request: Any) -> tuple[str, str, str, bool]:
            events.append(
                (
                    "open",
                    request.store_dir,
                    request.split,
                    request.views is not None,
                    request.transforms is not None,
                )
            )
            return ("opened", request.store_dir, request.split, request.transforms is not None)

        def select(
            self,
            dataset: Any,
            request: Any,
            revision: str,
        ) -> tuple[str, Any, str, str]:
            events.append(("select", revision, request.store_dir, request.split))
            return ("selected", dataset, revision, request.store_dir)

    def source_factory() -> LocationSource:
        events.append(("factory",))
        return LocationSource()

    def fake_reject_replace(dataset: Any, *predicates: Any, **kwargs: Any) -> Any:
        del kwargs
        events.append(("online", dataset, predicates))
        return ("online", dataset)

    def predicate(_sample: Any) -> bool:
        return True

    monkeypatch.setenv("LOCATION", "hz")
    monkeypatch.setattr(module, "_LOCATION_SOURCES", {env.Location.HZ: source_factory})
    monkeypatch.setattr(module, "reject_replace", fake_reject_replace)

    dataset = (
        module.codec(module.Codec.LONGCAT, split="dev")
        .filter(("published", predicate))
        .load()
    )

    assert dataset[0] == "online"
    assert events == [
        ("factory",),
        ("open", "longcat", "dev", False, True),
        ("select", "published", "longcat", "dev"),
        (
            "online",
            ("selected", ("opened", "longcat", "dev", True), "published", "longcat"),
            (predicate,),
        ),
    ]


def test_wmt19_tts_bicodec_filter_uses_bicodec_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[Any, ...]] = []

    class LocationSource:
        def open(self, request: Any) -> tuple[str, str]:
            events.append(("open", request.store_dir, request.split))
            return (request.store_dir, request.split)

        def select(
            self,
            dataset: Any,
            request: Any,
            revision: str,
        ) -> tuple[str, Any]:
            events.append(("select", revision, request.store_dir, request.split))
            return ("selected", dataset)

    monkeypatch.setenv("LOCATION", "hz")
    monkeypatch.setattr(
        module,
        "_LOCATION_SOURCES",
        {env.Location.HZ: LocationSource},
    )

    dataset = module.codec(module.Codec.BICODEC, split="dev").filter("published").load()

    assert dataset[0] == "selected"
    assert events == [
        ("open", "bicodec", "dev"),
        ("select", "published", "bicodec", "dev"),
    ]


def test_wmt19_tts_uses_static_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", "/data/static")
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(module.waveform().filter(None).load())

    assert dataset.spec.path == "/data/static/datasets/wmt19_tts/base"


def test_wmt19_tts_dataset_root_uses_static_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STATIC_HOME", "/data/static")

    assert module.dataset_root() == Path("/data/static/datasets/wmt19_tts")


def test_wmt19_tts_codec_longcat_uses_longcat_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", "/data/static")
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(
        module.codec(
            module.Codec.LONGCAT,
            root="/data/wmt19",
            split="dev",
        )
        .filter(None)
        .load()
    )

    assert dataset.spec.source == Source.STORE
    assert dataset.spec.path == "/data/wmt19/longcat"
    assert dataset.spec.split == "dev"
    assert set(dataset.transforms) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.TARGET, Modality.AUDIO),
    }


def test_wmt19_tts_codec_longcat_fudan_default_uses_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", "/data/static")
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(
        module.codec(
            module.Codec.LONGCAT,
            split="train",
        )
        .filter(None)
        .load()
    )

    assert dataset.spec.source == Source.STORE
    assert dataset.spec.path == "/data/static/datasets/wmt19_tts/longcat"
    assert dataset.spec.split == "train"
    assert dataset.merged is None


def test_wmt19_tts_codec_bicodec_uses_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", "/data/static")
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(
        module.codec(
            module.Codec.BICODEC,
            split="dev",
        )
        .filter(None)
        .load()
    )

    assert dataset.spec.source == Source.STORE
    assert dataset.spec.path == "/data/static/datasets/wmt19_tts/bicodec"
    assert dataset.spec.split == "dev"
    assert set(dataset.transforms) == {
        (Role.SOURCE, Modality.AUDIO),
        (Role.TARGET, Modality.AUDIO),
    }


def test_bicodec_store_transform_accepts_semantic_global_codes() -> None:
    item = module.AudioItem(
        views={
            AudioView.BICODEC: {
                "semantic": torch.tensor([[1], [2]]),
                "global": torch.tensor([[3], [4], [5]]),
            }
        },
        meta={AudioMeta.SPEAKER_ID: "test"},
    )

    transformed = module._bicodec_item(item)

    assert transformed is item


def test_bicodec_store_transform_rejects_legacy_acoustic_field() -> None:
    item = module.AudioItem(
        views={
            AudioView.BICODEC: {
                "semantic": torch.tensor([[1], [2]]),
                "acoustic": torch.tensor([[3], [4], [5]]),
            }
        }
    )

    with pytest.raises(ValueError, match="bicodec_global"):
        module._bicodec_item(item)


def test_longcat_store_transform_accepts_anytrain_codes() -> None:
    item = module.AudioItem(
        views={AudioView.LONGCAT: torch.tensor([[1, 4], [2, 5]])},
        meta={AudioMeta.SPEAKER_ID: "test"},
    )

    transformed = module._longcat_item(item)

    assert transformed is item


def test_longcat_store_transform_rejects_legacy_codes() -> None:
    item = module.AudioItem(
        views={
            AudioView.LONGCAT: {
                "semantic_codes": torch.tensor([1, 2]),
                "acoustic_codes": torch.tensor([[3, 4]]),
            }
        }
    )

    with pytest.raises(TypeError, match="rematerialize"):
        module._longcat_item(item)


def test_wmt19_tts_codec_stable_uses_stable_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", "/data/static")
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(
        module.codec(
            module.Codec.STABLE,
            split="dev",
        )
        .filter(None)
        .load()
    )

    assert dataset.spec.source == Source.STORE
    assert dataset.spec.path == ("/data/static/datasets/wmt19_tts/stable-1x46656_400bps")
    assert dataset.spec.split == "dev"
    assert dataset.merged is None


def test_wmt19_tts_codec_dac_uses_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", "/data/static")
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(module.codec(module.Codec.DAC, split="dev").filter(None).load())

    assert dataset.spec.source == Source.STORE
    assert dataset.spec.path == "/data/static/datasets/wmt19_tts/dac"
    assert dataset.spec.split == "dev"
    assert dataset.merged is None


def test_wmt19_tts_codec_uses_registered_view_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transforms = {(Role.SOURCE, Modality.AUDIO): object()}
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)
    monkeypatch.setattr(
        module,
        "_CODEC_VIEWS",
        {
            module.Codec.DAC: lambda _quantizer: module._CodecViewConfig(
                store_dir="custom-dac",
                transforms=transforms,
            )
        },
    )

    dataset = _built(module.codec(module.Codec.DAC, root="/data/wmt19").filter(None).load())

    assert dataset.spec.path == "/data/wmt19/custom-dac"
    assert dataset.transforms is transforms


def test_wmt19_tts_codec_unicodec_uses_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", "/data/static")
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(
        module.codec(
            module.Codec.UNICODEC,
            split="dev",
        )
        .filter(None)
        .load()
    )

    assert dataset.spec.source == Source.STORE
    assert dataset.spec.path == "/data/static/datasets/wmt19_tts/unicodec"
    assert dataset.spec.split == "dev"
    assert dataset.merged is None


def test_wmt19_tts_codec_stable_explicit_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(
        module.codec(
            "stable",
            root=tmp_path / "wmt19",
            split="train",
        )
        .filter(None)
        .load()
    )

    assert dataset.spec.path == str(tmp_path / "wmt19" / "stable-1x46656_400bps")
    assert dataset.merged is None


def test_wmt19_tts_stable_uses_named_codec_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(module.stable(root="/data/wmt19", split="dev").filter(None).load())

    assert dataset.spec.source == Source.STORE
    assert dataset.spec.path == "/data/wmt19/stable-1x46656_400bps"
    assert dataset.spec.split == "dev"


def test_wmt19_tts_stable_selects_quantizer_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(
        module.stable(
            root="/data/wmt19",
            quantizer=module.StableQuantizer.FSQ_2X15625_700BPS,
        )
        .filter(None)
        .load()
    )

    assert dataset.spec.path == "/data/wmt19/stable-2x15625_700bps"


def test_wmt19_tts_dac_uses_named_codec_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(module.dac(root="/data/wmt19", split="dev").filter(None).load())

    assert dataset.spec.source == Source.STORE
    assert dataset.spec.path == "/data/wmt19/dac"
    assert dataset.spec.split == "dev"


def test_wmt19_tts_unicodec_uses_named_codec_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    dataset = _built(module.unicodec(root="/data/wmt19", split="dev").filter(None).load())

    assert dataset.spec.source == Source.STORE
    assert dataset.spec.path == "/data/wmt19/unicodec"
    assert dataset.spec.split == "dev"


def test_wmt19_tts_dataset_root_expands_user(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "/home/tester")

    assert module.dataset_root("~/wmt19") == Path("/home/tester/wmt19")


def test_wmt19_tts_rejects_empty_static_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", "")

    with pytest.raises(ValueError, match="STATIC_HOME"):
        module.waveform().filter(None).load()


def test_wmt19_tts_defaults_to_fudan_static_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOCATION", raising=False)
    monkeypatch.delenv("STATIC_HOME", raising=False)
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)
    monkeypatch.setattr(module, "_load_selection", lambda dataset, **_kwargs: dataset)
    monkeypatch.setattr(Path, "exists", lambda _path: False)

    with pytest.warns(RuntimeWarning, match=env.STATIC_HOME_ENV):
        dataset = _built(module.waveform().load())

    assert dataset.spec.path == str(env.Location.FUDAN.static_home / "datasets/wmt19_tts/base")
    assert env.STATIC_HOME_ENV not in os.environ


def test_wmt19_tts_does_not_configure_derived_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    static_home = tmp_path / "static"
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", str(static_home))
    monkeypatch.delenv("ANYDATASET_HOME", raising=False)
    monkeypatch.delenv("ANYTRAIN_HOME", raising=False)
    monkeypatch.delenv("BPE_CACHE_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_DATASETS_CACHE", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)
    monkeypatch.delenv("ANYTRAIN_WHISPER_ROOT", raising=False)
    monkeypatch.setattr(module, "AnyDataset", BuiltDataset)

    module.waveform().filter(None).load()

    assert "ANYDATASET_HOME" not in os.environ
    assert "ANYTRAIN_HOME" not in os.environ
    assert "BPE_CACHE_DIR" not in os.environ
    assert "HF_HOME" not in os.environ
    assert "HF_HUB_CACHE" not in os.environ
    assert "HF_DATASETS_CACHE" not in os.environ
    assert "TORCH_HOME" not in os.environ
    assert "ANYTRAIN_WHISPER_ROOT" not in os.environ
