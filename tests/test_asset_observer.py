from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role

from scripts.assets import observe as observer


def _assets(report: dict[str, object]) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], report["assets"])


def _probe(entry: str = "asset") -> observer.AssetProbe:
    return observer.AssetProbe(
        f"tests.{entry}",
        lambda _split: {},
        lambda _split: object(),
        lambda _asset: {},
        None,
    )


def test_asset_registry_is_complete_and_stable() -> None:
    from zhuyin.datasets.wmt19 import _wmt19_tts_store as moss_tts
    from zhuyin.datasets.wmt19 import qwen_tts

    leaves = observer._ASSETS.leaves()
    names = tuple(asset.name for asset in leaves)
    moss_codecs: list[str] = []
    for codec in moss_tts.Codec:
        if codec is moss_tts.Codec.STABLE:
            moss_codecs.extend(
                f"datasets/wmt19_tts/prepared/codec/stable/{quantizer.value}"
                for quantizer in moss_tts.StableQuantizer
            )
        else:
            moss_codecs.append(f"datasets/wmt19_tts/prepared/codec/{codec.value}")
    qwen_codecs = tuple(f"datasets/wmt19/qwen_tts/codec/{codec.value}" for codec in qwen_tts.Codec)

    assert names == (
        "datasets/common_voice",
        "datasets/aut/prepared",
        "datasets/wmt19_tts/prepared/waveform",
        "datasets/wmt19_tts/prepared/text",
        *moss_codecs,
        "datasets/wmt19/qwen_tts/waveform",
        *qwen_codecs,
        "tokenizers/codec_bpe/longcat",
    )
    assert len(names) == len(set(names))
    assert len(observer._ASSETS.select("datasets")) == 14
    assert tuple(
        asset.name for asset in observer._ASSETS.select("datasets/wmt19_tts/prepared/codec/stable")
    ) == tuple(
        f"datasets/wmt19_tts/prepared/codec/stable/{quantizer.value}"
        for quantizer in moss_tts.StableQuantizer
    )
    assert tuple(asset.name for asset in observer._ASSETS.select("tokenizers")) == (
        "tokenizers/codec_bpe/longcat",
    )


def test_asset_registry_walks_namespaces_in_stable_dfs_order() -> None:
    registry = observer.AssetRegistry()
    datasets = registry.group("datasets")
    branch = datasets.group("a")
    branch.asset("second", _probe("second"))
    registry.group("tokenizers").asset("b", _probe("third"))
    branch.asset("first", _probe("first"))

    assert tuple(item.name for item in registry.leaves()) == (
        "datasets/a/second",
        "datasets/a/first",
        "tokenizers/b",
    )


def test_asset_registry_rejects_duplicate_and_conflicting_leaf_paths() -> None:
    registry = observer.AssetRegistry()
    datasets = registry.group("datasets")
    datasets.asset("a", _probe("first"))

    with pytest.raises(ValueError, match="duplicate asset leaf"):
        datasets.asset("a", _probe("duplicate"))
    with pytest.raises(ValueError, match="asset leaf"):
        datasets.group("a")

    reverse = observer.AssetRegistry()
    reverse_datasets = reverse.group("datasets")
    reverse_datasets.group("a").asset("child", _probe("child"))
    with pytest.raises(ValueError, match="existing namespace"):
        reverse_datasets.asset("a", _probe("parent"))


def test_asset_registry_selects_branches_and_deduplicates_overlaps() -> None:
    registry = observer.AssetRegistry()
    branch = registry.group("datasets").group("a")
    branch.asset("first", _probe("first"))
    branch.asset("second", _probe("second"))
    registry.group("tokenizers").asset("b", _probe("third"))

    assert tuple(asset.name for asset in registry.select("datasets/a")) == (
        "datasets/a/first",
        "datasets/a/second",
    )
    assert registry.select(("datasets/a", "datasets/a/first")) == registry.select("datasets/a")
    with pytest.raises(ValueError, match="unknown asset path"):
        registry.select("datasets/missing")


@pytest.mark.parametrize("path", ("", "/a", "a/", "a//b", "a.b", ".", ".."))
def test_asset_registry_rejects_invalid_paths(path: str) -> None:
    with pytest.raises(ValueError, match="asset"):
        observer.AssetRegistry().group(path)


def test_registered_assets_delegates_to_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = (observer.RegisteredAsset(("registered",), _probe("registered")),)

    class Registry:
        def select(
            self, selectors: Sequence[str] | None = None
        ) -> tuple[observer.RegisteredAsset, ...]:
            del selectors
            return expected

    monkeypatch.setattr(observer, "_ASSETS", Registry())

    assert observer.registered_assets() is expected


def test_observe_isolates_failures_and_keeps_resolved_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def failed_resolve(split: str) -> dict[str, object]:
        warnings.warn("resolved with a warning", RuntimeWarning, stacklevel=2)
        return {"path": f"/assets/{split}/missing"}

    def failed_load(split: str) -> object:
        events.append(f"failed:{split}")
        raise FileNotFoundError("selection is not published")

    class Dataset:
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int) -> dict[str, object]:
            events.append(f"sample:{index}")
            return {"value": torch.zeros(2, 3)}

    def ready_load(split: str) -> object:
        events.append(f"ready:{split}")
        return Dataset()

    probes = (
        observer.AssetProbe(
            "tests.missing",
            failed_resolve,
            failed_load,
            observer._inspect_dataset,
            observer._sample_dataset,
        ),
        observer.AssetProbe(
            "tests.ready",
            lambda split: {"path": f"/assets/{split}/ready"},
            ready_load,
            observer._inspect_dataset,
            observer._sample_dataset,
        ),
    )
    registered = tuple(
        observer.RegisteredAsset((name,), probe)
        for name, probe in zip(("missing", "ready"), probes)
    )
    monkeypatch.setattr(observer, "registered_assets", lambda _selectors=None: registered)
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    report = observer.observe(level="sample", split="dev", sample_index=1)

    missing, ready = _assets(report)
    assert missing["status"] == "missing"
    assert missing["phase"] == "open"
    assert missing["path"] == "/assets/dev/missing"
    assert missing["error"] == {
        "type": "FileNotFoundError",
        "message": "selection is not published",
    }
    assert missing["warnings"] == [
        {"category": "RuntimeWarning", "message": "resolved with a warning"}
    ]
    assert ready["status"] == "ready"
    assert ready["phase"] == "sample"
    assert ready["sample_count"] == 2
    assert ready["sample"]["items"]["value"] == {
        "type": "torch.Tensor",
        "shape": [2, 3],
        "dtype": "torch.float32",
        "device": "cpu",
    }
    assert report["summary"] == {
        "ready": 1,
        "empty": 0,
        "missing": 1,
        "unsupported": 0,
        "error": 0,
        "total": 2,
    }
    assert events == ["failed:dev", "ready:dev", "sample:1"]


def test_resolve_level_does_not_open_asset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def blocked(_split: str) -> object:
        raise AssertionError("resolve level must not call the loader")

    probe = observer.AssetProbe(
        "tests.path_only",
        lambda _split: observer._path_info(tmp_path),
        blocked,
        observer._inspect_dataset,
        observer._sample_dataset,
    )
    monkeypatch.setattr(
        observer,
        "registered_assets",
        lambda _selectors=None: (observer.RegisteredAsset(("path-only",), probe),),
    )
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    report = observer.observe(level="resolve")

    asset = _assets(report)[0]
    assert asset["status"] == "ready"
    assert asset["phase"] == "resolve"


def test_sample_level_skips_empty_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    class Empty:
        def __len__(self) -> int:
            return 0

        def __getitem__(self, index: int) -> object:
            raise AssertionError(f"empty dataset must not read sample {index}")

    probe = observer.AssetProbe(
        "tests.empty",
        lambda _split: {},
        lambda _split: Empty(),
        observer._inspect_dataset,
        observer._sample_dataset,
    )
    monkeypatch.setattr(
        observer,
        "registered_assets",
        lambda _selectors=None: (observer.RegisteredAsset(("empty",), probe),),
    )
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    report = observer.observe(level="sample")

    asset = _assets(report)[0]
    assert asset["status"] == "empty"
    assert asset["empty"] is True
    assert asset["sample"] is None


def test_observer_does_not_catch_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(_split: str) -> dict[str, object]:
        raise KeyboardInterrupt

    probe = observer.AssetProbe(
        "tests.interrupted",
        interrupted,
        lambda _split: object(),
        lambda _asset: {},
        None,
    )
    monkeypatch.setattr(
        observer,
        "registered_assets",
        lambda _selectors=None: (observer.RegisteredAsset(("interrupted",), probe),),
    )

    with pytest.raises(KeyboardInterrupt):
        observer.observe(level="resolve")


def test_sample_summary_is_bounded_and_does_not_emit_payload_values() -> None:
    item = AudioItem(
        views={
            AudioView.WAVEFORM: (torch.ones(1, 16), 16_000),
            AudioView.BICODEC: {
                "semantic": torch.ones(4, 1, dtype=torch.int64),
                "global": torch.ones(4, 2, dtype=torch.int64),
            },
        },
        meta={AudioMeta.SPEAKER_ID: "private-speaker"},
    )

    summary = cast(
        dict[str, Any],
        observer._summarize({(Role.SOURCE, Modality.AUDIO): item}),
    )
    serialized = json.dumps(summary)

    assert "private-speaker" not in serialized
    audio = summary["items"]["source.audio"]["fields"]
    assert audio["views"]["items"]["waveform"]["items"][0]["shape"] == [1, 16]
    assert audio["views"]["items"]["bicodec"]["items"]["semantic"]["shape"] == [4, 1]
    assert audio["meta"]["items"]["speaker_id"] == {"type": "str", "length": 15}

    private = json.dumps(
        observer._summarize(
            {
                "private_number": 314159,
                "private_path": Path("/private/customer/source.wav"),
                Path("/private/customer/key.wav"): "value",
            }
        )
    )
    assert "314159" not in private
    assert "/private/customer/source.wav" not in private
    assert "/private/customer/key.wav" not in private


def test_resolve_rejects_non_directory_asset_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "asset"
    path.write_text("not a directory", encoding="utf-8")
    probe = observer.AssetProbe(
        "tests.wrong_kind",
        lambda _split: observer._path_info(path),
        lambda _split: object(),
        lambda _asset: {},
        None,
    )
    monkeypatch.setattr(
        observer,
        "registered_assets",
        lambda _selectors=None: (observer.RegisteredAsset(("wrong-kind",), probe),),
    )
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    asset = _assets(observer.observe(level="resolve"))[0]

    assert asset["status"] == "error"
    assert asset["error"]["type"] == "NotADirectoryError"


def test_qwen_sample_reads_one_explicit_view() -> None:
    from anydataset.types import AudioView

    calls: list[tuple[dict[str, object], AudioView]] = []

    class Selection:
        def __init__(self, selected: dict[str, object]) -> None:
            self.selected = selected

        def load(self, *, view: AudioView) -> str:
            calls.append((self.selected, view))
            return "one-cell"

    class Grid:
        source_indices = (5, 9)
        text_roles = (Role.SOURCE, Role.TARGET)
        speaker_ids = ("speaker-a", "speaker-b")

        def select(self, **kwargs: object) -> Selection:
            return Selection(kwargs)

    value = observer._sample_qwen(Grid(), 1, codec="bicodec")

    assert value == "one-cell"
    assert calls == [
        (
            {"source": 9, "text": Role.SOURCE, "speaker": "speaker-a"},
            AudioView.BICODEC,
        )
    ]


def test_cli_prints_complete_json_before_strict_exit(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    probe = observer.AssetProbe(
        "tests.missing",
        lambda _split: {"path": "/missing"},
        lambda _split: (_ for _ in ()).throw(FileNotFoundError("not found")),
        lambda _asset: {},
        None,
    )
    registry = observer.AssetRegistry()
    registry.group("tests").asset("missing", probe)
    monkeypatch.setattr(observer, "_ASSETS", registry)
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    with pytest.raises(SystemExit, match="1"):
        observer.main(["--only", "tests/missing", "--strict", "--quiet"])

    output = json.loads(capsys.readouterr().out)
    assert output["summary"]["missing"] == 1
    assert output["assets"][0]["error"]["message"] == "not found"


def test_resolvers_report_configured_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))

    report = observer.observe(
        selectors=(
            "datasets/aut/prepared",
            "datasets/wmt19_tts/prepared/codec/stable/2x15625_700bps",
            "datasets/wmt19/qwen_tts/codec/longcat",
            "tokenizers/codec_bpe/longcat",
        ),
        level="resolve",
    )

    assets = {asset["name"]: asset for asset in _assets(report)}
    assert all(asset["status"] == "missing" for asset in assets.values())
    assert assets["datasets/aut/prepared"]["path"] == str(
        tmp_path
        / "static/datasets/prepared_aut/wmt19_tts/qwen2_5-omni-7b"
        / "ae9e1690543ffd5c0221dc27f79834d0294cba00/train"
    )
    assert assets["datasets/wmt19_tts/prepared/codec/stable/2x15625_700bps"]["path"] == str(
        tmp_path / "static/datasets/wmt19_tts/stable-2x15625_700bps"
    )
    assert assets["datasets/wmt19/qwen_tts/codec/longcat"]["path"] == str(
        tmp_path / "static/datasets/wmt19_qwen_tts_speaker_grid_longcat/train_0_10000"
    )
    assert assets["tokenizers/codec_bpe/longcat"]["path"] == str(
        tmp_path / "static/bpe/longcat/vocab_100k_minfreq_0_maxlen_none_codes_8192"
    )
