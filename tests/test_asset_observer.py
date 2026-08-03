from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role

from scripts.assets import observe as observer


def _assets(report: dict[str, object]) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], report["assets"])


def test_asset_registry_is_complete_and_stable() -> None:
    from zhuyin.datasets.wmt19 import moss_tts, qwen_tts

    probes = observer.asset_probes()
    names = tuple(probe.name for probe in probes)

    assert names == (
        "common_voice",
        "prepared_aut",
        "wmt19.moss_tts.waveform",
        "wmt19.moss_tts.text",
        "wmt19.moss_tts.longcat",
        "wmt19.moss_tts.dac",
        "wmt19.moss_tts.stable.1x46656_400bps",
        "wmt19.moss_tts.stable.2x15625_700bps",
        "wmt19.moss_tts.stable.4x729_1000bps",
        "wmt19.moss_tts.unicodec",
        "wmt19.qwen_tts.waveform",
        "wmt19.qwen_tts.bicodec",
        "wmt19.qwen_tts.longcat",
        "codec_bpe.longcat",
    )
    assert len(names) == len(set(names))
    assert {
        name.removeprefix("wmt19.moss_tts.stable.")
        for name in names
        if name.startswith("wmt19.moss_tts.stable.")
    } == {quantizer.value for quantizer in moss_tts.StableQuantizer}
    assert {
        name.removeprefix("wmt19.moss_tts.")
        for name in names
        if name.startswith("wmt19.moss_tts.")
        and ".stable." not in name
        and not name.endswith(("waveform", "text"))
    } == {codec.value for codec in moss_tts.Codec if codec is not moss_tts.Codec.STABLE}
    assert {
        name.removeprefix("wmt19.qwen_tts.")
        for name in names
        if name.startswith("wmt19.qwen_tts.") and not name.endswith("waveform")
    } == {codec.value for codec in qwen_tts.Codec}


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
            "missing",
            "tests.missing",
            failed_resolve,
            failed_load,
            observer._inspect_dataset,
            observer._sample_dataset,
        ),
        observer.AssetProbe(
            "ready",
            "tests.ready",
            lambda split: {"path": f"/assets/{split}/ready"},
            ready_load,
            observer._inspect_dataset,
            observer._sample_dataset,
        ),
    )
    monkeypatch.setattr(observer, "asset_probes", lambda: probes)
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
        "path-only",
        "tests.path_only",
        lambda _split: observer._path_info(tmp_path),
        blocked,
        observer._inspect_dataset,
        observer._sample_dataset,
    )
    monkeypatch.setattr(observer, "asset_probes", lambda: (probe,))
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
        "empty",
        "tests.empty",
        lambda _split: {},
        lambda _split: Empty(),
        observer._inspect_dataset,
        observer._sample_dataset,
    )
    monkeypatch.setattr(observer, "asset_probes", lambda: (probe,))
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
        "interrupted",
        "tests.interrupted",
        interrupted,
        lambda _split: object(),
        lambda _asset: {},
        None,
    )
    monkeypatch.setattr(observer, "asset_probes", lambda: (probe,))

    with pytest.raises(KeyboardInterrupt):
        observer.observe(level="resolve")


def test_sample_summary_is_bounded_and_does_not_emit_payload_values() -> None:
    item = AudioItem(
        views={
            AudioView.WAVEFORM: (torch.ones(1, 16), 16_000),
            AudioView.BICODEC: {
                "semantic": torch.ones(4, 1, dtype=torch.int64),
                "acoustic": torch.ones(4, 2, dtype=torch.int64),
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
        "wrong-kind",
        "tests.wrong_kind",
        lambda _split: observer._path_info(path),
        lambda _split: object(),
        lambda _asset: {},
        None,
    )
    monkeypatch.setattr(observer, "asset_probes", lambda: (probe,))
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
        "missing",
        "tests.missing",
        lambda _split: {"path": "/missing"},
        lambda _split: (_ for _ in ()).throw(FileNotFoundError("not found")),
        lambda _asset: {},
        None,
    )
    monkeypatch.setattr(observer, "asset_probes", lambda: (probe,))
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    with pytest.raises(SystemExit, match="1"):
        observer.main(["--only", "missing", "--strict", "--quiet"])

    output = json.loads(capsys.readouterr().out)
    assert output["summary"]["missing"] == 1
    assert output["assets"][0]["error"]["message"] == "not found"


def test_resolvers_report_configured_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))

    report = observer.observe(
        names=(
            "prepared_aut",
            "wmt19.moss_tts.stable.2x15625_700bps",
            "wmt19.qwen_tts.longcat",
            "codec_bpe.longcat",
        ),
        level="resolve",
    )

    assets = {asset["name"]: asset for asset in _assets(report)}
    assert all(asset["status"] == "missing" for asset in assets.values())
    assert assets["prepared_aut"]["path"] == str(
        tmp_path
        / "static/datasets/prepared_aut/wmt19_tts/qwen2_5-omni-7b"
        / "ae9e1690543ffd5c0221dc27f79834d0294cba00/train"
    )
    assert assets["wmt19.moss_tts.stable.2x15625_700bps"]["path"] == str(
        tmp_path / "static/datasets/wmt19_tts/stable-2x15625_700bps"
    )
    assert assets["wmt19.qwen_tts.longcat"]["path"] == str(
        tmp_path / "static/datasets/wmt19_qwen_tts_speaker_grid_longcat/train_0_10000"
    )
    assert assets["codec_bpe.longcat"]["path"] == str(
        tmp_path / "static/bpe/longcat/vocab_100k_minfreq_0_maxlen_none_codes_8192"
    )
