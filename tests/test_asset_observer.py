from __future__ import annotations

import base64
import json
import warnings
import wave
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
)

from scripts.assets import _datasets as dataset_observer
from scripts.assets import _preview as preview_observer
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


def test_environment_exports_source_owned_filter_roots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zhuyin import env

    roots = (Path("/cache/primary/filters"), Path("/cache/historical/filters"))
    monkeypatch.setattr(env, "filter_cache_roots", lambda: roots)

    result = observer._environment()

    assert result["filter_roots"] == [str(path) for path in roots]


def test_observer_catalog_is_complete_and_stable() -> None:
    from zhuyin.datasets.wmt19 import SpeakerGridTokenizer
    from zhuyin.tokenizers.audio_bpe import Artifact

    assets = observer._ASSETS.assets()
    artifacts = observer._AUDIO_BPE_ARTIFACTS
    names = tuple(asset.name for asset in assets)
    qwen_views = tuple(
        f"datasets/wmt19/qwen_tts/{tokenizer.value}" for tokenizer in SpeakerGridTokenizer
    )
    materialized = (
        "datasets/wmt19/translation/split=train,source=zh,target=en",
        "datasets/wmt19/translation/split=train,source=en,target=zh",
        "datasets/wmt19/translation/speech/split=train,source=zh,target=en",
        "datasets/wmt19/translation/speech/split=train,source=en,target=zh",
    )

    assert names == (
        "datasets/common_voice",
        "datasets/wmt19",
        "datasets/wmt19/qwen_tts",
        *qwen_views,
        *materialized,
        *(f"audio_tokenizers/longcat/bpe/{artifact.name}" for artifact in artifacts),
    )
    assert len(names) == len(set(names))
    assert len(observer._ASSETS.select("datasets")) == (
        1 + 1 + 1 + len(SpeakerGridTokenizer) + len(materialized)
    )
    assert tuple(asset.name for asset in observer._ASSETS.select("audio_tokenizers")) == tuple(
        f"audio_tokenizers/longcat/bpe/{artifact.name}" for artifact in artifacts
    )
    assert {asset.probe.entry for asset in observer._ASSETS.select("audio_tokenizers")} == {
        "zhuyin.tokenizers.audio_bpe.Artifact(...).load()"
    }
    assert all(isinstance(artifact, Artifact) for artifact in artifacts)


def test_codec_bpe_probe_loads_through_public_audio_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zhuyin.tokenizers.audio_bpe import Artifact

    calls: list[Artifact] = []
    tokenizer = object()

    def load(self: Artifact, **_options: object) -> object:
        calls.append(self)
        return tokenizer

    monkeypatch.setattr(Artifact, "load", load)
    artifact = Artifact(
        requested_vocab_size=8192,
        min_frequency=2,
        max_token_length=32,
        sample_limit=1000,
    )

    result = observer._load_codec_bpe("train", artifact=artifact)

    assert result is tokenizer
    assert calls == [artifact]


def test_codec_bpe_probe_resolves_through_shared_audio_tokenizer_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zhuyin.tokenizers.audio_bpe import Artifact

    calls: list[Artifact] = []
    path = Path("/cache/longcat/bpe")

    def resolve(self: Artifact, **_options: object) -> Path:
        calls.append(self)
        return path

    monkeypatch.setattr(Artifact, "path", resolve)
    artifact = Artifact(requested_vocab_size=10_000)

    result = observer._resolve_codec_bpe("train", artifact=artifact)

    assert result["path"] == str(path)
    assert calls == [artifact]


def test_observer_catalog_walks_namespaces_in_stable_dfs_order() -> None:
    registry = observer.ObserverCatalog()
    datasets = registry.group("datasets")
    branch = datasets.group("a")
    branch.asset("second", _probe("second"))
    registry.group("tokenizers").asset("b", _probe("third"))
    branch.asset("first", _probe("first"))

    assert tuple(item.name for item in registry.assets()) == (
        "datasets/a/second",
        "datasets/a/first",
        "tokenizers/b",
    )


def test_observer_catalog_supports_assets_with_derived_children() -> None:
    registry = observer.ObserverCatalog()
    datasets = registry.group("datasets")
    asset = datasets.group("a")
    asset.define(_probe("base"))
    asset.asset("view", _probe("view"))

    assert tuple(item.name for item in registry.assets()) == (
        "datasets/a",
        "datasets/a/view",
    )
    with pytest.raises(ValueError, match="duplicate asset path"):
        asset.define(_probe("duplicate"))
    with pytest.raises(ValueError, match="duplicate asset path"):
        datasets.asset("a", _probe("duplicate"))

    reverse = observer.ObserverCatalog()
    reverse_datasets = reverse.group("datasets")
    reverse_datasets.group("a").asset("child", _probe("child"))
    reverse_datasets.asset("a", _probe("parent"))
    assert tuple(item.name for item in reverse.assets()) == (
        "datasets/a",
        "datasets/a/child",
    )


def test_observer_catalog_selects_branches_and_deduplicates_overlaps() -> None:
    registry = observer.ObserverCatalog()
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
def test_observer_catalog_rejects_invalid_paths(path: str) -> None:
    with pytest.raises(ValueError, match="asset"):
        observer.ObserverCatalog().group(path)


def test_registered_assets_delegates_to_catalog(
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
        for name, probe in zip(("missing", "ready"), probes, strict=True)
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


def test_observe_closes_loaded_asset_after_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Dataset:
        closed = False

        def __len__(self) -> int:
            assert not self.closed
            return 1

        def __getitem__(self, index: int) -> str:
            assert not self.closed
            assert index == 0
            return "sample"

        def close(self) -> None:
            self.closed = True

    dataset = Dataset()
    probe = observer.AssetProbe(
        "tests.closable",
        lambda _split: {},
        lambda _split: dataset,
        observer._inspect_dataset,
        observer._sample_dataset,
    )
    monkeypatch.setattr(
        observer,
        "registered_assets",
        lambda _selectors=None: (observer.RegisteredAsset(("closable",), probe),),
    )
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    asset = _assets(observer.observe(level="sample"))[0]

    assert asset["status"] == "ready"
    assert dataset.closed is True


def test_observe_closes_loaded_asset_without_replacing_primary_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Dataset:
        closed = False

        def close(self) -> None:
            self.closed = True
            raise ValueError("close failed")

    dataset = Dataset()

    def inspect(_dataset: object) -> dict[str, object]:
        raise RuntimeError("inspect failed")

    probe = observer.AssetProbe(
        "tests.closable",
        lambda _split: {},
        lambda _split: dataset,
        inspect,
        None,
    )
    monkeypatch.setattr(
        observer,
        "registered_assets",
        lambda _selectors=None: (observer.RegisteredAsset(("closable",), probe),),
    )
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    asset = _assets(observer.observe(level="open"))[0]

    assert asset["error"] == {"type": "RuntimeError", "message": "inspect failed"}
    assert dataset.closed is True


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


def test_resolve_uses_source_inferred_materialization_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def blocked(_split: str) -> object:
        raise AssertionError("resolve level must not call the loader")

    probe = observer.AssetProbe(
        "tests.materialized",
        lambda _split: {
            "path": "/not-mounted-here",
            "path_type": "missing",
            "state": "generating",
            "completed_samples": 12,
            "expected_samples": 20,
            "sealed": False,
        },
        blocked,
        observer._inspect_dataset,
        observer._sample_dataset,
    )
    monkeypatch.setattr(
        observer,
        "registered_assets",
        lambda _selectors=None: (observer.RegisteredAsset(("materialized",), probe),),
    )
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    asset = _assets(observer.observe(level="resolve"))[0]

    assert asset["status"] == "ready"
    assert asset["state"] == "generating"
    assert asset["completed_samples"] == 12
    assert "error" not in asset


def test_open_skips_empty_materialized_asset(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(_split: str) -> object:
        raise AssertionError("empty materialization must not be opened")

    probe = observer.AssetProbe(
        "tests.materialized",
        lambda _split: {"state": "empty", "completed_samples": 0, "sealed": False},
        blocked,
        observer._inspect_dataset,
        observer._sample_dataset,
    )
    monkeypatch.setattr(
        observer,
        "registered_assets",
        lambda _selectors=None: (observer.RegisteredAsset(("materialized",), probe),),
    )
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    asset = _assets(observer.observe(level="sample"))[0]

    assert asset["status"] == "ready"
    assert asset["state"] == "empty"
    assert asset["empty"] is True
    assert asset["sample"] is None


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

    value = observer._sample_qwen(Grid(), 1, tokenizer="bicodec")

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
    registry = observer.ObserverCatalog()
    registry.group("tests").asset("missing", probe)
    monkeypatch.setattr(observer, "_ASSETS", registry)
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    with pytest.raises(SystemExit, match="1"):
        observer.main(["--only", "tests/missing", "--strict", "--quiet"])

    output = json.loads(capsys.readouterr().out)
    assert output["summary"]["missing"] == 1
    assert output["assets"][0]["error"]["message"] == "not found"


def test_resolvers_report_configured_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from zhuyin.tokenizers.audio_bpe import Artifact

    monkeypatch.setenv("LOCATION", "fudan")
    monkeypatch.setenv("STATIC_HOME", str(tmp_path / "static"))
    monkeypatch.setenv("DYNAMIC_HOME", str(tmp_path / "dynamic"))

    report = observer.observe(
        selectors=(
            "datasets/wmt19/qwen_tts/longcat",
            f"audio_tokenizers/longcat/bpe/{Artifact().name}",
        ),
        level="resolve",
    )

    assets = {asset["name"]: asset for asset in _assets(report)}
    assert all(asset["status"] == "missing" for asset in assets.values())
    assert assets["datasets/wmt19/qwen_tts/longcat"]["path"] == str(
        tmp_path / "static/datasets/wmt19/qwen_tts/speaker_grid/tokenizer/longcat/train_0_10000"
    )
    tokenizer = assets[f"audio_tokenizers/longcat/bpe/{Artifact().name}"]
    assert tokenizer["path"] == str(
        tmp_path / "static/bpe/longcat/vocab_100k_minfreq_0_maxlen_none_codes_8192"
    )
    assert tokenizer["parameters"] == {
        "vocab_size": 100_000,
        "min_frequency": 0,
        "max_token_length": None,
        "codebook_sizes": [8192],
        "sample_limit": None,
    }


def test_materialized_translation_speech_reports_configured_qwen_lineage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from anydataset.store import MaterializationStatus

    from zhuyin.assets import builtin_materialized_asset_catalog
    from zhuyin.datasets.wmt19 import translation_speech as translation_speech_module
    from zhuyin.datasets.wmt19.translation_speech import WMT19TranslationSpeech

    monkeypatch.setenv("WMT19_QWEN_SPEECH_LINEAGE", "cycle_v1")
    monkeypatch.setattr(
        translation_speech_module,
        "datasets_home",
        lambda: tmp_path / "datasets",
    )
    registered = next(
        asset
        for asset in builtin_materialized_asset_catalog().assets()
        if asset.family == "datasets/wmt19/translation/speech"
    )

    def status(self: WMT19TranslationSpeech) -> MaterializationStatus:
        return MaterializationStatus(
            output_dir=self.output_dir,
            expected_samples=None,
            completed_samples=3,
            sealed=False,
        )

    monkeypatch.setattr(
        WMT19TranslationSpeech,
        "status",
        status,
    )

    resolved = observer._resolve_materialized(registered=registered, split="train")

    assert resolved["qwen_lineage"] == "cycle_v1"
    assert resolved["state"] == "generating"
    assert resolved["path"] == str(
        tmp_path / "datasets/wmt19/machine_translation/qwen3-0.6b/branches/zh-en/"
        "text_to_speech/qwen/cycle-v1/waveform/train"
    )


def test_asset_preview_is_exact_lazy_and_normalizes_generic_selections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, str]]] = []

    def describe(selection: observer.Selection) -> dict[str, object]:
        calls.append(("describe", dict(selection)))
        return {
            "kind": "structure",
            "selectors": [
                observer._choice_selector("variant", "Variant", ("a", "b")),
                observer._integer_selector("sample_index", "Sample"),
            ],
        }

    def render(selection: observer.Selection) -> dict[str, object]:
        calls.append(("preview", dict(selection)))
        return {"kind": "structure", "fields": []}

    registry = observer.ObserverCatalog()
    registry.group("datasets").asset(
        "example",
        observer.AssetProbe(
            "tests.example",
            lambda _split: {},
            lambda _split: object(),
            lambda _asset: {},
            None,
            observer.AssetBrowser(describe, render),
        ),
    )
    monkeypatch.setattr(observer, "_ASSETS", registry)

    described = observer.preview("datasets/example", {"variant": "a"})

    assert described["status"] == "ready"
    assert described["phase"] == "describe"
    assert described["selection"] == {"variant": "a"}
    assert described["missing"] == ["sample_index"]
    assert described["preview"] is None
    assert calls == [("describe", {"variant": "a"})]

    rendered = observer.preview(
        "datasets/example",
        {"variant": "b", "sample_index": "01"},
    )

    assert rendered["status"] == "ready"
    assert rendered["phase"] == "preview"
    assert rendered["selection"] == {"variant": "b", "sample_index": "1"}
    assert rendered["preview"] == {"kind": "structure", "fields": []}
    assert calls[-2:] == [
        ("describe", {"variant": "b", "sample_index": "01"}),
        ("preview", {"variant": "b", "sample_index": "1"}),
    ]


def test_observe_schema_v1_report_matches_golden_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = observer.AssetProbe(
        "tests.materialized",
        lambda _split: {
            "kind": "dataset",
            "path": "/assets/example",
            "path_type": "missing",
            "state": "generating",
            "completed_samples": 4,
            "expected_samples": 10,
            "sealed": False,
        },
        lambda _split: (_ for _ in ()).throw(AssertionError("resolve must stay lazy")),
        observer._inspect_dataset,
        None,
    )
    monkeypatch.setattr(
        observer,
        "registered_assets",
        lambda _selectors=None: (observer.RegisteredAsset(("datasets", "example"), probe),),
    )
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    report = observer.observe(level="resolve", split="dev")
    cast(dict[str, Any], _assets(report)[0])["elapsed_seconds"] = 0.0

    assert report == {
        "schema_version": 1,
        "level": "resolve",
        "split": "dev",
        "environment": {"status": "ready"},
        "summary": {
            "ready": 1,
            "empty": 0,
            "missing": 0,
            "unsupported": 0,
            "error": 0,
            "total": 1,
        },
        "assets": [
            {
                "name": "datasets/example",
                "entry": "tests.materialized",
                "preview_supported": False,
                "status": "ready",
                "phase": "resolve",
                "kind": "dataset",
                "path": "/assets/example",
                "path_type": "missing",
                "state": "generating",
                "completed_samples": 4,
                "expected_samples": 10,
                "sealed": False,
                "warnings": [],
                "elapsed_seconds": 0.0,
            }
        ],
    }


def test_preview_schema_v1_report_matches_golden_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    browser = observer.AssetBrowser(
        lambda _selection: {
            "kind": "structure",
            "selectors": [observer._integer_selector("sample_index", "Sample")],
        },
        lambda selection: {
            "kind": "structure",
            "fields": [
                {
                    "path": "selected",
                    "type": "str",
                    "value": selection["sample_index"],
                }
            ],
        },
    )
    registry = observer.ObserverCatalog()
    registry.group("datasets").asset(
        "example",
        observer.AssetProbe(
            "tests.example",
            lambda _split: {},
            lambda _split: object(),
            lambda _asset: {},
            None,
            browser,
        ),
    )
    monkeypatch.setattr(observer, "_ASSETS", registry)

    report = observer.preview("datasets/example", {"sample_index": "01"})
    report["elapsed_seconds"] = 0.0

    assert report == {
        "schema_version": 1,
        "asset": "datasets/example",
        "status": "ready",
        "phase": "preview",
        "entry": "tests.example",
        "view": {
            "kind": "structure",
            "selectors": [
                {
                    "key": "sample_index",
                    "label": "Sample",
                    "type": "integer",
                    "required": True,
                    "minimum": 0,
                }
            ],
        },
        "selection": {"sample_index": "1"},
        "missing": [],
        "preview": {
            "kind": "structure",
            "fields": [{"path": "selected", "type": "str", "value": "1"}],
        },
        "warnings": [],
        "elapsed_seconds": 0.0,
    }


def test_normal_snapshot_never_invokes_or_serializes_asset_browser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def blocked(_selection: observer.Selection) -> dict[str, object]:
        raise AssertionError("normal snapshot must not invoke the asset browser")

    registry = observer.ObserverCatalog()
    registry.group("datasets").asset(
        "example",
        observer.AssetProbe(
            "tests.example",
            lambda _split: {},
            lambda _split: [object()],
            observer._inspect_dataset,
            None,
            observer.AssetBrowser(blocked, blocked),
        ),
    )
    monkeypatch.setattr(observer, "_ASSETS", registry)
    monkeypatch.setattr(observer, "_environment", lambda: {"status": "ready"})

    report = observer.observe(level="open")

    assert _assets(report)[0]["status"] == "ready"
    assert _assets(report)[0]["preview_supported"] is True
    serialized = json.dumps(report)
    assert "browser" not in serialized
    assert '"media"' not in serialized


def test_common_voice_preview_decodes_one_file_and_returns_playable_wav(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.FILE: "/private/common-voice/sample.mp3"},
            meta={
                AudioMeta.SPEAKER_ID: "speaker-1",
                AudioMeta.LABELS: {"up_votes": "2"},
            },
        ),
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: "preview sentence"},
            meta={},
        ),
    }

    class Head:
        closed = False
        spec = SimpleNamespace(
            path="/corpus/cv-corpus-20",
            load_options={"subdirs": ("en", "zh-CN")},
        )

        def close(self) -> None:
            self.closed = True

    class Dataset(list[object]):
        closed = False

        def close(self) -> None:
            self.closed = True

    head = Head()
    dataset = Dataset([sample])
    calls: list[tuple[Path, str, str]] = []

    def load_language(root: Path, *, language: str, split: str) -> Dataset:
        calls.append((root, language, split))
        return dataset

    monkeypatch.setattr(dataset_observer, "_load_common_voice", lambda _split: head)
    monkeypatch.setattr(dataset_observer, "_load_common_voice_language", load_language)
    monkeypatch.setattr(
        dataset_observer,
        "_decode_audio_payload",
        lambda payload: (torch.linspace(-1.0, 1.0, 8).reshape(1, 8), 4),
    )

    output = observer._preview_common_voice({"language": "en", "split": "dev", "sample_index": "0"})

    assert calls == [(Path("/corpus/cv-corpus-20"), "en", "dev")]
    assert output["kind"] == "audio"
    assert output["metadata"] == {
        "language": "en",
        "split": "dev",
        "sample_index": 0,
        "sample_count": 1,
    }
    fields = {field["path"]: field for field in cast(list[dict[str, Any]], output["fields"])}
    assert "default.audio.views.file" not in fields
    assert fields["default.audio.meta.speaker_id"]["value"] == "speaker-1"
    assert fields["default.text.views.text"]["value"] == "preview sentence"
    media = cast(dict[str, Any], output["media"])
    assert media["shape"] == [1, 8]
    assert media["duration_seconds"] == 2.0
    with wave.open(BytesIO(base64.b64decode(media["data"])), "rb") as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getnframes()) == (1, 4, 8)
    assert head.closed is True
    assert dataset.closed is True


def test_common_voice_browser_describes_language_groups_and_available_splits(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "cv-corpus-20"
    (corpus / "en").mkdir(parents=True)
    (corpus / "zh-CN").mkdir()
    (corpus / "en/train.tsv").write_text("path\n", encoding="utf-8")
    (corpus / "en/dev.tsv").write_text("path\n", encoding="utf-8")

    class Head:
        closed = False
        spec = SimpleNamespace(
            path=str(corpus),
            load_options={"subdirs": ("en", "zh-CN")},
        )

        def close(self) -> None:
            self.closed = True

    head = Head()
    monkeypatch.setattr(dataset_observer, "_load_common_voice", lambda _split: head)

    descriptor = observer._describe_common_voice({"language": "en"})

    selectors = {item["key"]: item for item in cast(list[dict[str, Any]], descriptor["selectors"])}
    assert [option["value"] for option in selectors["language"]["options"]] == [
        "en",
        "zh-CN",
    ]
    assert [option["value"] for option in selectors["split"]["options"]] == [
        "train",
        "dev",
    ]
    assert selectors["sample_index"] == {
        "key": "sample_index",
        "label": "Sample",
        "type": "integer",
        "required": True,
        "minimum": 0,
    }
    assert head.closed is True


def test_wmt19_resolver_uses_source_cache_and_preserves_logical_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from zhuyin.datasets import wmt19

    resource = SimpleNamespace(spec=SimpleNamespace(id="wmt-spec-id", path="wmt/wmt19"))
    monkeypatch.setenv("ANYDATASET_HOME", str(tmp_path))
    monkeypatch.setattr(wmt19, "WMT19", lambda *, split: resource)
    monkeypatch.setattr(
        dataset_observer,
        "_load_wmt19",
        lambda _split: (_ for _ in ()).throw(
            AssertionError("resolve must not open the WMT19 dataset")
        ),
    )

    result = dataset_observer._resolve_wmt19("train")

    assert result["path"] == str(tmp_path / "cache/sources/wmt-spec-id")
    assert result["path_type"] == "missing"
    assert result["source_path"] == "wmt/wmt19"
    assert result["spec_id"] == "wmt-spec-id"
    assert result["split"] == "train"


def test_wmt19_browser_accepts_snapshot_split_and_previews_text_roles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: "source sentence"},
            meta={TextMeta.LANG: Lang.ZH},
        ),
        (Role.TARGET, Modality.TEXT): TextItem(
            views={TextView.TEXT: "target sentence"},
            meta={TextMeta.LANG: Lang.EN},
        ),
    }
    calls: list[str] = []

    class Dataset(list[object]):
        closed = False

        def close(self) -> None:
            self.closed = True

    dataset = Dataset([sample])

    def load(split: str) -> Dataset:
        calls.append(split)
        return dataset

    monkeypatch.setattr(dataset_observer, "_load_wmt19", load)

    default_descriptor = observer._describe_wmt19({})
    default_split = cast(list[dict[str, Any]], default_descriptor["selectors"])[0]
    assert default_split["options"][0]["value"] == "train[:64]"

    descriptor = observer._describe_wmt19({"split": "train[:64]"})
    split = cast(list[dict[str, Any]], descriptor["selectors"])[0]
    assert [option["value"] for option in split["options"]] == [
        "train[:64]",
        "train",
        "validation",
        "test",
    ]

    output = observer._preview_wmt19({"split": "train[:64]", "sample_index": "0"})

    assert calls == ["train[:64]"]
    assert output["metadata"] == {
        "split": "train[:64]",
        "sample_index": 0,
        "sample_count": 1,
    }
    fields = {field["path"]: field for field in cast(list[dict[str, Any]], output["fields"])}
    assert fields["source.text.views.text"]["value"] == "source sentence"
    assert fields["source.text.meta.lang"]["value"] == "zh"
    assert fields["target.text.views.text"]["value"] == "target sentence"
    assert fields["target.text.meta.lang"]["value"] == "en"
    assert dataset.closed is True


def test_wmt19_preview_rejects_out_of_range_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Dataset(list[object]):
        closed = False

        def close(self) -> None:
            self.closed = True

    dataset = Dataset()
    monkeypatch.setattr(dataset_observer, "_load_wmt19", lambda _split: dataset)

    with pytest.raises(IndexError, match="out of range for 0 samples"):
        observer._preview_wmt19({"split": "train", "sample_index": "0"})
    assert dataset.closed is True


def test_audio_preview_is_bounded_by_time_and_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preview_observer, "_MAX_AUDIO_SECONDS", 1.0)
    monkeypatch.setattr(preview_observer, "_MAX_AUDIO_BYTES", 100)

    media = observer._audio_media(torch.ones(2, 100), 10)

    assert media["frames"] == 100
    assert media["preview_frames"] == 10
    assert media["truncated"] is True
    assert len(base64.b64decode(cast(str, media["data"]))) <= 100


@pytest.mark.parametrize(
    ("tokenizer", "value", "paths"),
    (
        (
            "longcat",
            {
                "semantic": torch.ones(5, 1, dtype=torch.int64),
                "acoustic": torch.ones(8, 4, dtype=torch.int64),
            },
            {
                "default.audio.views.longcat.semantic": [5, 1],
                "default.audio.views.longcat.acoustic": [8, 4],
            },
        ),
        (
            "bicodec",
            {
                "semantic": torch.ones(7, 1, dtype=torch.int64),
                "global": torch.ones(3, 2, dtype=torch.int64),
            },
            {
                "default.audio.views.bicodec.semantic": [7, 1],
                "default.audio.views.bicodec.global": [3, 2],
            },
        ),
        (
            "glm4",
            torch.ones(9, 4, dtype=torch.int64),
            {"default.audio.views.glm4": [9, 4]},
        ),
    ),
)
def test_qwen_tokenizer_preview_preserves_structured_native_shapes(
    monkeypatch: pytest.MonkeyPatch,
    tokenizer: str,
    value: object,
    paths: dict[str, list[int]],
) -> None:
    class Row:
        source_index = 7
        role = Role.SOURCE

    sample = {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView(tokenizer): value},
            meta={AudioMeta.SPEAKER_ID: "speaker-a"},
        )
    }

    class Grid:
        closed = False
        source_indices = (7,)
        text_roles = (Role.SOURCE,)
        speaker_ids = ("speaker-a",)
        row_specs = (Row(),)
        audio_ref = (Role.DEFAULT, Modality.AUDIO)
        cells = [sample]

        def close(self) -> None:
            self.closed = True

    grid = Grid()
    monkeypatch.setattr(dataset_observer, "_load_qwen", lambda _split, *, tokenizer: grid)

    output = observer._preview_qwen(
        {
            "split": "train",
            "source_index": "7",
            "text_role": "source",
            "speaker_id": "speaker-a",
        },
        tokenizer=tokenizer,
    )

    assert output["kind"] == "structure"
    fields = {field["path"]: field for field in cast(list[dict[str, Any]], output["fields"])}
    assert {path: fields[path]["shape"] for path in paths} == paths
    assert grid.closed is True


def test_qwen_waveform_preview_encodes_selected_raw_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Row:
        source_index = 3
        role = Role.TARGET

    sample = {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (torch.ones(1, 6), 6)},
            meta={},
        )
    }

    class Grid:
        closed = False
        source_indices = (3,)
        text_roles = (Role.TARGET,)
        speaker_ids = ("speaker-b",)
        row_specs = (Row(),)
        audio_ref = (Role.DEFAULT, Modality.AUDIO)
        cells = [sample]

        def close(self) -> None:
            self.closed = True

    grid = Grid()
    monkeypatch.setattr(dataset_observer, "_load_qwen", lambda _split, *, tokenizer: grid)

    output = observer._preview_qwen(
        {
            "split": "train",
            "source_index": "3",
            "text_role": "target",
            "speaker_id": "speaker-b",
        },
        tokenizer=None,
    )

    assert output["kind"] == "audio"
    assert cast(dict[str, object], output["media"])["shape"] == [1, 6]
    assert grid.closed is True


def test_preview_cli_uses_repeated_key_value_selections(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    browser = observer.AssetBrowser(
        lambda _selection: {
            "kind": "structure",
            "selectors": [observer._choice_selector("view", "View", ("schema",))],
        },
        lambda selection: {
            "kind": "structure",
            "fields": [{"path": "selected", "type": "str", "value": selection["view"]}],
        },
    )
    registry = observer.ObserverCatalog()
    registry.group("datasets").asset(
        "example",
        observer.AssetProbe(
            "tests.example",
            lambda _split: {},
            lambda _split: object(),
            lambda _asset: {},
            None,
            browser,
        ),
    )
    monkeypatch.setattr(observer, "_ASSETS", registry)

    observer.main(["preview", "datasets/example", "--select", "view=schema"])

    output = json.loads(capsys.readouterr().out)
    assert output["asset"] == "datasets/example"
    assert output["selection"] == {"view": "schema"}
    assert output["preview"]["fields"][0]["value"] == "schema"
